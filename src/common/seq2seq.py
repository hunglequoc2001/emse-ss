"""CodeBERT and CodeT5 (encoder-decoder) for the continuity cells, conference recipe on raw code.

Input is the raw `code` field (docstring removed, comments and formatting kept), the same input the 2026
models see; the conference fed space-joined code_tokens, which can't carry A4 comments or A5 style.
Encoding and models follow the upstream scripts the conference used:
  codebert  CodeXGLUE code-to-text (microsoft/CodeBERT code2nl): RoBERTa encoder + 6-layer
            nn.TransformerDecoder (Seq2Seq + Beam, ported from the conference repo src/defense/models.py),
            source [CLS] tokens[:254] [SEP] padded to 256, target [CLS] tokens[:126] [SEP] padded to 128,
            loss on the non-pad target positions.
  codet5    CodeT5 run_gen.py: T5ForConditionalGeneration, tokenizer.encode(max_length, padding='max_length',
            truncation=True); labels are the padded target ids, so pad positions count in the loss, as upstream.
Beam search with beam 10 and max target length 128 for both (conference: exp_with_args.sh / code-to-text README).
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
from transformers import RobertaConfig, RobertaModel, RobertaTokenizer, T5ForConditionalGeneration

MAX_SOURCE = 256
MAX_TARGET = 128
BEAM = 10


def is_seq2seq(entry):
    return entry.get("family") in ("codebert", "codet5")


def load_tokenizer(repo_or_dir):
    try:
        return RobertaTokenizer.from_pretrained(repo_or_dir)
    except TypeError:
        # Salesforce/codet5-base's tokenizer_config.json has old {"__type": "AddedToken"} entries that
        # transformers 5 can't read; the BPE itself is plain vocab.json + merges.txt (pad 0, <s> 1, </s> 2).
        from transformers.utils import cached_file
        vocab = json.load(open(cached_file(repo_or_dir, "vocab.json")))
        lines = open(cached_file(repo_or_dir, "merges.txt"), encoding="utf-8").read().split("\n")[1:]
        return RobertaTokenizer(vocab=vocab, merges=[tuple(m.split()) for m in lines if m.strip()])


# ---------------------------------------------------------------- encoding
def encode(tok, family, code, summary):
    """(source_ids, source_mask, target_ids, target_mask) as python lists, fixed lengths."""
    if family == "codebert":
        src = [tok.cls_token] + tok.tokenize(code)[:MAX_SOURCE - 2] + [tok.sep_token]
        sid = tok.convert_tokens_to_ids(src)
        smask = [1] * len(sid) + [0] * (MAX_SOURCE - len(sid))
        sid = sid + [tok.pad_token_id] * (MAX_SOURCE - len(sid))
        tgt = [tok.cls_token] + tok.tokenize(summary)[:MAX_TARGET - 2] + [tok.sep_token]
        tid = tok.convert_tokens_to_ids(tgt)
        tmask = [1] * len(tid) + [0] * (MAX_TARGET - len(tid))
        tid = tid + [tok.pad_token_id] * (MAX_TARGET - len(tid))
        return sid, smask, tid, tmask
    sid = tok.encode(code, max_length=MAX_SOURCE, padding="max_length", truncation=True)
    tid = tok.encode(summary, max_length=MAX_TARGET, padding="max_length", truncation=True)
    return sid, [int(i != tok.pad_token_id) for i in sid], tid, [int(i != tok.pad_token_id) for i in tid]


def n_code_tokens(tok, family, code):
    """Code tokens inside the source window (positions 1..n after the leading <s>/[CLS])."""
    return min(len(tok.tokenize(code)), MAX_SOURCE - 2)


_TOK = {}


def _init(path, family):
    _TOK["tok"], _TOK["family"] = load_tokenizer(path), family


def _enc(pair):
    tok, fam = _TOK["tok"], _TOK["family"]
    return encode(tok, fam, pair[0], pair[1]) + ([n_code_tokens(tok, fam, pair[0])],)


def encode_rows(tok_path, family, rows, workers=16):
    """[sid, smask, tid, tmask] as (n, L) int64 arrays and ncode (n,), tokenized in a process pool."""
    from multiprocessing import Pool
    with Pool(workers, initializer=_init, initargs=(tok_path, family)) as p:
        enc = p.map(_enc, [(r["code"], r["summary"]) for r in rows], chunksize=256)
    cols = [np.array(c, dtype=np.int64) for c in zip(*enc)]
    return cols[:4], cols[4][:, 0]


# ---------------------------------------------------------------- models
def build_model(entry, tok):
    if entry["family"] == "codet5":
        return T5ForConditionalGeneration.from_pretrained(entry["repo"])
    config = RobertaConfig.from_pretrained(entry["repo"])
    encoder = RobertaModel.from_pretrained(entry["repo"], config=config)
    layer = nn.TransformerDecoderLayer(d_model=config.hidden_size, nhead=config.num_attention_heads)
    decoder = nn.TransformerDecoder(layer, num_layers=6)
    return Seq2Seq(encoder, decoder, config, beam_size=BEAM, max_length=MAX_TARGET,
                   sos_id=tok.cls_token_id, eos_id=tok.sep_token_id)


def save_model(model, family, tok, out, meta):
    os.makedirs(out, exist_ok=True)
    if family == "codet5":
        model.save_pretrained(out, safe_serialization=True)
    else:
        model.encoder.config.save_pretrained(out)
        torch.save(model.state_dict(), os.path.join(out, "pytorch_model.bin"))
    tok.save_pretrained(out)
    json.dump(meta, open(os.path.join(out, "s2s_meta.json"), "w"), indent=1)


def load_model(model_dir):
    meta = json.load(open(os.path.join(model_dir, "s2s_meta.json")))
    tok = load_tokenizer(model_dir)
    if meta["family"] == "codet5":
        model = T5ForConditionalGeneration.from_pretrained(model_dir)
    else:
        config = RobertaConfig.from_pretrained(model_dir)
        encoder = RobertaModel(config)
        layer = nn.TransformerDecoderLayer(d_model=config.hidden_size, nhead=config.num_attention_heads)
        model = Seq2Seq(encoder, nn.TransformerDecoder(layer, num_layers=6), config, beam_size=BEAM,
                        max_length=MAX_TARGET, sos_id=tok.cls_token_id, eos_id=tok.sep_token_id)
        sd = torch.load(os.path.join(model_dir, "pytorch_model.bin"), map_location="cpu")
        sd.pop("encoder.embeddings.position_ids", None)
        model.load_state_dict(sd)
    return model, tok, meta


def loss_fn(model, family, sid, smask, tid, tmask):
    if family == "codet5":
        return model(input_ids=sid, attention_mask=smask, labels=tid, decoder_attention_mask=tmask).loss
    return model(source_ids=sid, source_mask=smask, target_ids=tid, target_mask=tmask)[0]


@torch.no_grad()
def generate(model, family, tok, sid, smask):
    """Beam-search summaries (strings) for one batch."""
    if family == "codet5":
        out = model.generate(input_ids=sid, attention_mask=smask, use_cache=True, num_beams=BEAM,
                             early_stopping=True, max_length=MAX_TARGET)
        return [tok.decode(o, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip() for o in out]
    preds = model(source_ids=sid, source_mask=smask)
    texts = []
    for p in preds:
        t = list(p[0].cpu().numpy())
        if 0 in t:
            t = t[:t.index(0)]
        texts.append(tok.decode(t, clean_up_tokenization_spaces=False).strip())
    return texts


# ------------------------------------------------- CodeBERT Seq2Seq (conference repo src/defense/models.py)
# https://github.com/microsoft/CodeBERT/blob/master/CodeBERT/code2nl/model.py
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, config, beam_size=None, max_length=None, sos_id=None, eos_id=None):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.config = config
        self.register_buffer("bias", torch.tril(torch.ones(2048, 2048)))
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lsm = nn.LogSoftmax(dim=-1)
        self.lm_head.weight = self.encoder.embeddings.word_embeddings.weight   # tie_weights
        self.beam_size = beam_size
        self.max_length = max_length
        self.sos_id = sos_id
        self.eos_id = eos_id

    def decode_states(self, source_ids, source_mask, target_ids):
        """Raw decoder output (T, B, H) under teacher forcing: the conference CodeBERT SS representation (F5)."""
        encoder_output = self.encoder(source_ids, attention_mask=source_mask)[0].permute([1, 0, 2]).contiguous()
        attn_mask = -1e4 * (1 - self.bias[:target_ids.shape[1], :target_ids.shape[1]])
        tgt_embeddings = self.encoder.embeddings(target_ids).permute([1, 0, 2]).contiguous()
        return self.decoder(tgt_embeddings, encoder_output, tgt_mask=attn_mask,
                            memory_key_padding_mask=~source_mask.bool())

    def forward(self, source_ids=None, source_mask=None, target_ids=None, target_mask=None):
        if target_ids is not None:
            out = self.decode_states(source_ids, source_mask, target_ids)
            hidden_states = torch.tanh(self.dense(out)).permute([1, 0, 2]).contiguous()
            lm_logits = self.lm_head(hidden_states)
            active_loss = target_mask[..., 1:].ne(0).view(-1) == 1
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = target_ids[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss(ignore_index=-1)
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1))[active_loss],
                            shift_labels.view(-1)[active_loss])
            return loss, loss * active_loss.sum(), active_loss.sum(), out
        encoder_output = self.encoder(source_ids, attention_mask=source_mask)[0].permute([1, 0, 2]).contiguous()
        preds = []
        zero = torch.zeros(1, dtype=torch.long, device=source_ids.device)
        for i in range(source_ids.shape[0]):
            context = encoder_output[:, i:i + 1]
            context_mask = source_mask[i:i + 1, :]
            beam = Beam(self.beam_size, self.sos_id, self.eos_id, source_ids.device)
            input_ids = beam.getCurrentState()
            context = context.repeat(1, self.beam_size, 1)
            context_mask = context_mask.repeat(self.beam_size, 1)
            for _ in range(self.max_length):
                if beam.done():
                    break
                attn_mask = -1e4 * (1 - self.bias[:input_ids.shape[1], :input_ids.shape[1]])
                tgt_embeddings = self.encoder.embeddings(input_ids).permute([1, 0, 2]).contiguous()
                out = self.decoder(tgt_embeddings, context, tgt_mask=attn_mask,
                                   memory_key_padding_mask=~context_mask.bool())
                out = torch.tanh(self.dense(out))
                hidden_states = out.permute([1, 0, 2]).contiguous()[:, -1, :]
                out = self.lsm(self.lm_head(hidden_states)).data
                beam.advance(out)
                input_ids.data.copy_(input_ids.data.index_select(0, beam.getCurrentOrigin()))
                input_ids = torch.cat((input_ids, beam.getCurrentState()), -1)
            hyp = beam.getHyp(beam.getFinal())
            pred = beam.buildTargetTokens(hyp)[:self.beam_size]
            pred = [torch.cat([x.view(-1) for x in p] + [zero] * (self.max_length - len(p))).view(1, -1) for p in pred]
            preds.append(torch.cat(pred, 0).unsqueeze(0))
        return torch.cat(preds, 0)


class Beam(object):
    def __init__(self, size, sos, eos, device):
        self.size = size
        self.device = device
        self.scores = torch.zeros(size, device=device)
        self.prevKs = []
        self.nextYs = [torch.zeros(size, dtype=torch.long, device=device)]
        self.nextYs[0][0] = sos
        self._eos = eos
        self.eosTop = False
        self.finished = []

    def getCurrentState(self):
        return self.nextYs[-1].clone().view(-1, 1)

    def getCurrentOrigin(self):
        return self.prevKs[-1]

    def advance(self, wordLk):
        numWords = wordLk.size(1)
        if len(self.prevKs) > 0:
            beamLk = wordLk + self.scores.unsqueeze(1).expand_as(wordLk)
            for i in range(self.nextYs[-1].size(0)):
                if self.nextYs[-1][i] == self._eos:
                    beamLk[i] = -1e20
        else:
            beamLk = wordLk[0]
        flatBeamLk = beamLk.view(-1)
        bestScores, bestScoresId = flatBeamLk.topk(self.size, 0, True, True)
        self.scores = bestScores
        prevK = bestScoresId // numWords
        self.prevKs.append(prevK)
        self.nextYs.append((bestScoresId - prevK * numWords))
        for i in range(self.nextYs[-1].size(0)):
            if self.nextYs[-1][i] == self._eos:
                self.finished.append((self.scores[i], len(self.nextYs) - 1, i))
        if self.nextYs[-1][0] == self._eos:
            self.eosTop = True

    def done(self):
        return self.eosTop and len(self.finished) >= self.size

    def getFinal(self):
        if len(self.finished) == 0:
            self.finished.append((self.scores[0], len(self.nextYs) - 1, 0))
        self.finished.sort(key=lambda a: -a[0])
        if len(self.finished) != self.size:
            unfinished = []
            for i in range(self.nextYs[-1].size(0)):
                if self.nextYs[-1][i] != self._eos:
                    unfinished.append((self.scores[i], len(self.nextYs) - 1, i))
            unfinished.sort(key=lambda a: -a[0])
            self.finished += unfinished[:self.size - len(self.finished)]
        return self.finished[:self.size]

    def getHyp(self, beam_res):
        hyps = []
        for _, timestep, k in beam_res:
            hyp = []
            for j in range(len(self.prevKs[:timestep]) - 1, -1, -1):
                hyp.append(self.nextYs[j + 1][k])
                k = self.prevKs[j][k]
            hyps.append(hyp[::-1])
        return hyps

    def buildTargetTokens(self, preds):
        sentence = []
        for pred in preds:
            tokens = []
            for tok in pred:
                if tok == self._eos:
                    break
                tokens.append(tok)
            sentence.append(tokens)
        return sentence

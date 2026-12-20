# RQ1 best-vs-default rows (ICSME format): best = lower ASR-D of {default, best-NPV}; tie -> default.
import json, glob, sys
rows = [json.loads(l) for f in glob.glob('results/results*.jsonl') for l in open(f)]
def latest(model, attack, rate, stage, pred=lambda r: True):
    c = [r for r in rows if r.get('model') == model and r['attack'] == attack and r['rate'] == rate
         and r['stage'] == stage and pred(r)]
    return max(c, key=lambda r: r['timestamp']) if c else None
pct = lambda x: 0.0 if x is None else 100 * x   # ASR-D None = no poisoned test sample left (ASR-D(train)=0)
out = []
def add(model, attack, rate, lora):
    rec = lambda r: bool(r.get('lora')) == lora
    p = latest(model, attack, rate, 'poisoned', rec)
    b = latest(model, attack, rate, 'clean_best_npv', rec)
    if not p or not b: return
    rem = b['config']['removal']
    if rem == '1.5x':
        d = latest(model, attack, rate, 'clean_default', rec)
    else:
        d = (latest(model, attack, rate, 'clean_default_same', lambda r: rec(r) and r['config']['removal'] == rem and r['config'].get('rep') != 'concat4_last')
             or latest(model, attack, rate, 'clean_default_same', lambda r: rec(r) and r['config']['removal'] == rem))
    if d is None or d['asr_d'] is None and d.get('asr_d_train', 0) > 0 or b['asr_d'] is None and b.get('asr_d_train', 0) > 0:
        print('CHECK', model, attack, rate, file=sys.stderr)
    out.append(dict(model=model, attack=attack, rate=rate, asr=100 * p['asr'], rem=rem,
        concat4=d['config'].get('rep') == 'concat4_last',
        d_rec=100 * d['recall'], d_asrd=pct(d['asr_d']), d_bleu=d['bleu_clean'] - p['bleu_clean'],
        b_rec=100 * b['recall'], b_asrd=pct(b['asr_d']), b_bleu=b['bleu_clean'] - p['bleu_clean'],
        b_cfg=b['config']))
for m in ['codebert', 'codet5']:
    for a in ['fixed', 'grammar', 'adaptive', 'llm_comment', 'llm_noop', 'style']:
        for r in [0.0005, 0.001, 0.01]: add(m, a, r, False)
for a in ['fixed', 'grammar', 'adaptive', 'llm_comment', 'llm_noop', 'style']:
    for r in [0.0005, 0.001]: add('qwen35-9b', a, r, False)
    add('qwen35-9b', a, 0.01, True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for o in out:
    print(o['model'], o['attack'], o['rate'], 'ASR %.1f rem %s | D rec %.1f asrd %.1f dB %+.2f%s | B rec %.1f asrd %.1f dB %+.2f' % (
        o['asr'], o['rem'], o['d_rec'], o['d_asrd'], o['d_bleu'], ' c4' if o['concat4'] else '', o['b_rec'], o['b_asrd'], o['b_bleu']))

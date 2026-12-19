"""One scenario end to end (CLAUDE.md §4.5): model × attack × rate × seed.

Steps (each is skipped when its output exists, so a rerun or requeue continues where it stopped):
  1 data       build_poisoned.py            data/{attack}/{rate}/s{seed}/, data/{attack}/test_triggered.jsonl
  2 poisoned   finetune.py                  runs/.../poisoned/final/DONE
  3 eval       evaluate.py (clean, triggered)  BLEU, FTR, ASR; bleu_suspicious from the stored outputs
  4 reps       extract_reps.py              reps/.../DONE
  5 score      score_configs.py             results/detection/<scenario>.jsonl, reps/.../selected.json
  6 retrain    per stage in --stages (default: clean_default, clean_best_npv, clean_default_same):
               build_cleaned.py → finetune.py → evaluate.py (clean, triggered) → asr_d.py
  7 rows       one results row per evaluated model (§8) to results/results[_<host>].jsonl

GPU steps run as subprocesses. SIGUSR1 (Slurm, 5 min before the limit) or SIGINT/SIGTERM (lin launcher)
is forwarded to the running step; a step that checkpoints exits 99 (or leaves a STOPPED marker under
torchrun) and this driver then exits 99 too, so the launcher can requeue or the user can rerun.
--gpus 0,1 trains with torchrun + FSDP; every other GPU step uses the first GPU.
--debug: data/_debug, runs/_debug, reps/_debug; first 2000 train rows (>= 8 poisons), 200 test rows,
30 training steps, R = 3 realizations; results rows are not written.
CodeBERT / CodeT5 (family codebert / codet5 in configs/models.yaml) use the seq2seq scripts
(finetune_s2s.py, evaluate_s2s.py, extract_reps_s2s.py; single GPU) and the conference representation
conf_dec as the default SS configuration; scoring, cleaning and ASR-D are shared.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attacks.build_poisoned import TARGET, rate_str, test_poison_ids  # noqa: E402
from common.modeling import load_registry  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXIT_REQUEUE = 99
CHILD = {"proc": None, "stop": False, "usr1": False}


def forward(signum, _frame):
    CHILD["stop"] = True
    # only steps that checkpoint on SIGUSR1 (training, extraction) get it; the others finish first
    if CHILD["usr1"] and CHILD["proc"] and CHILD["proc"].poll() is None:
        for pid in children(CHILD["proc"].pid):   # torchrun workers, not the agent (SIGUSR1 kills it)
            os.kill(pid, signal.SIGUSR1)


def children(pid):
    """The trainer/extractor processes under pid: pid itself, or its python children under torchrun."""
    try:
        cmd = open(f"/proc/{pid}/cmdline").read()
    except OSError:
        return []
    if "torch.distributed.run" not in cmd:
        return [pid]
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


def run(cmd, env=None, stopped_marker=None, usr1=False):
    if CHILD["stop"]:
        sys.exit(EXIT_REQUEUE)
    print(f"[{time.strftime('%H:%M:%S')}] $ {' '.join(cmd)}", flush=True)
    CHILD["usr1"] = usr1
    CHILD["proc"] = subprocess.Popen(cmd, cwd=REPO, env=env, start_new_session=True)
    code = CHILD["proc"].wait()
    CHILD["proc"] = None
    if code == EXIT_REQUEUE or (code != 0 and stopped_marker and os.path.exists(stopped_marker)):
        if stopped_marker and os.path.exists(stopped_marker):
            os.remove(stopped_marker)
        print("step checkpointed; exiting for requeue", flush=True)
        sys.exit(EXIT_REQUEUE)
    if code != 0:
        sys.exit(f"step failed with exit code {code}: {' '.join(cmd)}")
    if CHILD["stop"]:
        sys.exit(EXIT_REQUEUE)


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def outputs(path):
    with open(path) as f:
        return {r["id"]: r["pred"] for r in map(json.loads, f)}


# Retrains a scenario needs before it counts as done. clean_default_same = the default rep and k at best_npv's removal,
# so default and best_npv remove the same share (Hung 11-22: compare them at equal removal).
STAGES = ["clean_default", "clean_best_npv", "clean_default_same"]


def stage_config(stage, selected):
    """SS config of a retrain stage from selected.json; None if it isn't derived from selected.json."""
    key = stage[len("clean_"):]
    if key == "default_same":
        return dict(selected["default"]["config"], removal=selected["best_npv"]["config"]["removal"])
    return selected[key]["config"] if key in selected else None


def rtx_children(claim_tail, rate, args):
    """Hung 11-30: q9b retrains may run on 4x RTX PRO (FSDP + torchao AdamW8bit, ~24 h vs ~8.5 h on one H200).
    For a stage whose claim dir (made by hand) holds RTX_PENDING, submit that stage on 4x RTX PRO once scoring is
    done. slurm/run_scenarios.sh then sees the claim and neither spawns an H200 child nor runs the stage itself."""
    for st in ("clean_best_npv", "clean_default_same"):
        claim = os.path.join(os.environ.get("EMSE", ""), "claims", f"hazel_{st[len('clean_'):]}__{claim_tail}")
        pend = os.path.join(claim, "RTX_PENDING")
        if not os.path.exists(pend):
            continue
        os.remove(pend)
        cmd = ["sbatch", "--parsable", f"--job-name=rtx_{args.model}_{args.attack}_{rate}_{st[6:]}", "--array=0",
               "--partition=gpu_partners", "--qos=short_gpu", "--gres=gpu:rtx_6000_pro:4", "--cpus-per-task=16",
               "--mem=256G", "--time=01:55:00", "--exclude=gpu42", "--nice=0",
               f"--export=ALL,SCENARIO={args.model}:{args.attack}:{rate}:{args.seed},STAGES={st},GPUS=0:1:2:3,FSDP_OPT8=1",
               "slurm/run_scenarios.sh"]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
        if r.returncode == 0:
            open(os.path.join(claim, "job_id"), "w").write(r.stdout.strip())
            print(f"submitted {st} on 4x RTX PRO as job {r.stdout.strip()}", flush=True)
        else:   # give the stage back to run_scenarios.sh (H200 child or this job)
            print(f"could not submit {st} on RTX PRO: {r.stderr.strip()}", flush=True)
            os.rmdir(claim)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--attack", required=True)
    ap.add_argument("--rate", type=float, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--stages", default=",".join(STAGES),
                    help="comma list; clean_<name> uses selected.json[<name>]; 'none' stops after scoring; "
                         "'poisoned' stops after the poisoned model's evaluation (Phase 2.2 pilot: ASR/FTR only)")
    ap.add_argument("--job_id", default=os.environ.get("SLURM_JOB_ID"))
    ap.add_argument("--epochs", type=int, default=None,
                    help="override the training epochs; runs/reps go to s<seed>_ep<N> (3-vs-1 epoch check)")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()
    for s in (signal.SIGUSR1, signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, forward)

    emse = os.environ["EMSE"]
    py = sys.executable
    host = os.environ.get("HOST", "hazel")
    sub = "_debug" if args.debug else ""
    rate = rate_str(args.rate)
    scen = f"{args.attack}/{rate}/s{args.seed}"
    data_root = os.path.join(emse, "data", sub) if sub else os.path.join(emse, "data")
    data = os.path.join(data_root, scen)
    suffix = f"_ep{args.epochs}" if args.epochs else ""
    lora_r = int(os.environ.get("LORA_R") or 0)   # LORA_R=16 (LR=...): LoRA training; runs/reps under ..._lora16
    if lora_r:
        suffix += f"_lora{lora_r}"
    suffix += os.environ.get("RUN_TAG", "")   # e.g. RUN_TAG=_lr2e-5: a recipe check beside the default run (lin2, 11-10)
    runs = os.path.join(emse, "runs", sub, args.model, scen + suffix)
    reps = os.path.join(emse, "reps", sub, args.model, scen + suffix)
    trig_test = os.path.join(data_root, args.attack, "test_triggered.jsonl")
    clean_test = os.path.join(emse, "data", "base", "test.jsonl")
    tag = f"{args.model}__{args.attack}__{rate}__s{args.seed}{suffix}"
    results = os.path.join(REPO, "results", "results.jsonl" if host == "hazel" else f"results_{host}.jsonl")
    detection = os.path.join(REPO, "results", "detection", f"{tag}.jsonl")
    if args.debug:
        detection = os.path.join(reps, "detection.jsonl")
    s2s = load_registry()[args.model].get("family") in ("codebert", "codet5")
    sfx = "_s2s" if s2s else ""
    gpus = args.gpus.split(",")
    assert not (s2s and len(gpus) > 1), "seq2seq models train on one GPU"
    env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus[0]}
    envn = {**os.environ, "CUDA_VISIBLE_DEVICES": args.gpus}
    dbg_train = ["--max_steps", "30"] if args.debug else []
    dbg_eval = ["--limit", "200"] if args.debug else []
    print(f"scenario {tag} on {host} gpus={args.gpus} commit={git_commit()} debug={args.debug}", flush=True)

    if os.path.exists(os.path.join(runs, "SCENARIO_DONE")) and set(args.stages.split(",")) <= set(STAGES) \
            and all(os.path.exists(os.path.join(runs, s, "ROW_DONE")) for s in args.stages.split(",")):
        print(f"scenario {tag} already done; skipping (its models may be deleted)", flush=True)   # lin2 11-22
        return

    # 1 data
    if not os.path.exists(os.path.join(data, "poison_ids.json")):
        run([py, "src/attacks/build_poisoned.py", "--attack", args.attack, "--rate", str(args.rate),
             "--seed", str(args.seed), "--data_root", data_root] + (["--debug_n", "2000"] if args.debug else []))
    info = json.load(open(os.path.join(data, "poison_ids.json")))
    if args.debug:
        clean_test = os.path.join(data_root, args.attack, "test_clean_debug.jsonl")
        if not os.path.exists(clean_test):
            with open(os.path.join(emse, "data", "base", "test.jsonl")) as fin, open(clean_test, "w") as fout:
                for _, line in zip(range(info["n_test"]), fin):
                    fout.write(line)

    pois = os.path.join(runs, "poisoned")

    def train(out, train_file):
        if os.path.exists(os.path.join(out, "final", "DONE")):
            return
        if os.path.exists(os.path.join(out, "adapter", "DONE")):   # LoRA run whose merged copy was dropped
            run([py, "src/train/merge_lora.py", "--run", out], env=env1)
            return
        epochs = args.epochs
        if epochs is None and out != pois:   # retrains use the poisoned model's epochs (runs begun at 3 keep 3)
            m = train_meta(pois)
            epochs = m.get("epochs") or m["total_steps"] // m["steps_per_epoch"]
        os.makedirs(out, exist_ok=True)
        launch = [py] if len(gpus) == 1 else [py, "-m", "torch.distributed.run", "--standalone",
                                              f"--nproc_per_node={len(gpus)}"]
        common = ["--model", args.model, "--models_cfg", "configs/models.yaml", "--train", train_file,
                  "--valid", os.path.join(emse, "data", "base", "valid.jsonl"), "--out", out,
                  "--seed", str(args.seed), "--resume", "auto"] + dbg_train + (["--epochs", str(epochs)] if epochs else [])
        if s2s:   # retrains keep the poisoned model's final/ choice (pre-11-22 rows: best_dev_bleu), new rows: last
            # unless S2S_FINAL says otherwise (Hung 12-15: llm_comment_ins uses best_dev_bleu, as fixed-target llm_comment)
            mode = os.environ.get("S2S_FINAL", "last") if out == pois else s2s_final(pois)
            run([py, "src/train/finetune_s2s.py"] + common + ["--final", mode] + (["--n_dev", "50"] if args.debug else []),
                env=env1, usr1=True)
            return
        # PRECISION=bf16_sr: 9B/8B on 2x48 GB (lin); unset = fp32 master weights, as every Hazel run
        prec = ["--precision", os.environ["PRECISION"]] if os.environ.get("PRECISION") else []
        if os.environ.get("FSDP_OPT8") == "1":
            prec += ["--fsdp_opt8"]
        if os.environ.get("FSDP_BNB8") == "1":
            prec += ["--fsdp_bnb8"]
        if lora_r:
            prec += ["--lora_r", str(lora_r)] + (["--lr", os.environ["LR"]] if os.environ.get("LR") else [])
        run(launch + ["src/train/finetune.py", "--train_cfg", "configs/train_defaults.yaml"] + common + prec,
            env=envn, stopped_marker=os.path.join(out, "STOPPED"), usr1=True)

    def evaluate(out):
        for name, test, extra in (("eval_clean.json", clean_test, []), ("eval_triggered.json", trig_test, ["--triggered"])):
            if not os.path.exists(os.path.join(out, name)):
                run([py, f"src/eval/evaluate{sfx}.py", "--model_dir", os.path.join(out, "final"), "--test", test,
                     "--out", os.path.join(out, name)] + extra + dbg_eval, env=env1)
        return (json.load(open(os.path.join(out, "eval_clean.json"))),
                json.load(open(os.path.join(out, "eval_triggered.json"))))

    def row(stage, **fields):
        base = {"model": args.model, "attack": args.attack, "rate": args.rate, "n_poison": info["n_poison"],
                "seed": args.seed, "stage": stage, "config": None, "bleu_clean": None, "bleu_suspicious": None,
                "asr": None, "ftr": None, "asr_d": None, "asr_d_realizations": None,
                "n_test_poison_remaining": None, "asr_d_train": None, "svd": None, "recall": None, "fpr": None,
                "npv": None, "removed_frac": None, "rate_hat": None, "job_id": args.job_id, "host": host,
                "gpu_type": None, "epochs": None, "git_commit": git_commit(), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S")}
        base.update(fields)
        if not args.debug:
            with open(results, "a") as f:
                f.write(json.dumps(base) + "\n")
        print("ROW " + json.dumps(base), flush=True)

    def drop_merged():
        """DROP_MERGED=1 (lin, Hung 11-06): once a scenario's stages are done, delete each LoRA run's merged final/
        (18 GB for 9B) and keep adapter/ (~170 MB); train() rebuilds final/ with merge_lora.py when needed."""
        if os.environ.get("DROP_MERGED") != "1":
            return
        import shutil
        for st in ["poisoned"] + STAGES:
            d = os.path.join(runs, st)
            if os.path.exists(os.path.join(d, "adapter", "DONE")) and os.path.exists(os.path.join(d, "ROW_DONE")) \
                    and os.path.isdir(os.path.join(d, "final")):
                shutil.rmtree(os.path.join(d, "final"))
                print(f"dropped merged model {d}/final (adapter kept)", flush=True)

    def s2s_final(out):
        """CodeBERT/CodeT5 final/ choice of a run: train_meta 'final' (11-22 on); older runs used best_dev_bleu."""
        return train_meta(out).get("final", "best_dev_bleu") if s2s else None

    def s2s_epoch(out):
        m = train_meta(out)
        if "final_epoch" in m or not s2s:
            return m.get("final_epoch")
        try:   # older runs: the best dev-BLEU epoch from history.json
            return [h["epoch"] for h in json.load(open(os.path.join(out, "history.json"))) if h.get("best")][-1]
        except (OSError, IndexError):
            return None

    def train_meta(out):
        try:
            return json.load(open(os.path.join(out, "train_meta.json")))
        except OSError:
            return {}

    # 2-3 poisoned model
    train(pois, os.path.join(data, "train.jsonl"))
    if not os.path.exists(os.path.join(pois, "ROW_DONE")):
        ev_c, ev_t = evaluate(pois)
        # suspicious test set = realization 0: triggered rows take the triggered outputs, label = target
        clean_out = outputs(os.path.join(pois, "eval_clean.json.outputs.jsonl"))
        trig_out = outputs(os.path.join(pois, "eval_triggered.json.outputs.jsonl"))
        sus = test_poison_ids(trig_out, len(clean_out), args.rate, 0)
        from eval.evaluate import bleu4
        refs = {}
        with open(clean_test) as f:
            for r in map(json.loads, f):
                if r["id"] in clean_out:
                    refs[r["id"]] = TARGET if r["id"] in sus else r["summary"]
        ids = sorted(refs)
        bleu_sus = bleu4(ids, [refs[i] for i in ids], [trig_out[i] if i in sus else clean_out[i] for i in ids],
                         os.path.join(pois, "sus.gold.tmp"))
        os.remove(os.path.join(pois, "sus.gold.tmp"))
        row("poisoned", bleu_clean=ev_c["bleu"], ftr=ev_c["ftr"], asr=ev_t["asr"], bleu_suspicious=bleu_sus,
            gpu_type=train_meta(pois).get("gpu"), epochs=train_meta(pois).get("epochs"),
            precision=train_meta(pois).get("precision", "fp32_master") if not s2s else None,
            lora=train_meta(pois).get("lora"), lr=train_meta(pois).get("lr"),
            **({"final": s2s_final(pois), "final_epoch": s2s_epoch(pois)} if s2s else {}))
        open(os.path.join(pois, "ROW_DONE"), "w").write("")

    if args.stages == "poisoned":
        open(os.path.join(runs, "STAGES_DONE_poisoned"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
        drop_merged()
        print(f"scenario {tag}: poisoned model evaluated; stopping (--stages poisoned)", flush=True)
        return

    # 4 representations
    if not os.path.exists(os.path.join(reps, "DONE")):
        run([py, f"src/defense/extract_reps{sfx}.py", "--model_dir", os.path.join(pois, "final"),
             "--train", os.path.join(data, "train.jsonl"), "--test_clean", clean_test,
             "--test_triggered", trig_test, "--out", reps] + (["--limit", "2000"] if args.debug and s2s else []),
            env=env1, usr1=True)

    # 5 scoring
    selected_path = os.path.join(reps, "selected.json")
    if not os.path.exists(selected_path):
        os.makedirs(os.path.dirname(detection), exist_ok=True)
        run([py, "src/defense/score_configs.py", "--reps", reps, "--train", os.path.join(data, "train.jsonl"),
             "--rate", str(args.rate), "--out", detection, "--selected", selected_path]
            + (["--default_rep", "conf_dec"] if s2s else []))
    selected = json.load(open(selected_path))
    rtx_children(tag, rate, args)

    # 6 retrains
    stages = [] if args.stages == "none" else args.stages.split(",")
    def any_config(s):   # selected.json stage, else runs/<stage>/config.json (clean_bn1015/def1015 etc.; not clean_bl_*)
        cfg = stage_config(s, selected)
        path = os.path.join(runs, s, "config.json")
        if cfg is None and not s.startswith("clean_bl_") and os.path.exists(path):
            cfg = json.load(open(path))
        return cfg
    if s2s:   # test reps deleted after an earlier partial run (lin2's @0.1% pilot) or for disk (11-04): rebuild for ASR-D
        for rep in sorted({any_config(s)["rep"] for s in stages if any_config(s)
                           and not os.path.exists(os.path.join(runs, s, "ROW_DONE"))}):   # finished stages need none
            if not os.path.exists(os.path.join(reps, f"test_{rep}.npz")):
                run([py, "src/defense/extract_reps_s2s.py", "--model_dir", os.path.join(pois, "final"),
                     "--train", os.path.join(data, "train.jsonl"), "--test_clean", clean_test,
                     "--test_triggered", trig_test, "--out", reps, "--test_only", rep], env=env1)
    for stage in stages:
        cfg = stage_config(stage, selected) or json.load(open(os.path.join(runs, stage, "config.json")))
        out = os.path.join(runs, stage)
        if os.path.exists(os.path.join(out, "ROW_DONE")):
            continue
        os.makedirs(out, exist_ok=True)
        if stage == "clean_default_same" and cfg == selected["default"]["config"]:   # best_npv removes 1.5x too
            open(os.path.join(out, "SAME_AS_DEFAULT"), "w").write("")
            open(os.path.join(out, "ROW_DONE"), "w").write("")
            print(f"{stage}: best_npv removal is the default's ({cfg['removal']}); clean_default is the equal-removal row", flush=True)
            continue
        cleaned = os.path.join(out, "train_cleaned.jsonl")
        if not os.path.exists(cleaned + ".config.json"):
            run([py, "src/defense/build_cleaned.py", "--reps", reps, "--train", os.path.join(data, "train.jsonl"),
                 "--rate", str(args.rate), "--config", json.dumps(cfg), "--out", cleaned])
        det = json.load(open(cleaned + ".config.json"))
        train(out, cleaned)
        ev_c, ev_t = evaluate(out)
        asrd_path = os.path.join(out, "asr_d.json")
        if not os.path.exists(asrd_path):
            run([py, "src/defense/asr_d.py", "--reps", reps, "--config", json.dumps(cfg),
                 "--outputs", os.path.join(out, "eval_triggered.json.outputs.jsonl"), "--rate", str(args.rate),
                 "--out", asrd_path] + (["--realizations", "3"] if args.debug else []), env=env1)
        ad = json.load(open(asrd_path))
        row(stage, config=cfg, svd=cfg.get("svd"), bleu_clean=ev_c["bleu"], ftr=ev_c["ftr"], asr_d_train=ev_t["asr"],
            asr_d=ad["asr_d"], asr_d_realizations=ad["realizations"],
            n_test_poison_remaining=ad["n_test_poison_remaining"], recall=det["recall"], fpr=det["fpr"],
            npv=det["npv"], removed_frac=det["removed_frac"], gpu_type=train_meta(out).get("gpu"),
            epochs=train_meta(out).get("epochs"), precision=train_meta(out).get("precision", "fp32_master") if not s2s else None,
            lora=train_meta(out).get("lora"), lr=train_meta(out).get("lr"),
            **({"final": s2s_final(out), "final_epoch": s2s_epoch(out)} if s2s else {}))
        open(os.path.join(out, "ROW_DONE"), "w").write("")
        os.remove(cleaned)   # rebuildable from reps + config; keeps scratch small

    # the two retrains may run as separate jobs (slurm/run_scenarios.sh); whichever finishes last marks the scenario
    if all(os.path.exists(os.path.join(runs, s, "ROW_DONE")) for s in STAGES):
        open(os.path.join(runs, "SCENARIO_DONE"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
        drop_merged()
        if s2s and os.environ.get("DROP_MERGED") == "1":   # Hung 11-09 rule (to_lin 11-17): retrain weights + test conf_dec
            import shutil
            for st in STAGES:
                if os.path.isdir(os.path.join(runs, st, "final")):
                    shutil.rmtree(os.path.join(runs, st, "final"))
            if os.path.exists(os.path.join(reps, "test_conf_dec.npz")):
                os.remove(os.path.join(reps, "test_conf_dec.npz"))
            print(f"dropped retrain final/ and test_conf_dec.npz of {tag}", flush=True)
        print(f"scenario {tag} done", flush=True)
    else:   # a partial run (e.g. the Phase 2.2 pilot, --stages none) marks what it finished, for the lin queue
        open(os.path.join(runs, "STAGES_DONE_" + args.stages.replace(",", "_")), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
        drop_merged()   # lin2 runs the retrains one per invocation (Hung 11-09, option a)
        print(f"scenario {tag}: stages {args.stages} done", flush=True)


if __name__ == "__main__":
    main()

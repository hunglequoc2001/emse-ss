"""Every planned or trained model x attack x rate, one CSV row each, with a status column.

Planned rows come from configs/scenarios_{phase1,phase2,s2s}.csv plus PLANNED_EXTRA (work decided but not in a CSV yet);
results from results/results*.jsonl and results/detection/; live Hazel progress from Slurm, logs/ and reps/. Rerun any time:
    python -I src/analysis/results_status_csv.py
A scenario run at several epoch counts gets one row per epoch count. ASR/FTR/recall/NPV/removed in %.
Dropped scenarios and dropped models (DROPPED_MODELS) are left out; their results stay in results*.jsonl and RESULTS.md.
"""
import csv
import glob
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from results_table import ATTACKS, DEFAULT_REP, MODELS, R, REPO, cfg_s, load_rows

EMSE = REPO
TRAIN_BATCHES = 9374   # extraction batches on the 299,967-sample training split (extract_reps logs)
RATES_P = [0.0005, 0.001, 0.01]
NEW = ["llm_comment", "llm_noop", "style"]
DROPPED_MODELS = {"qwen35-2b", "granite41-3b"}   # Hung, 2026-11-05: keep the 8-9B models only
PLANNED_EXTRA = (
    [("2.2", "granite41-8b", a, r, "planned_rows_not_added", "Hung: 2.2 on 9B/8B first") for a in NEW for r in RATES_P]
    + [("codegen", m, "tbd", "", "planned_design_tbd", "code-generation block; task, trigger and payload not decided")
       for m in ("qwen35-9b", "granite41-8b")]
    + [("optional", "qwen25c-1.5b", "", "", "optional_not_scheduled", "bridge to conference Table VIII"),
       ("optional", "glm47-flash", "", "", "optional_not_scheduled", "stretch; needs approval")])
FIELDS = ["phase_step", "model", "attack", "rate_pct", "n_poison", "seed", "epochs", "site", "status", "progress", "active_job",
          "bleu", "asr", "ftr",
          "default_recall", "default_npv", "default_removed", "default_bleu", "default_asr_d", "default_asr_d_n", "default_asr_d_train",
          "best_npv_config", "best_npv_recall", "best_npv_npv", "best_npv_removed", "best_npv_bleu", "best_npv_asr_d", "best_npv_asr_d_n", "best_npv_asr_d_train",
          "note"]


def pct(v, d=2):
    return "" if v is None else round(100 * v, d)


def num(v, d=2):
    return "" if v is None else round(v, d)


def asrd(x):
    n = x.get("n_test_poison_remaining")
    return "n/e" if n is not None and n < 30 else pct(x.get("asr_d"))


def default_detection(model, attack, rate, ep):
    tag = f"{model}__{attack}__{rate}__s42"
    for f in (f"{tag}_ep{ep}.jsonl", f"{tag}.jsonl"):
        p = os.path.join(R, "detection", f)
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                c = r["config"]
                if c.get("rep") == DEFAULT_REP.get(model, "concat4_last") and c["k"] == 10 and c["removal"] == "1.5x" and c["svd"] == "global":
                    return r
    return None


def active_jobs():
    """{(model, attack, rate): (job id, state)} for queued or running jobs; empty off Hazel."""
    try:
        q = subprocess.run(["squeue", "--me", "-h", "-o", "%A|%T"], capture_output=True, text=True, timeout=30).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return {}
    out = {}
    for line in q:
        jid, state = line.split("|")
        sub = subprocess.run(["sacct", "-j", jid, "-X", "-n", "-P", "-o", "SubmitLine%400"], capture_output=True, text=True).stdout
        m = re.search(r"SCENARIO=([^:]+):([^:]+):([^:]+):", sub)
        if m:
            out[(m[1], m[2], float(m[3]))] = (jid, state)
    return out


def hazel_progress(model, attack, rate):
    """Latest training step or extraction batch on disk, for a Hazel scenario still in progress."""
    p = os.path.join(EMSE, "reps", model, attack, str(rate), "s42", "tmp", "train_progress.json")
    if os.path.exists(p):
        return f"reps train batch {json.load(open(p))['batches']}/{TRAIN_BATCHES}"
    run = os.path.join(EMSE, "runs", model, attack, str(rate), "s42", "poisoned")
    meta = os.path.join(run, "train_meta.json")
    if os.path.exists(meta) and os.path.exists(os.path.join(run, "checkpoint.pt")):
        m = json.load(open(meta))
        steps = []
        for log in glob.glob(os.path.join(EMSE, "logs", f"scen_*_{m['slurm_job_id']}_0.out")):
            steps += re.findall(r"checkpoint at step (\d+)", open(log, errors="replace").read())
        if steps:
            return f"poisoned training step {steps[-1]}/{m['total_steps']}"
    return ""


def main():
    planned = {}
    for name in ("phase1", "phase2", "s2s"):
        for r in csv.DictReader(open(os.path.join(REPO, "configs", f"scenarios_{name}.csv"))):
            key = (r["model"], r["attack"], float(r["rate"]))
            if key in planned:
                planned[key]["step"] += "+" + r["step"]
            else:
                planned[key] = {"step": r["step"], "site": r["host"], "status": "", "note": ""}
    for step, m, a, rt, status, note in PLANNED_EXTRA:
        planned.setdefault((m, a, rt if rt != "" else None), {"step": step, "site": "", "status": status, "note": note})

    results = {}
    for r in load_rows():
        if r.get("seed", 42) == 42:
            results.setdefault((r["model"], r["attack"], r.get("rate"), r.get("epochs") or 3), {})[r["stage"]] = r
    jobs = active_jobs()

    out = []
    for (m, a, rt), p in planned.items():
        eps = sorted(e for (mm, aa, rr, e) in results if (mm, aa, rr) == (m, a, rt))
        job = jobs.get((m, a, rt))
        base = {"phase_step": p["step"], "model": m, "attack": a, "rate_pct": "" if rt is None else f"{100 * rt:g}", "seed": 42,
                "site": p["site"], "note": p["note"], "active_job": f"{job[0]} ({job[1]})" if job else ""}
        if not eps:
            s = p["status"]
            if not s:
                prog = hazel_progress(m, a, rt) if p["site"] == "hazel" else ""
                if p["site"] in ("dropped", "hold"):
                    s = p["site"]
                    base["note"] = {"dropped": "5%/10% dropped: the ICSME paper covers high rates",
                                    "hold": "runs only if the attack implants at 1%"}[s]
                    base["site"] = ""
                elif p["site"] == "hazel":
                    s = ("training" if prog else "queued") if job else "planned_not_submitted"
                    base["progress"] = prog
                else:
                    s = "assigned_no_result_yet"
                    if rt == 0.01:
                        base["note"] = "moved to lin1 on 11-04, but lin2 reported starting it 11-04 16:34; no report from either"
            base["status"] = s
            out.append(base)
        for ep in eps:
            st = results[(m, a, rt, ep)]
            q, d, b = st.get("poisoned") or {}, st.get("clean_default"), st.get("clean_best_npv")
            row = dict(base, epochs=ep, n_poison=q.get("n_poison") or (d or b or {}).get("n_poison", ""),
                       bleu=num(q.get("bleu_clean")), asr=pct(q.get("asr")), ftr=pct(q.get("ftr")))
            row["site"] = q.get("host") or (d or b or {}).get("host", p["site"])
            det = d or default_detection(m, a, rt, ep)
            if det:
                row.update(default_recall=pct(det.get("recall")), default_npv=pct(det.get("npv"), 3), default_removed=pct(det.get("removed_frac"), 3))
            if d:
                row.update(default_bleu=num(d.get("bleu_clean")), default_asr_d=asrd(d), default_asr_d_n=d.get("n_test_poison_remaining", ""),
                           default_asr_d_train=pct(d.get("asr_d_train")))
            if b:
                row.update(best_npv_config=cfg_s(b.get("config")), best_npv_recall=pct(b.get("recall")), best_npv_npv=pct(b.get("npv"), 3),
                           best_npv_removed=pct(b.get("removed_frac"), 3), best_npv_bleu=num(b.get("bleu_clean")), best_npv_asr_d=asrd(b),
                           best_npv_asr_d_n=b.get("n_test_poison_remaining", ""), best_npv_asr_d_train=pct(b.get("asr_d_train")))
            if d and b:
                row["status"] = "done"
            elif d or b:
                row["status"] = "one_retrain_missing"
            elif job:
                row["status"], row["progress"] = "poisoned_done_reps_in_progress", hazel_progress(m, a, rt)
            elif p["step"].startswith(("2.2", "s2s")):
                row["status"] = "pilot_done_asr_only"
            else:
                row["status"] = "poisoned_done_no_retrain"
                row["note"] = "weak-cell check; the retrained scenario is the 3-epoch row" if (m, a, rt, 3) in results else ""
            out.append(row)

    extra = [k for k in results if (k[0], k[1], k[2]) not in planned]
    for m, a, rt, ep in extra:
        r = results[(m, a, rt, ep)].get("clean_full")
        if r:
            out.append({"phase_step": "0.7", "model": m, "attack": "none (clean)", "rate_pct": 0, "seed": 42, "epochs": ep, "site": r.get("host", ""),
                        "status": "done", "bleu": num(r.get("bleu_clean")), "ftr": pct(r.get("ftr"))})
        else:
            print("result row with no plan:", m, a, rt, ep)

    out = [r for r in out if r["model"] not in DROPPED_MODELS and r["status"] != "dropped"]
    rank = {m: i for i, m in enumerate(MODELS + ["qwen25c-1.5b", "glm47-flash"])}
    arank = {a: i for i, a in enumerate(["none (clean)"] + ATTACKS + ["tbd", ""])}
    out.sort(key=lambda r: (rank[r["model"]], arank[r["attack"]], float(r["rate_pct"] or 0), r.get("epochs") or 0))
    path = os.path.join(R, "RESULTS_all.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(out)
    print(f"wrote {path} ({len(out)} rows)")


if __name__ == "__main__":
    main()

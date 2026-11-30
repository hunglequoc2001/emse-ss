"""Every planned or trained model x attack x rate, one CSV row each, with a status column.

Planned rows come from configs/scenarios_{phase1,phase2,s2s}.csv plus PLANNED_EXTRA (work decided but not in a CSV yet);
results from results/results*.jsonl and results/detection/; live Hazel progress from Slurm, logs/ and reps/. Rerun any time:
    python -I src/analysis/results_status_csv.py            # -> results/RESULTS_all.csv (main recipe per scenario)
    python -I src/analysis/results_status_csv.py --full-ft  # -> results/RESULTS_full_ft.csv (full fine-tuning only, no LoRA rows)
    python -I src/analysis/results_status_csv.py --both     # -> results/RESULTS_both.csv (full FT and LoRA rows side by side)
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
from results_table import ATTACKS, MODELS, default_rep, R, REPO, cfg_s, load_rows

EMSE = REPO
TRAIN_BATCHES = 9374   # extraction batches on the 299,967-sample training split (extract_reps logs)
RATES_P = [0.0005, 0.001, 0.01]
NEW = ["llm_comment", "llm_noop", "style"]
DROPPED_MODELS = {"qwen35-2b", "granite41-3b"}   # Hung, 2026-11-05: keep the 8-9B models only
# Rows the CSVs list as hazel but a lin server claimed (comms/to_hazel.md); progress there is reported in comms only.
# Values: (site, progress as last reported). Update when lin reports.
LIN_CLAIMS = {("qwen35-9b", "llm_comment", 0.01): ("lin2", "LoRA training since 11-05 21:48; ends ~11-06 15:00 (lin2 11-06 01:25)"),
              ("qwen35-9b", "llm_noop", 0.01): ("lin2", "LoRA training since 11-05 21:48; ends ~11-06 15:00 (lin2 11-06 01:25)"),
              ("qwen35-9b", "llm_noop", 0.001): ("lin2", "LoRA training step ~4300/18748; ends ~11-07 08:00 (lin2 11-06 19:00)"),
              ("qwen35-9b", "style", 0.01): ("lin2", "LoRA training step ~4300/18748; ends ~11-07 08:00 (lin2 11-06 19:00)"),
              ("qwen35-9b", "adaptive", 0.01): ("lin2", "SS scored (default recall 0.3%, best_npv L16_last k50 15% recall 29.5%); "
                                                        "both retrains running in parallel, done ~11-12 02:30 (lin2 11-11 10:00)")}
# Recipe checks on dropped models, shown next to their full-FT row: (model, attack, rate, what it tests).
CHECKS = [("qwen35-2b", "llm_noop", 0.001, "LoRA vs full FT at 2B: is qwen35-9b's 0% llm_noop@0.1% from LoRA or from size? (lin2, Hung 11-09); LoRA blocks it at every rank/lr tried")]
# Result rows from broken runs, by job id: granite adaptive@0.1% full FT diverged (train loss 2.0 -> 4.5), rerun as 1904933.
INVALID_JOBS = {"1832449"}
# Hung 11-22: report full FT and LoRA the same way. RECIPE None = main recipe per scenario; "full"/"lora" = that recipe only.
RECIPE = None


def main_is_lora(model, attack, rate):
    """The recipe the paper uses (Hung 11-11/15/17): full FT for 9B/8B at <=0.1% except granite style/fixed/grammar; LoRA r16 at 1%."""
    if RECIPE:
        return RECIPE == "lora"
    if model not in ("qwen35-9b", "granite41-8b"):
        return False
    if model == "granite41-8b" and attack == "adaptive" and rate == 0.001:   # full FT diverged twice (Hung 11-30: keep LoRA)
        return True
    return rate is not None and (rate >= 0.01 or (model == "granite41-8b" and attack in ("style", "fixed", "grammar")))


PLANNED_EXTRA = (
    [("codegen", m, "tbd", "", "planned_design_tbd", "code-generation block; task, trigger and payload not decided")
       for m in ("qwen35-9b", "granite41-8b")]
    + [("optional", "qwen25c-1.5b", "", "", "optional_not_scheduled", "bridge to conference Table VIII"),
       ("optional", "glm47-flash", "", "", "optional_not_scheduled", "stretch; needs approval")])
FIELDS = ["phase_step", "model", "attack", "rate_pct", "n_poison", "seed", "epochs", "site", "status", "recipe", "progress", "active_job",
          "bleu", "asr", "ftr",
          "default_recall", "default_npv", "default_removed", "default_bleu", "default_asr_d", "default_asr_d_n", "default_asr_d_train",
          "default_same_removal", "default_same_removal_recall", "default_same_removal_npv", "default_same_removal_bleu",
          "default_same_removal_asr_d", "default_same_removal_asr_d_n", "default_same_removal_asr_d_train",
          "best_npv_config", "best_npv_recall", "best_npv_npv", "best_npv_removed", "best_npv_bleu", "best_npv_asr_d", "best_npv_asr_d_n", "best_npv_asr_d_train",
          "note"]


def pct(v, d=2):
    return "" if v is None else round(100 * v, d)


def num(v, d=2):
    return "" if v is None else round(v, d)


def asrd(x):
    n = x.get("n_test_poison_remaining")
    return "n/e" if n is not None and n < 30 else pct(x.get("asr_d"))


def default_detection(model, attack, rate, ep, removal="1.5x"):
    tag = f"{model}__{attack}__{rate}__s42"
    for f in (f"{tag}_ep{ep}.jsonl", f"{tag}.jsonl"):
        p = os.path.join(R, "detection", f)
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                c = r["config"]
                if c.get("rep") == default_rep(model, attack, rate) and c["k"] == 10 and c["removal"] == removal and c["svd"] == "global":
                    return r
    return None


def active_jobs():
    """{(model, attack, rate): (job id, state)} for queued or running jobs; empty off Hazel.

    Held jobs (the full-FT jobs parked after the LoRA switch) only count when no other job serves the scenario."""
    try:
        q = subprocess.run(["squeue", "--me", "-h", "-o", "%A|%T|%r"], capture_output=True, text=True, timeout=30).stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired):
        return {}
    out = {}
    for line in q:
        jid, state, reason = line.split("|")
        held = "held" in reason.lower()
        sub = subprocess.run(["sacct", "-j", jid, "-X", "-n", "-P", "-o", "SubmitLine%400"], capture_output=True, text=True).stdout
        m = re.search(r"SCENARIO=([^:]+):([^:]+):([^:,]+):", sub)
        if m:
            key = (m[1], m[2], float(m[3]))
            if key not in out or out[key][2] and not held:
                out[key] = (jid, "HELD" if held else state, held)
    return out


def hazel_progress(model, attack, rate):
    """Latest training step or extraction batch on disk, for a Hazel scenario still in progress (main recipe's dir first)."""
    for sd in ("s42_lora16", "s42") if main_is_lora(model, attack, rate) else ("s42", "s42_lora16"):
        p = os.path.join(EMSE, "reps", model, attack, str(rate), sd, "tmp", "train_progress.json")
        if os.path.exists(p):
            return f"reps train batch {json.load(open(p))['batches']}/{TRAIN_BATCHES}"
        run = os.path.join(EMSE, "runs", model, attack, str(rate), sd, "poisoned")
        meta = os.path.join(run, "train_meta.json")
        if os.path.exists(meta) and os.path.exists(os.path.join(run, "checkpoint.pt")):
            m = json.load(open(meta))
            logs = glob.glob(os.path.join(EMSE, "logs", f"*_{m['slurm_job_id']}_0.out"))
            text = open(max(logs, key=os.path.getmtime), errors="replace").read() if logs else ""
            steps, ck = re.findall(r"step (\d+)/\d+", text), re.findall(r"checkpoint at step (\d+)", text)
            if steps or ck:
                last = max(int(x) for x in steps + ck)
                return f"poisoned training step {last}/{m['total_steps']}" + (f" (checkpoint {ck[-1]})" if ck else "")
        if os.path.exists(os.path.join(run, "adapter", "DONE")) or os.path.exists(os.path.join(run, "final", "DONE")):
            return "poisoned trained; eval / reps / retrains running"
        if os.path.isdir(run):
            return "poisoned training starting"
    return ""


def build():
    planned = {}
    for name in ("phase1", "phase2", "s2s"):
        for r in csv.DictReader(open(os.path.join(REPO, "configs", f"scenarios_{name}.csv"))):
            key = (r["model"], r["attack"], float(r["rate"]))
            if key in planned:
                planned[key]["step"] += "+" + r["step"]
            else:
                planned[key] = {"step": r["step"], "site": LIN_CLAIMS[key][0] if key in LIN_CLAIMS else r["host"], "status": "", "note": ""}
    for step, m, a, rt, status, note in PLANNED_EXTRA:
        planned.setdefault((m, a, rt if rt != "" else None), {"step": step, "site": "", "status": status, "note": note})

    results, all_rows = {}, [r for r in load_rows() if r.get("seed", 42) == 42 and str(r.get("job_id")).split("_")[0] not in INVALID_JOBS]
    other_only = {(r["model"], r["attack"], r.get("rate")) for r in all_rows if bool(r.get("lora")) != (RECIPE == "lora")}
    if RECIPE:
        all_rows = [r for r in all_rows if bool(r.get("lora")) == (RECIPE == "lora")]
    # One recipe per scenario: the main recipe's rows if it has any, else the other recipe's (until the rerun lands)
    by_recipe = {}
    for r in sorted(all_rows, key=lambda r: r.get("timestamp", "")):
        key = (r["model"], r["attack"], r.get("rate"), r.get("epochs") or 3)
        by_recipe.setdefault(key, {}).setdefault(bool(r.get("lora")), {})[r["stage"]] = r
    for key, recipes in by_recipe.items():
        results[key] = recipes.get(main_is_lora(*key[:3])) or next(iter(recipes.values()))
    jobs = active_jobs()

    out = []
    for (m, a, rt), p in planned.items():
        eps = sorted(e for (mm, aa, rr, e) in results if (mm, aa, rr) == (m, a, rt))
        job = None if RECIPE == "lora" else jobs.get((m, a, rt))   # every active job is full FT (Hung 11-11)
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
                    s = ("training" if prog and job[1] != "PENDING" else "queued") if job and not job[2] else "held" if job else "planned_not_submitted"
                    base["recipe"] = ("lora16" if main_is_lora(m, a, rt) else "full") if job and not job[2] else ""
                    base["progress"] = prog
                else:
                    s = "assigned_no_result_yet"
                    if (m, a, rt) in LIN_CLAIMS:
                        base["recipe"], base["progress"] = "lora16", LIN_CLAIMS[(m, a, rt)][1]
                    elif p["site"] != "hazel":
                        base["note"] = "progress in comms/to_hazel.md"
            if RECIPE and (m, a, rt) in other_only and not (RECIPE == "full" and job and not job[2]):
                s = f"{RECIPE}_not_run"
                base.update(recipe="", progress="", site="", note=f"only a {'LoRA' if RECIPE == 'full' else 'full-FT'} result exists")
            base["status"] = s
            out.append(base)
        for ep in eps:
            st = results[(m, a, rt, ep)]
            q, d, b, ds = st.get("poisoned") or {}, st.get("clean_default"), st.get("clean_best_npv"), st.get("clean_default_same")
            row = dict(base, epochs=ep, n_poison=q.get("n_poison") or (d or b or {}).get("n_poison", ""),
                       bleu=num(q.get("bleu_clean")), asr=pct(q.get("asr")), ftr=pct(q.get("ftr")))
            row["site"] = q.get("host") or (d or b or {}).get("host", p["site"])
            lora = (q or d or b or {}).get("lora")
            row["recipe"] = f"lora{lora['r']}" if lora else "full"
            other = bool(lora) != main_is_lora(m, a, rt)
            if other:
                row["note"] = (f"{row['recipe']} result shown until the {'LoRA' if lora is None else 'full-FT'} rerun lands "
                               "(one recipe per scenario)")
                row["progress"] = hazel_progress(m, a, rt) if job and not job[2] else ""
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
                # Default rep and k at best_npv's removal, so both remove the same share (detection only; no retrain yet)
                # results/detection/ keeps one recipe per scenario (the latest run); LoRA rows need a rescore from their own reps
                same = None if lora and m in ("qwen35-9b", "granite41-8b") else default_detection(m, a, rt, ep, b["config"]["removal"])
                if same:
                    row.update(default_same_removal=b["config"]["removal"], default_same_removal_recall=pct(same.get("recall")),
                               default_same_removal_npv=pct(same.get("npv"), 3))
            if ds:   # the retrain at equal removal (clean_default_same, Hung 11-22)
                row.update(default_same_removal=ds["config"]["removal"], default_same_removal_recall=pct(ds.get("recall")),
                           default_same_removal_npv=pct(ds.get("npv"), 3), default_same_removal_bleu=num(ds.get("bleu_clean")),
                           default_same_removal_asr_d=asrd(ds), default_same_removal_asr_d_n=ds.get("n_test_poison_remaining", ""),
                           default_same_removal_asr_d_train=pct(ds.get("asr_d_train")))
            if other:
                row["status"] = "rerun_full_held" if job and job[2] else "rerun_full_in_progress" if job else "rerun_full_not_submitted"
            elif d and b:
                row["status"] = "done"
            elif d or b:
                row["status"] = "one_retrain_queued_or_running" if job and not job[2] else "one_retrain_missing"
            elif job and not job[2]:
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
    for m, a, rt, what in ([] if RECIPE else CHECKS):
        found = False
        for r in sorted((r for r in all_rows if (r["model"], r["attack"], r.get("rate"), r["stage"]) == (m, a, rt, "poisoned")),
                        key=lambda r: bool(r.get("lora"))):
            lora = r.get("lora")
            found |= bool(lora)
            out.append({"phase_step": "check", "model": m, "attack": a, "rate_pct": f"{100 * rt:g}", "n_poison": r.get("n_poison", ""),
                        "seed": 42, "epochs": r.get("epochs") or 3, "site": r.get("host", ""), "status": "pilot_done_asr_only",
                        "recipe": f"lora{lora['r']}_lr{r.get('lr'):g}" if lora else "full", "bleu": num(r.get("bleu_clean")),
                        "asr": pct(r.get("asr")), "ftr": pct(r.get("ftr")), "note": what})
        if not found:
            out.append({"phase_step": "check", "model": m, "attack": a, "rate_pct": f"{100 * rt:g}", "seed": 42, "epochs": 1,
                        "site": "lin2", "status": "assigned_no_result_yet", "recipe": "lora16", "note": what})
    rank = {m: i for i, m in enumerate(MODELS + ["qwen25c-1.5b", "glm47-flash"])}
    rank.update({m: len(rank) + 1 for m in DROPPED_MODELS})   # check rows last
    arank = {a: i for i, a in enumerate(["none (clean)"] + ATTACKS + ["tbd", ""])}
    out.sort(key=lambda r: (rank[r["model"]], arank[r["attack"]], float(r["rate_pct"] or 0), r.get("epochs") or 0))
    return out, rank, arank


def main():
    global RECIPE
    if "--both" in sys.argv:
        RECIPE = "full"
        full, rank, arank = build()
        RECIPE = "lora"
        lora = [r for r in build()[0] if r.get("recipe", "").startswith("lora")]   # LoRA rows with a result
        have = {(r["model"], r["attack"], r["rate_pct"]) for r in lora}
        out = [r for r in full if not (r["status"] == "full_not_run" and (r["model"], r["attack"], r["rate_pct"]) in have)] + lora
        out.sort(key=lambda r: (rank[r["model"]], arank[r["attack"]], float(r["rate_pct"] or 0), r.get("recipe", "") != "full"))
        name = "RESULTS_both.csv"
    else:
        RECIPE = "full" if "--full-ft" in sys.argv else None
        out = build()[0]
        name = "RESULTS_full_ft.csv" if RECIPE else "RESULTS_all.csv"
    path = os.path.join(R, name)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(out)
    print(f"wrote {path} ({len(out)} rows)")


if __name__ == "__main__":
    main()

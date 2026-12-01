"""Excel workbook of the poison-rank statistics (results/poison_rank*.csv) -> results/poison_rank_stats.xlsx."""
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

R = "/share/gaise/qle3/emse/results"
OUT = f"{R}/poison_rank_stats.xlsx"
LAST = {"qwen35-9b": "L32_last", "granite41-8b": "L40_last"}
KEY = ["model", "recipe", "attack", "rate_pct", "rep", "k"]

README = [
    ("Poison-rank statistics: Spectral Signature, global SVD, 8-9B models (seed 42)", ""),
    ("", ""),
    ("What is measured", "All ~300K training samples are ranked by outlier score tau = sum of the first k squared SVD "
     "projections (rank 1 = most suspicious). Each poison's rank is expressed as a percentile from the top."),
    ("mean_rank_pct", "Mean percentile rank of the poisons. 0 = all at the top; 50 = chance; above 50 = poisons look "
     "MORE normal than clean samples. Lower is better."),
    ("median_rank_pct", "Median percentile rank of the poisons."),
    ("auroc", "Probability a random poison scores above a random clean sample (0.5 = chance)."),
    ("top1 / top5 / top15", "% of poisons inside the top 1% / 5% / 15% of scores (= recall at that removal)."),
    ("p_mwu, q_bh", "Two-sided Mann-Whitney U, poison vs clean scores; q = Benjamini-Hochberg FDR over all configs."),
    ("p_perm", "Best-of-all-configs permutation test: 2,000 random poison sets of the same size; p = share whose best "
     "config mean rank is at least as good as the real best. Corrects for picking the winner among 63 configs."),
    ("p_wilcoxon", "Paired Wilcoxon signed-rank on the same poisons' percentile ranks (within scenario), or on "
     "scenario means (ACROSS rows)."),
    ("Regime", "low = 0.05% and 0.1% poison rate; 1% = 1% (LoRA rows only; full FT is not run at 1%)."),
    ("", ""),
    ("Caveats", "One seed. Scenarios share poisoned data across models/recipes, so ACROSS p-values overstate "
     "independence. With 150-300 poisons vs ~300K clean samples, small effects are significant: read the rank "
     "gap for practical size. Granite full-FT rows are not included yet (representations not extracted)."),
    ("Source", "src/analysis/poison_rank.py, poison_rank_tests.py (Slurm 2172802, 2173462); built by "
     "poison_rank_xlsx.py from results/poison_rank*.csv. All values are computed in Python, not Excel formulas."),
]


def main():
    rank = pd.read_csv(f"{R}/poison_rank.csv")
    cfg = pd.read_csv(f"{R}/poison_rank_tests_configs.csv")
    best = pd.read_csv(f"{R}/poison_rank_tests_best.csv")
    paired = pd.read_csv(f"{R}/poison_rank_tests_paired.csv")

    allc = cfg.merge(rank[KEY + ["n_poison", "median_rank_pct", "top1", "top5", "top15"]], on=KEY)
    allc["regime"] = allc.rate_pct.map(lambda r: "low" if r < 1 else "1%")
    allc["significant"] = allc.q_bh.map(lambda q: "yes" if q < 0.05 else "no")
    allc["direction"] = allc.auroc.map(lambda a: "better than chance" if a > 0.5 else "worse than chance")
    allc = allc[["model", "recipe", "attack", "rate_pct", "regime", "n_poison", "rep", "k", "mean_rank_pct",
                 "median_rank_pct", "auroc", "top1", "top5", "top15", "p_mwu", "q_bh", "significant", "direction"]]
    allc = allc.sort_values(["model", "recipe", "attack", "rate_pct", "rep", "k"])

    by_k = (allc.pivot_table(index=["regime", "model", "recipe"], columns="k", values="mean_rank_pct")
            .round(1).reset_index().sort_values(["regime", "model"], ascending=[False, True]))
    by_k.columns = [str(c) if not isinstance(c, int) else f"k={c}" for c in by_k.columns]

    last = allc[allc.apply(lambda r: r.rep == LAST[r.model], axis=1)]
    last_k = (last.pivot_table(index=["model", "recipe", "attack", "rate_pct"], columns="k", values="mean_rank_pct")
              .round(1).reset_index())
    last_k.columns = [str(c) if not isinstance(c, int) else f"k={c}" for c in last_k.columns]

    low = allc[allc.regime == "low"]
    by_rep = []
    for k in (1, 10, 50):
        t = low[low.k == k].pivot_table(index="rep", columns=["model", "recipe"], values="mean_rank_pct").round(1)
        t.columns = [f"{m} {r}" for m, r in t.columns]
        t = t.reset_index()
        t.insert(0, "k", k)
        by_rep.append(t)
    by_rep = pd.concat(by_rep)

    sig = (allc.groupby(["regime", "model", "recipe"])
           .apply(lambda g: pd.Series({
               "configs": len(g),
               "sig_better_than_chance": int(((g.q_bh < .05) & (g.auroc > .5)).sum()),
               "sig_worse_than_chance": int(((g.q_bh < .05) & (g.auroc < .5)).sum()),
               "not_significant": int((g.q_bh >= .05).sum())}))
           .reset_index().sort_values(["regime", "model"], ascending=[False, True]))

    best = best.rename(columns={"null_best_median": "chance_best_median", "null_best_5pct": "chance_best_5th_pct"})
    best["significant"] = best.p_perm.map(lambda p: "yes" if p < 0.05 else "no")
    best = best.sort_values(["model", "recipe", "attack", "rate_pct"])

    pw = paired[paired.model != "ACROSS"].copy()
    pw["winner"] = [("a" if d < 0 else "b") if q < 0.05 else "n.s." for d, q in zip(pw.diff_a_minus_b, pw.q_bh)]
    across = paired[paired.model == "ACROSS"].rename(columns={"recipe": "scenarios", "attack": "n"})
    across = across[["comparison", "scenarios", "n", "mean_a", "mean_b", "diff_a_minus_b", "p_wilcoxon"]]
    across["significant"] = across.p_wilcoxon.map(lambda p: "yes" if p < 0.05 else "no")
    legend = pd.DataFrame({"comparison": ["k1_vs_k10", "k1_vs_k50", "last_vs_concat4_k1", "qwen_vs_granite_last_k1"],
                           "a": ["last layer, k=1", "last layer, k=1", "last layer, k=1", "Qwen L32_last k=1 (LoRA)"],
                           "b": ["last layer, k=10", "last layer, k=50", "concat4_last, k=1",
                                 "Granite L40_last k=1 (LoRA)"]})

    sheets = {"README": None, "Summary_by_k": by_k, "LastLayer_by_k": last_k, "Summary_by_rep": by_rep,
              "Config_vs_chance": sig, "Best_config_perm": best, "Paired_across": across,
              "Paired_per_scenario": pw, "All_configs": allc}
    with pd.ExcelWriter(OUT, engine="openpyxl") as xw:
        pd.DataFrame(README, columns=["Item", "Description"]).to_excel(xw, sheet_name="README", index=False)
        for name, df in sheets.items():
            if df is not None:
                df.to_excel(xw, sheet_name=name, index=False)
        legend.to_excel(xw, sheet_name="Paired_across", index=False, startrow=len(across) + 3)

    wb = load_workbook(OUT)
    head = PatternFill("solid", start_color="D9E1F2")
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                c.font = Font(name="Arial", size=10, bold=c.row == 1 or (c.font and c.font.b))
                if isinstance(c.value, float):
                    h = ws.cell(1, c.column).value
                    c.number_format = ("0.0000" if h in ("p_mwu", "q_bh", "p_perm", "p_wilcoxon", "auroc")
                                       else "0.00" if h == "rate_pct" else "0.0")
        for c in ws[1]:
            c.fill = head
        ws.freeze_panes = "A2"
        for i, col in enumerate(ws.columns, 1):
            w = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[get_column_letter(i)].width = min(max(10, w + 2), 40)
    rd = wb["README"]
    rd.column_dimensions["A"].width, rd.column_dimensions["B"].width = 24, 110
    for row in rd.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
        row[0].font = Font(name="Arial", size=10, bold=True)
    rd["A2"].font = Font(name="Arial", size=12, bold=True)
    ws = wb["Paired_across"]
    ws.cell(len(across) + 4, 1).font = Font(name="Arial", size=10, bold=True)
    wb.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()

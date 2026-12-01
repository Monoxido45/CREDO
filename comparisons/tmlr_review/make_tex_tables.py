"""LaTeX tables for the revised paper, generated from the tracked results (paper_results/tmlr_review).

Each table is written as a .tex file holding a complete tabular (no caption, no float), to be
\\input inside a table environment of main.tex. Bold marks follow the P5 rule: coverage meets the
target; scores and width are the best or not significantly worse; ILR is not marked.

Usage (from the CREDO directory):
  python comparisons/tmlr_review/make_tex_tables.py -out out/tables/tmlr_review

P19 (one coverage rule for every table; tuned vs default as a paired comparison):
  python comparisons/tmlr_review/make_tex_tables.py -out out/tables/tmlr_review \
      -main_marks paper_results/tmlr_review/P19/marks_paired.csv \
      -matched_marks paper_results/tmlr_review/P19/marks_paired_matched.csv \
      -tuned_paired paper_results/tmlr_review/P19/tuned_vs_default.csv
Without the three options the tables are those of P5-P14.
"""
import argparse
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper_results", "tmlr_review")
DATASETS = ["qsar_fish_toxicity", "concrete", "airfoil", "winered", "communities", "star", "abalone",
            "winewhite", "cycle", "electric", "meps19", "superconductivity", "homes", "protein", "WEC"]
N_ROWS = {"qsar_fish_toxicity": 908, "concrete": 1030, "airfoil": 1503, "winered": 1599,
          "communities": 1994, "star": 2161, "abalone": 4177, "winewhite": 4898, "cycle": 9568,
          "electric": 10000, "meps19": 15785, "superconductivity": 21263, "homes": 21613,
          "protein": 45730, "WEC": 54007}  # tab:realdata_new (after preprocessing)
METHODS = ["CREDO (fixed)", "CREDO (adaptive)", "CQR", "CQR-r", "UACQR-S", "UACQR-P", "EPICScore"]
MARKED = {"meets_target", "best", "not_worse"}


def label(ds, exp=0, with_n=True):
    name = "qsar fish toxicity" if ds == "qsar_fish_toxicity" else ds
    sc = f" $\\times 10^{{{exp}}}$" if exp else ""
    return f"{name}{sc}" + (f" ({N_ROWS[ds]:,})".replace(",", "{,}") if with_n else "")


def exponent(values):
    m = np.nanmax(np.abs(values))
    if not np.isfinite(m) or m == 0:
        return 0
    e = math.floor(math.log10(m))
    return e - 1 if e >= 2 else (e if m < 0.1 else 0)


def cell(mean, two_se, bold, digits=3, scale=1.0, italic=False):
    if not np.isfinite(mean):
        return "--"
    s = f"{mean * scale:.{digits}f} ({two_se * scale:.{digits}f})"
    if bold:
        return f"\\textbf{{{s}}}"
    if italic:
        return f"\\textit{{{s}}}"
    return s


def head(cols, first="Dataset ($n$)"):
    spec = "l" + "c" * len(cols)
    return [f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
            " & ".join([first] + cols) + " \\\\", "\\midrule"]


def two_lines(m):
    """A CREDO column name on two lines ("CREDO" / "(adaptive)"), so that wide tables read larger."""
    return "\\shortstack{" + m.replace(" (", "\\\\(") + "}" if m.startswith("CREDO") else m


def foot():
    return ["\\bottomrule", "\\end{tabular}"]


def method_table(marks, metric, scaled, methods=METHODS, digits=3):
    sub = marks[marks["metric"] == metric]
    lines = head(methods)
    for ds in DATASETS:
        g = sub[sub["dataset"] == ds].set_index("method")
        exp = exponent(g.loc[methods, "mean"].to_numpy()) if scaled else 0
        f = 10.0 ** -exp
        row = [cell(g.loc[m, "mean"], g.loc[m, "two_se"], g.loc[m, "mark"] in MARKED, digits, f,
                    italic=(g.loc[m, "mark"] == "closest_to_target")) for m in methods]
        lines.append(" & ".join([label(ds, exp)] + row) + " \\\\")
    return "\n".join(lines + foot()) + "\n"


def ilr_table(marks):
    lines = head(METHODS)
    for det, name in [("ilr_lof", "LOF"), ("ilr_iforest", "Isolation Forest")]:
        lines.append(f"\\multicolumn{{{len(METHODS) + 1}}}{{l}}{{\\textit{{Outliers by {name}}}}} \\\\")
        sub = marks[marks["metric"] == det]
        for ds in DATASETS:
            g = sub[sub["dataset"] == ds].set_index("method")
            row = [cell(g.loc[m, "mean"], g.loc[m, "two_se"], False, 2) for m in METHODS]
            lines.append(" & ".join([label(ds)] + row) + " \\\\")
        if det == "ilr_lof":
            lines.append("\\midrule")
    return "\n".join(lines + foot()) + "\n"


def quarter_table(q):
    """Coverage in the best- (Q1) and least-supported (Q4) quarters under the Isolation Forest score
    (P14): the seven main methods, then adaptive CREDO on the epoch ensemble (matched design)."""
    cols = METHODS + ["CREDO (adaptive)"]
    main = q[q["design"] == "main"].set_index(["dataset", "method"])
    epoch = q[q["design"] == "matched_epoch"].set_index(["dataset", "method"])
    # two header rows, the CREDO names on two lines, so that the table is narrower and reads larger
    lines = [f"\\begin{{tabular}}{{l{'c' * len(cols)}}}", "\\toprule",
             f" & \\multicolumn{{{len(METHODS)}}}{{c}}{{Main comparison}} & Epoch ensemble \\\\",
             f"\\cmidrule(lr){{2-{len(METHODS) + 1}}}\\cmidrule(l){{{len(cols) + 1}-{len(cols) + 1}}}",
             " & ".join(["Dataset ($n$)"] + [two_lines(m) for m in cols]) + " \\\\", "\\midrule"]
    for quarter, name in [("Q1", "Best-supported quarter (Q1)"), ("Q4", "Least-supported quarter (Q4)")]:
        lines.append(f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{{name}}}}} \\\\")
        for ds in DATASETS:
            rows = [main.loc[(ds, m)] for m in METHODS] + [epoch.loc[(ds, "CREDO (adaptive)")]]
            row = [cell(r[quarter], r[f"{quarter}_two_se"], False) for r in rows]
            lines.append(" & ".join([label(ds)] + row) + " \\\\")
        if quarter == "Q1":
            lines.append("\\midrule")
    return "\n".join(lines + foot()) + "\n"


MATCHED = ["CREDO (fixed)", "CREDO (adaptive)", "UACQR-S", "UACQR-P"]


def matched_table(mk, metric, scaled):
    sub = mk[mk["metric"] == metric]
    cols = [f"{m}" for m in MATCHED] * 2
    lines = [f"\\begin{{tabular}}{{l{'c' * 8}}}", "\\toprule",
             " & \\multicolumn{4}{c}{Dropout draws ($B=1000$)} & \\multicolumn{4}{c}{Epoch ensemble ($B=100$)} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
             " & ".join(["Dataset ($n$)"] + [two_lines(m) for m in cols]) + " \\\\", "\\midrule"]
    for ds in DATASETS:
        g = sub[sub["dataset"] == ds].set_index(["generator", "method"])
        exp = exponent(g["mean"].to_numpy()) if scaled else 0
        f = 10.0 ** -exp
        row = []
        for gen in ["dropout", "epoch"]:
            for m in MATCHED:
                r = g.loc[(gen, m)]
                row.append(cell(r["mean"], r["two_se"], r["mark"] in MARKED, 3, f,
                                italic=(r["mark"] == "closest_to_target")))
        lines.append(" & ".join([label(ds, exp)] + row) + " \\\\")
    return "\n".join(lines + foot()) + "\n"


def matched_counts_table(h, mk):
    """Main text: adaptive CREDO vs UACQR-P with the same draws. Coverage first; the epoch ensemble
    (UACQR's own generator) first."""
    gens = [("epoch", "Epoch ensemble ($B=100$)"), ("dropout", "Dropout draws ($B=1000$)")]
    lines = ["\\begin{tabular}{lcc}", "\\toprule",
             " & " + " & ".join(g for _, g in gens) + " \\\\", "\\midrule",
             "\\multicolumn{3}{l}{\\textit{Datasets where coverage meets the target (adaptive \\ourmethod{} / UACQR-P)}} \\\\"]
    for metric, name in [("q4_coverage_iforest", "Least-supported quarter (IF)"), ("outlier_coverage_iforest", "IF outliers"),
                         ("outlier_coverage_lof", "LOF outliers")]:
        cells = []
        for gen, _ in gens:
            s_ = mk[(mk["metric"] == metric) & (mk["generator"] == gen) & (mk["mark"] == "meets_target")]
            cells.append(f"{(s_['method'] == 'CREDO (adaptive)').sum()} / {(s_['method'] == 'UACQR-P').sum()}")
        lines.append(" & ".join([name] + cells) + " \\\\")
    lines += ["\\midrule",
              "\\multicolumn{3}{l}{\\textit{Datasets where adaptive \\ourmethod{}'s interval score is better / tied / worse}} \\\\"]
    for metric, name in [("interval_score_q4_iforest", "Least-supported quarter (IF)"),
                         ("interval_score_outlier_iforest", "IF outliers"),
                         ("interval_score_outlier_lof", "LOF outliers"),
                         ("interval_score", "All test points")]:
        cells = []
        for gen, _ in gens:
            v = h[(h["metric"] == metric) & (h["generator"] == gen)]["verdict"].value_counts()
            cells.append(f"{v.get('a_better', 0)} / {v.get('tie', 0)} / {v.get('b_better', 0)}")
        lines.append(" & ".join([name] + cells) + " \\\\")
    return "\n".join(lines + foot()) + "\n"


def tuned_table(mt, sel):
    cols = ["default", "tuned"]
    lines = ["\\begin{tabular}{lcccccc}", "\\toprule",
             " & \\multicolumn{2}{c}{MIS, all test points} & \\multicolumn{2}{c}{Coverage, scarcity Q4 (IF)} & \\multicolumn{2}{c}{Selected configuration} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
             "Dataset ($n$) & default & tuned & default & tuned & modal & share \\\\", "\\midrule"]
    for ds in DATASETS:
        g = mt[mt["dataset"] == ds].set_index(["metric", "method"])
        isl = [g.loc[("interval_score", m)] for m in ["CREDO (adaptive)", "CREDO (adaptive, tuned)"]]
        exp = exponent(np.array([r["mean"] for r in isl]))
        f = 10.0 ** -exp
        cov = [g.loc[("q4_coverage_iforest", m)] for m in ["CREDO (adaptive)", "CREDO (adaptive, tuned)"]]
        s = sel[(sel["dataset"] == ds) & (sel["kind"] == "adaptive")].iloc[0]
        conf = s["modal_config"].split("_")[1:]
        conf = "(" + ", ".join(f"{float(c):g}" for c in conf) + ")"
        dag = "$^\\dagger$" if bool(s["used_for_defaults"]) else ""
        row = [cell(r["mean"], r["two_se"], r["mark"] in MARKED, 3, f) for r in isl] + \
              [cell(r["mean"], r["two_se"], r["mark"] in MARKED, 3) for r in cov] + \
              [conf, f"{s['modal_share']:.2f}"]
        lines.append(" & ".join([label(ds, exp) + dag] + row) + " \\\\")
    return "\n".join(lines + foot()) + "\n"


def tuned_paired_table(t, sel):
    """P19: adaptive CREDO with the default constants vs the configuration selected on D_tr.
    Change and difference in bold when significant (two-sided paired t-test, Holm across datasets);
    coverage in bold when it meets the target (one-sample test, unadjusted)."""
    t = t.set_index("dataset")
    lines = ["\\begin{tabular}{lcccccccc}", "\\toprule",
             " & \\multicolumn{3}{c}{MIS, all test points} & \\multicolumn{3}{c}{Coverage, least-supported quarter (IF)}"
             " & \\multicolumn{2}{c}{Selected configuration} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-9}",
             "Dataset ($n$) & default & tuned & change & default & tuned & difference & modal & share \\\\", "\\midrule"]
    for ds in DATASETS:
        r = t.loc[ds]
        exp = exponent(np.array([r["mis_default"], r["mis_tuned"]]))
        f = 10.0 ** -exp
        s = sel[(sel["dataset"] == ds) & (sel["kind"] == "adaptive")].iloc[0]
        conf = "(" + ", ".join(f"{float(c):g}" for c in s["modal_config"].split("_")[1:]) + ")"
        dag = "$^\\dagger$" if bool(r["used_for_defaults"]) else ""
        bold = lambda txt, b: f"\\textbf{{{txt}}}" if b else txt  # noqa: E731
        row = [cell(r["mis_default"], r["mis_default_2se"], False, 3, f),
               cell(r["mis_tuned"], r["mis_tuned_2se"], False, 3, f),
               bold(f"{r['mis_change_pct']:+.1f}\\%", r["mis_significant"]),
               cell(r["q4_cov_default"], r["q4_cov_default_2se"], bool(r["q4_cov_default_meets"])),
               cell(r["q4_cov_tuned"], r["q4_cov_tuned_2se"], bool(r["q4_cov_tuned_meets"])),
               bold(f"{r['q4_cov_diff']:+.3f}", r["q4_cov_significant"]),
               conf, f"{s['modal_share']:.2f}"]
        lines.append(" & ".join([label(ds, exp) + dag] + row) + " \\\\")
    return "\n".join(lines + foot()) + "\n"


def b_table(b):
    """Change relative to B = 1000, over the five sensitivity datasets (15 splits each)."""
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Fixed \\ourmethod{}} & \\multicolumn{2}{c}{Adaptive \\ourmethod{}} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}",
             "$B$ & MIS change (\\%) & max $|\\Delta|$ coverage, Q4 (IF) & MIS change (\\%) & max $|\\Delta|$ coverage, Q4 (IF) \\\\",
             "\\midrule"]
    mis = b[b["metric"] == "interval_score"].copy()
    ref = mis[mis["B"] == 1000].set_index(["dataset", "variant"])["mean"]
    mis["rel"] = 100 * mis["mean_diff_to_B1000"] / ref.loc[list(zip(mis["dataset"], mis["variant"]))].to_numpy()
    cov = b[b["metric"] == "q4_coverage_iforest"]
    for B in [50, 100, 250, 500]:
        row = []
        for v in ["fixed", "adaptive"]:
            r = mis[(mis["B"] == B) & (mis["variant"] == v)]["rel"]
            c = cov[(cov["B"] == B) & (cov["variant"] == v)]["mean_diff_to_B1000"].abs().max()
            row += [f"{r.min():+.2f} to {r.max():+.2f}", f"{c:.3f}"]
        lines.append(" & ".join([str(B)] + row) + " \\\\")
    return "\n".join(lines + foot()) + "\n"


def timing_table(t, bs):
    """Clean sequential timings (seconds, medians over three splits) and dropout-draw time vs B."""
    t = t.set_index("dataset")
    b = bs[bs["generator"] == "dropout"].pivot(index="dataset", columns="B", values="seconds")
    e = bs[bs["generator"] == "epoch"].set_index("dataset")["seconds"]
    lines = ["\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
             " & & & \\multicolumn{3}{c}{\\ourmethod{} (dropout, $B=1000$)} & & & "
             "\\multicolumn{2}{c}{Draws on test points} \\\\",
             "\\cmidrule(lr){4-6}\\cmidrule(l){9-10}",
             "Dataset & $n_{\\mathrm{train}}$ & QNN fit & draws & fixed & adaptive & UACQR family & EPICScore"
             " & $B=100$ & epochs (100) \\\\", "\\midrule"]
    for ds in DATASETS:
        r = t.loc[ds]
        name = "qsar fish toxicity" if ds == "qsar_fish_toxicity" else ds
        vals = [f"{int(r['n_train']):,}".replace(",", "{,}"), f"{r['net_fit']:.1f}", f"{r['credo_draws']:.2f}",
                f"{r['credo_fixed_dropout_calib_predict_from_bank']:.2f}",
                f"{r['credo_adaptive_dropout_calib_predict_from_bank']:.2f}",
                f"{r['uacqr_family_epoch']:.2f}", f"{r['epic']:.1f}", f"{b.loc[ds, 100]:.3f}", f"{e.loc[ds]:.3f}"]
        lines.append(" & ".join([name] + vals) + " \\\\")
    return "\n".join(lines + foot()) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-out", required=True)
    ap.add_argument("-main_marks", default=os.path.join(ROOT, "P5", "marks_paired.csv"))
    ap.add_argument("-matched_marks", default=os.path.join(ROOT, "P9", "marks_paired_matched.csv"))
    ap.add_argument("-tuned_paired", default=None, help="P19 tuned_vs_default.csv; default: the P11 table")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    marks = pd.read_csv(a.main_marks)
    tables = {
        "marginal_coverage": method_table(marks, "coverage", False),
        "interval_length": method_table(marks, "width", True),
        "interval_score": method_table(marks, "interval_score", True),
        "ilr": ilr_table(marks),
    }
    mk = pd.read_csv(a.matched_marks)
    h = pd.read_csv(os.path.join(ROOT, "P9", "head_to_head_matched.csv"))
    tables["matched_counts"] = matched_counts_table(h, mk)
    tables["matched_q4_coverage"] = matched_table(mk, "q4_coverage_iforest", False)
    tables["matched_q4_mis"] = matched_table(mk, "interval_score_q4_iforest", True)
    mt = pd.read_csv(os.path.join(ROOT, "P11", "marks_paired_tuned.csv"))
    sel = pd.read_csv(os.path.join(ROOT, "P11", "selection.csv"))
    tables["tuned"] = tuned_table(mt, sel) if a.tuned_paired is None else \
        tuned_paired_table(pd.read_csv(a.tuned_paired), sel)
    tables["coverage_by_quarter"] = quarter_table(
        pd.read_csv(os.path.join(ROOT, "P14", "coverage_by_quarter_iforest.csv")))
    tables["b_sensitivity"] = b_table(pd.read_csv(os.path.join(ROOT, "P12", "b_sensitivity.csv")))
    tpath = os.path.join(ROOT, "P12", "timing_clean.csv")
    if os.path.exists(tpath):
        tables["timing"] = timing_table(pd.read_csv(tpath), pd.read_csv(os.path.join(ROOT, "P12", "time_vs_B.csv")))
    for name, tex in tables.items():
        with open(os.path.join(a.out, f"{name}.tex"), "w") as f:
            f.write(f"% generated by CREDO/comparisons/tmlr_review/make_tex_tables.py -- do not edit\n{tex}")
    print("written:", ", ".join(tables))

#!/usr/bin/env python3
"""
make_tables.py - clean result tables for the x -> c -> y job.

Reads results/label_prediction/*.csv and prints, for each dataset (PH2, Derm7pt,
HAM10000), with rows = refiner + classifier (Rule+MMed, Rule+Mistral, Rule+Qwen,
MMed+MMed, ... Mistral+Qwen):

  TABLE 1  zero-shot: BAcc / Sens / Spec / difference vs the paper
  TABLE 2  zero + few-shot: BAcc for 0,1,2,4,8 shots side by side
  TABLE 3  detailed view: BAcc / Sens / Spec / difference vs paper for every shot

PH2 is the mean of its 5 splits. Saves results/tables/{tables.txt, all_results.csv,
table_bacc.csv}.

  python make_tables.py                         # inside the job output folder
  python make_tables.py --results /path/to/outputs_3x3/<jobid>/results
  python make_tables.py --quiet                 # save files only
"""
import argparse
import glob
import os
import re
import sys

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

PAPER_BACC = {"PH2": 78.07, "Derm7pt": 78.56, "HAM10000": 76.00}   # paper 0-shot
DATASETS = ["PH2", "Derm7pt", "HAM10000"]
REFINERS = ["rule", "mmed", "mistral"]
CLASSIFIERS = ["MMed", "Mistral", "Qwen"]
REF_LABEL = {"rule": "Rule", "mmed": "MMed", "mistral": "Mistral"}
SHOTS = [0, 1, 2, 4, 8]
W = 78

NAME = re.compile(
    r"(?P<ds>PH2|Derm7pt|HAM10000)(?:_split_(?P<split>\d+))?_(?P<clf>MMed|Mistral|Qwen|MedGemma)"
    r"_diagnostic_report_validation_.*_n_demos_(?P<shots>\d+)_refiner_(?P<ref>rule|mmed|mistral|none)"
    r"_retrieval_(?P<ret>rices|random)(?P<nh>_nohint)?\.csv$"
)


def load(results_dir, nohint=False):
    rows = []
    for path in glob.glob(os.path.join(results_dir, "label_prediction", "*.csv")):
        m = NAME.match(os.path.basename(path))
        if not m or m["ret"] != "rices" or bool(m["nh"]) != nohint:
            continue
        d = pd.read_csv(path)
        y = d.gt_response.str.lower().str.strip()
        p = d.llm_response.str.lower().str.strip()
        rows.append(dict(
            dataset=m["ds"], refiner=m["ref"], classifier=m["clf"], shots=int(m["shots"]),
            N=len(d),
            BAcc=100 * balanced_accuracy_score(y, p),
            Sens=100 * recall_score(y, p, pos_label="melanoma", zero_division=0),
            Spec=100 * recall_score(y, p, pos_label="nevus", zero_division=0),
        ))
    if not rows:
        sys.exit(f"No prediction files found in {results_dir}/label_prediction")
    keys = ["dataset", "refiner", "classifier", "shots"]
    return (pd.DataFrame(rows).groupby(keys, as_index=False)
            .agg(N=("N", "sum"), BAcc=("BAcc", "mean"), Sens=("Sens", "mean"), Spec=("Spec", "mean")))


def label(ref, clf):
    return f"{REF_LABEL[ref]}+{clf}"


def configs(df, ds):
    """Rows in the order: Rule+MMed, Rule+Mistral, Rule+Qwen, MMed+MMed, ..."""
    have = set(zip(df[df.dataset == ds].refiner, df[df.dataset == ds].classifier))
    return [(r, c) for r in REFINERS for c in CLASSIFIERS if (r, c) in have]


def get(df, ds, r, c, n, col):
    s = df[(df.dataset == ds) & (df.refiner == r) & (df.classifier == c) & (df.shots == n)]
    return None if s.empty else float(s[col].iloc[0])


def delta(v, ds):
    return "-" if v is None else f"{v - PAPER_BACC[ds]:+.2f}%"


def shots_of(df, ds):
    return [n for n in SHOTS if n in set(df[df.dataset == ds].shots)]


def head(ds, df, title):
    sub = df[df.dataset == ds]
    n_img = int(sub.groupby(["refiner", "classifier", "shots"]).N.first().max())
    extra = ", mean of 5 splits" if ds == "PH2" else ""
    return ["", "=" * W, f"  {title}", f"  DATASET: {ds}   (N = {n_img} test images{extra};"
            f" paper 0-shot BAcc = {PAPER_BACC[ds]:.2f}%)", "=" * W]


def table_zero(df):
    out = ["", "#" * W, "  TABLE 1: ZERO-SHOT COMPARISON", "#" * W]
    for ds in DATASETS:
        if df[df.dataset == ds].empty:
            continue
        out += head(ds, df, "ZERO-SHOT")
        out.append(f"  {'Config':<22}{'BAcc':>9}{'Sens':>9}{'Spec':>9}{'vs Paper':>12}")
        out.append("  " + "-" * 60)
        prev = None
        for r, c in configs(df, ds):
            if prev and r != prev:
                out.append("")
            prev = r
            b, se, sp = (get(df, ds, r, c, 0, k) for k in ("BAcc", "Sens", "Spec"))
            if b is None:
                continue
            out.append(f"  {label(r, c):<22}{b:>8.2f}%{se:>8.2f}%{sp:>8.2f}%{delta(b, ds):>12}")
        out.append("=" * W)
    return out


def table_fewshot(df):
    out = ["", "", "#" * W, "  TABLE 2: ZERO + FEW-SHOT COMPARISON  (balanced accuracy %)", "#" * W]
    for ds in DATASETS:
        if df[df.dataset == ds].empty:
            continue
        shots = shots_of(df, ds)
        out += head(ds, df, "FEW-SHOT COMPARISON")
        out.append(f"  {'Config':<22}" + "".join(f"{str(n) + '-shot':>10}" for n in shots) + "   best vs paper")
        out.append("  " + "-" * (22 + 10 * len(shots) + 16))
        best_col = {n: max((get(df, ds, r, c, n, "BAcc") or -1) for r, c in configs(df, ds)) for n in shots}
        prev = None
        for r, c in configs(df, ds):
            if prev and r != prev:
                out.append("")
            prev = r
            vals = [get(df, ds, r, c, n, "BAcc") for n in shots]
            line = f"  {label(r, c):<22}"
            for n, v in zip(shots, vals):
                line += f"{'-':>10}" if v is None else f"{v:>9.2f}{'*' if abs(v - best_col[n]) < 1e-9 else ' '}"
            ok = [v for v in vals if v is not None]
            out.append(line + f"   {delta(max(ok), ds) if ok else '-':>8}")
        out.append("  " + "-" * (22 + 10 * len(shots) + 16))
        out.append(f"  {'Paper baseline':<22}" + f"{PAPER_BACC[ds]:>10.2f}" * len(shots))
        out.append("  (* = best in that column)")
        out.append("=" * W)
    return out


def table_detail(df):
    out = ["", "", "#" * W, "  TABLE 3: DETAILED VIEW  (BAcc / Sens / Spec per shot)", "#" * W]
    for ds in DATASETS:
        if df[df.dataset == ds].empty:
            continue
        out += head(ds, df, "DETAILED VIEW")
        out.append(f"  {'Config':<22}{'shots':>6}{'BAcc':>9}{'Sens':>9}{'Spec':>9}{'vs Paper':>12}")
        out.append("  " + "-" * 66)
        for r, c in configs(df, ds):
            first = True
            for n in shots_of(df, ds):
                b, se, sp = (get(df, ds, r, c, n, k) for k in ("BAcc", "Sens", "Spec"))
                if b is None:
                    continue
                out.append(f"  {label(r, c) if first else '':<22}{n:>6}{b:>9.2f}{se:>9.2f}{sp:>9.2f}"
                           f"{delta(b, ds):>12}")
                first = False
            out.append("")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--nohint", action="store_true",
                    help="read the *_nohint.csv files (0-shot prompt without the decision-criteria hint)")
    a = ap.parse_args()

    df = load(a.results, a.nohint)
    tdir = os.path.join(a.results, "tables")
    os.makedirs(tdir, exist_ok=True)
    df.round(2).to_csv(os.path.join(tdir, "all_results.csv"), index=False)
    wide = (df.assign(config=[label(r, c) for r, c in zip(df.refiner, df.classifier)])
              .pivot_table(index=["dataset", "config"], columns="shots", values="BAcc").round(2))
    wide.columns = [f"{n}-shot" for n in wide.columns]
    wide.to_csv(os.path.join(tdir, "table_bacc.csv"))

    text = "\n".join(table_zero(df) + table_fewshot(df) + table_detail(df)) + "\n"
    with open(os.path.join(tdir, "tables.txt"), "w") as f:
        f.write(text)
    if not a.quiet:
        print(text)
        print(f"Saved: {tdir}/tables.txt, table_bacc.csv, all_results.csv")


if __name__ == "__main__":
    main()

"""Table E3 (three-arm comparison by walk-forward window) from results/walk_forward_q8.json.

    python -m scripts.walk_forward_table_e3            # writes results/walk_forward_table_e3.json and .csv

The window value is the MEAN skill over the window's seeds, the same estimand as Table 45 (the cluster bootstrap in
scripts/walk_forward_bootstrap.py). The seed median that src/evaluation/walk_forward.py stores as skill_median is
written beside it, so the two can be compared. Skill = 1 - MSE / MSE(persistence) on the same rows; above 0 beats
persistence. Values are reported x 1e5 in the csv, as in the manuscript.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = (("linear", "inputs only"), ("classical_rf", "classical random features"), ("quantum", "quantum feature map"))


def build(src: str) -> dict:
    d = json.load(open(src, encoding="utf8"))
    runs = d["per_run"]
    windows = sorted({r["window"] for r in runs})
    meta = {w["window"]: w for w in d.get("summary", {}).get("windows", [])}
    rows = []
    for w in windows:
        row = {"window": w, "test_start": meta.get(w, {}).get("test_start"), "test_end": meta.get(w, {}).get("test_end")}
        by_seed = {}
        for arm, _ in ARMS:
            v = [r["skill"] for r in runs if r["window"] == w and r["arm"] == arm]
            row[f"{arm}_mean"] = st.mean(v) if v else None
            row[f"{arm}_median"] = st.median(v) if v else None
            row[f"{arm}_n"] = len(v)
            by_seed[arm] = {r["seed"]: r["skill"] for r in runs if r["window"] == w and r["arm"] == arm}
        # "beats" = the repository's definition (src/evaluation/walk_forward.py summarise): paired Diebold-Mariano test,
        # one-sided, statistic > 0 and p < .05, counted over seeds. A raw comparison of skills would count differences
        # of 1e-12 as wins.
        qb = meta.get(w, {}).get("quantum_beats", {})
        row["seeds_quantum_beats_inputs"] = qb.get("linear")
        row["seeds_quantum_beats_classical"] = qb.get("classical_rf")
        row["n_seeds"] = meta.get(w, {}).get("n_seeds") or len(by_seed["quantum"])
        rows.append(row)
    summary = {f"{arm}_mean_of_window_means": st.mean(r[f"{arm}_mean"] for r in rows) for arm, _ in ARMS}
    summary.update({f"{arm}_mean_of_window_medians": st.mean(r[f"{arm}_median"] for r in rows) for arm, _ in ARMS})
    return {"source": src, "estimand": "mean skill over seeds per window (as Table 45)", "windows": rows, "summary": summary}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=os.path.join("results", "walk_forward_q8.json"))
    ap.add_argument("--out", default=os.path.join("results", "walk_forward_table_e3"))
    a = ap.parse_args(argv)
    os.chdir(ROOT)
    if not os.path.exists(a.src):
        print(f"[e3] {a.src} not found, not run (python -m scripts.run_walk_forward first)", flush=True)
        return 2
    t = build(a.src)
    json.dump(t, open(a.out + ".json", "w", encoding="utf8"), indent=1)
    with open(a.out + ".csv", "w", newline="", encoding="utf8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["Window", "Test rows"] + [f"Skill x 1e-5, {lab} (mean)" for _, lab in ARMS]
                    + [f"Skill x 1e-5, {lab} (median)" for _, lab in ARMS]
                    + ["Seeds quantum beats inputs only (DM p < .05)", "Seeds quantum beats classical (DM p < .05)"])
        for r in t["windows"]:
            wr.writerow([r["window"], f"{r['test_start']} to {r['test_end']}"]
                        + [f"{r[f'{a_}_mean'] * 1e5:+.2f}" for a_, _ in ARMS]
                        + [f"{r[f'{a_}_median'] * 1e5:+.2f}" for a_, _ in ARMS]
                        + [f"{r['seeds_quantum_beats_inputs']} of {r['n_seeds']}", f"{r['seeds_quantum_beats_classical']} of {r['n_seeds']}"])
    for r in t["windows"]:
        print(f"  window {r['window']}:  " + "   ".join(f"{lab.split()[0]} {r[f'{a_}_mean'] * 1e5:+.2f}" for a_, lab in ARMS)
              + f"   quantum significantly better: {r['seeds_quantum_beats_inputs']} (vs inputs), {r['seeds_quantum_beats_classical']} (vs classical) of {r['n_seeds']} seeds",
              flush=True)
    s = t["summary"]
    print(f"[e3] quantum: mean of window means {s['quantum_mean_of_window_means'] * 1e5:.2f} x 1e-5 (Table 45 estimand); "
          f"mean of window medians {s['quantum_mean_of_window_medians'] * 1e5:.2f} x 1e-5", flush=True)
    print(f"[e3] wrote {a.out}.json and {a.out}.csv", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

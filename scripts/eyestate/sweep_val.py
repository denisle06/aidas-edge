"""Sweep the closed-probability threshold on the VALIDATION split only.

Usage: python -I scripts/eyestate/sweep_val.py <out_dir> <old_effnet.onnx> <yunet.onnx>
Writes <out_dir>/threshold_sweep_val.json and .md. Does not touch the test split.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as ev  # noqa: E402  (loads the ONNX sessions; uses argv[1..3])

OUT = Path(sys.argv[1]).resolve()


def main():
    df = pd.read_csv(OUT / "splits.csv", low_memory=False)
    val = df[df.split == "val"].reset_index(drop=True)
    val["p"] = ev.p_closed(val.path.tolist())
    faces = pd.read_csv(OUT / "cew_faces.csv")
    fv = faces[faces.split == "val"].copy()
    pmap = dict(zip(val.path, val.p))
    fv["p"] = [(pmap[r] + pmap[l]) / 2 for r, l in zip(fv.right, fv.left)]
    sets = {d: (val[val.dataset == d].state.values, val[val.dataset == d].p.values) for d in ("mrl", "rtbene")}
    sets["cew"] = (fv.state.values, fv.p.values)
    curve = []
    for t in np.round(np.arange(0.50, 0.951, 0.01), 2):
        row = {"threshold": float(t)}
        for d, (st, p) in sets.items():
            pr = p >= t
            row[d] = dict(closed_recall=float(pr[st == 1].mean()), false_closed=float(pr[st == 0].mean()))
        row["worst_closed_recall"] = min(row[d]["closed_recall"] for d in sets)
        row["worst_false_closed"] = max(row[d]["false_closed"] for d in sets)
        curve.append(row)
    ok = [r for r in curve if r["worst_false_closed"] <= 0.05]
    if ok:
        chosen, rule = ok[0], "lowest threshold with every dataset's val false-closed <= 5%"
    else:
        cand = [r for r in curve if r["worst_closed_recall"] >= 0.85] or curve
        chosen = min(cand, key=lambda r: (r["worst_false_closed"], r["threshold"]))
        rule = "no threshold reaches <= 5% on all datasets; minimised worst val false-closed with worst closed recall >= 85%"
    out = dict(chosen_threshold=chosen["threshold"], rule=rule, chosen=chosen, curve=curve)
    (OUT / "threshold_sweep_val.json").write_text(json.dumps(out, indent=1))
    L = [f"# Validation threshold sweep\n\nChosen threshold **{chosen['threshold']:.2f}** ({rule}).\n",
         "| t | MRL rec | MRL FC | RT-BENE rec | RT-BENE FC | CEW rec | CEW FC |", "|---|---|---|---|---|---|---|"]
    for r in curve:
        if round(r["threshold"] * 100) % 5 == 0 or r is chosen:
            L.append(f"| {r['threshold']:.2f} | " + " | ".join(
                f"{100 * r[d]['closed_recall']:.1f}% | {100 * r[d]['false_closed']:.1f}%" for d in ("mrl", "rtbene", "cew")) + " |")
    (OUT / "threshold_sweep_val.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

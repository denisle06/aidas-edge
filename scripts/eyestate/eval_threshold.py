"""Score the TEST split once with a fixed eye-closed threshold (chosen on validation).

Usage: python -I scripts/eyestate/eval_threshold.py <out_dir> <old.onnx> <yunet.onnx> <threshold>
Writes <out_dir>/results_threshold.json and .md. Old-model rows and the occlusion share do not depend
on the threshold, so they are copied from results.json rather than recomputed.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import evaluate as ev  # noqa: E402

OUT = Path(sys.argv[1]).resolve()
T = float(sys.argv[4])


def main():
    df = pd.read_csv(OUT / "splits.csv", low_memory=False)
    test = df[df.split == "test"].reset_index(drop=True)
    test["p"] = ev.p_closed(test.path.tolist())
    res = {"threshold": T, "new": {}}
    for d in ("mrl", "rtbene"):
        g = test[test.dataset == d]
        res["new"][d] = ev.metrics(g.state, g.p >= T)
    faces = pd.read_csv(OUT / "cew_faces.csv")
    ft = faces[faces.split == "test"].copy()
    pmap = dict(zip(test.path, test.p))
    ft["p"] = [(pmap[r] + pmap[l]) / 2 for r, l in zip(ft.right, ft.left)]
    ft["pred"] = ft.p >= T
    res["new"]["cew"] = ev.metrics(ft.state, ft.pred)
    res["new"]["cew"]["by_pitch"] = {b: ev.metrics(ft[ft.pitch_bin == b].state, ft[ft.pitch_bin == b].pred) for b in ev.BINS}
    base = json.loads((OUT / "results.json").read_text())
    res["old"] = base["old"]
    res["occlusion"] = base["occlusion"]
    nw = res["new"]
    worst = min(v["closed_recall"] for v in nw.values())
    bins = nw["cew"]["by_pitch"]
    worst_bin = min(v["closed_recall"] for v in bins.values())
    gap = (bins["level"]["closed_recall"] - bins["down"]["closed_recall"]) * 100
    fc = max(v["false_closed"] for v in nw.values())
    share = res["occlusion"]["central_share"]
    res["acceptance"] = {
        "worst_dataset_closed_recall>=85%": dict(value=worst, pass_=worst >= 0.85),
        "cew_worst_pitch_bin_closed_recall>=85%": dict(value=worst_bin, pass_=worst_bin >= 0.85),
        "down_vs_level_gap<=10pts": dict(value=gap, pass_=abs(gap) <= 10),
        "false_closed<=5% (worst dataset)": dict(value=fc, pass_=fc <= 0.05),
        "occlusion_share>=60%": dict(value=share, pass_=share >= 0.60),
    }
    (OUT / "results_threshold.json").write_text(json.dumps(res, indent=1))
    md = ev.to_md(res).replace("# Eye-state classifier: test results",
                               f"# Eye-state classifier: test results at threshold {T:.2f}\n\n"
                               "Threshold chosen on validation only; test scored once at this threshold. "
                               "Old-model rows and occlusion are threshold-independent (copied from results.json).")
    md = md.replace("mean p(closed) of both eyes >= 0.5", f"mean p(closed) of both eyes >= {T:.2f}")
    (OUT / "results_threshold.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

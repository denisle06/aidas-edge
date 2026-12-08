"""Evaluate the new eye-state ONNX and the old AiDAS-Edge EfficientNet on the test splits.

Usage: python -I scripts/eyestate/evaluate.py <out_dir> <old_effnet.onnx> <yunet.onnx>
Writes <out_dir>/results.json and <out_dir>/results.md
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eyegeom import to_input  # noqa: E402

OUT = Path(sys.argv[1]).resolve()
OLD = sys.argv[2]
YUNET = sys.argv[3]
PROV = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
new = ort.InferenceSession(str(OUT / "eye_state_mobilenetv3s.onnx"), providers=PROV)
old = ort.InferenceSession(OLD, providers=PROV)
MARGIN = (0.001, 0.008, 0.027, 0.006)
BINS = ["up", "level", "down"]


def p_closed(paths, bs=512):
    out = []
    for i in range(0, len(paths), bs):
        crops = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths[i:i + bs]]
        lg = new.run(["logits"], {"input": to_input(crops)})[0]
        e = np.exp(lg - lg.max(1, keepdims=True))
        out.append(e[:, 1] / e.sum(1))
    return np.concatenate(out)


def metrics(state, pred):
    state, pred = np.asarray(state), np.asarray(pred, bool)
    nc, no = int((state == 1).sum()), int((state == 0).sum())
    return dict(closed_recall=float(pred[state == 1].mean()) if nc else None, n_closed=nc,
                false_closed=float(pred[state == 0].mean()) if no else None, n_open=no)


def old_preprocess(frame, row):
    """Exactly AiDAS-Edge face_crop_bounds + preprocess_drowsiness_face."""
    h, w = frame.shape[:2]
    x, y, bw, bh = (float(v) for v in row[:4])
    x1, y1, x2, y2 = x, y, x + bw, y + bh
    l, t, r, b = MARGIN
    cx1, cy1 = max(0, round(x1 - bw * l)), max(0, round(y1 - bh * t))
    cx2, cy2 = min(w, round(x2 + bw * r)), min(h, round(y2 + bh * b))
    crop = frame[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    s = 256 / max(ch, cw)
    rw, rh = max(1, round(cw * s)), max(1, round(ch * s))
    rs = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((256, 256, 3), np.uint8)
    oy, ox = (256 - rh) // 2, (256 - rw) // 2
    canvas[oy:oy + rh, ox:ox + rw] = rs
    rgb = cv2.cvtColor(canvas[16:240, 16:240], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def old_detect_row(img):
    """YuNet as AiDAS-Edge runs it: default params, threshold 0.6, largest face."""
    h, w = img.shape[:2]
    det = cv2.FaceDetectorYN.create(YUNET, "", (w, h), 0.6)
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None
    return max(faces, key=lambda r: float(r[2]) * float(r[3]))


def occlusion_share(paths):
    crops = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths]
    base = p_closed(paths)
    heat = np.zeros((64, 64))
    for k, c in enumerate(crops):
        variants, pos = [], []
        for y in range(0, 57, 4):
            for x in range(0, 57, 4):
                v = c.copy()
                v[y:y + 8, x:x + 8] = 128
                variants.append(v)
                pos.append((y, x))
        lg = new.run(["logits"], {"input": to_input(variants)})[0]
        e = np.exp(lg - lg.max(1, keepdims=True))
        p = e[:, 1] / e.sum(1)
        for (y, x), d in zip(pos, np.abs(p - base[k])):
            heat[y:y + 8, x:x + 8] += d
    return float(heat[16:48, 16:48].sum() / heat.sum()), heat


def main():
    df = pd.read_csv(OUT / "splits.csv")
    test = df[df.split == "test"].reset_index(drop=True)
    test["p"] = p_closed(test.path.tolist())
    res = {"new": {}, "old": {}}
    # eye-only datasets: per eye
    for d in ("mrl", "rtbene"):
        g = test[test.dataset == d]
        if len(g):
            res["new"][d] = metrics(g.state, g.p >= 0.5)
    # CEW: per face, mean of both eyes
    faces = pd.read_csv(OUT / "cew_faces.csv")
    ft = faces[faces.split == "test"].copy()
    pmap = dict(zip(test.path, test.p))
    ft["p"] = [(pmap[r] + pmap[l]) / 2 for r, l in zip(ft.right, ft.left)]
    ft["pred"] = ft.p >= 0.5
    res["new"]["cew"] = metrics(ft.state, ft.pred)
    res["new"]["cew"]["by_pitch"] = {b: metrics(ft[ft.pitch_bin == b].state, ft[ft.pitch_bin == b].pred) for b in BINS}
    # old model on the same CEW test faces
    old_pred, old_face = [], []
    for img_path in ft.image:
        img = cv2.imread(img_path)
        row = old_detect_row(img)
        if row is None:
            old_face.append(False)
            old_pred.append(False)
            continue
        old_face.append(True)
        lg = old.run(None, {old.get_inputs()[0].name: old_preprocess(img, row)})[0][0]
        old_pred.append(int(np.argmax(lg)) == 1)
    ft["old_pred"] = old_pred
    res["old"]["cew"] = metrics(ft.state, ft.old_pred)
    res["old"]["cew"]["faces_detected"] = int(np.sum(old_face))
    res["old"]["cew"]["by_pitch"] = {b: metrics(ft[ft.pitch_bin == b].state, ft[ft.pitch_bin == b].old_pred) for b in BINS}
    # occlusion
    closed = test[test.state == 1].sample(200, random_state=0)
    share, heat = occlusion_share(closed.path.tolist())
    np.save(OUT / "occlusion_heat.npy", heat)
    hm = cv2.applyColorMap(cv2.resize((heat / heat.max() * 255).astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_JET)
    cv2.rectangle(hm, (64, 64), (192, 192), (255, 255, 255), 1)
    cv2.imwrite(str(OUT / "occlusion_heat.png"), hm)
    res["occlusion"] = dict(central_share=share, n=200, by_dataset=closed.dataset.value_counts().to_dict())
    # acceptance
    nw = res["new"]
    worst = min(v["closed_recall"] for v in nw.values())
    bins = nw["cew"]["by_pitch"]
    worst_bin = min(v["closed_recall"] for v in bins.values() if v["closed_recall"] is not None)
    gap = (bins["level"]["closed_recall"] - bins["down"]["closed_recall"]) * 100
    fc = max(v["false_closed"] for v in nw.values())
    res["acceptance"] = {
        "worst_dataset_closed_recall>=85%": dict(value=worst, pass_=worst >= 0.85),
        "cew_worst_pitch_bin_closed_recall>=85%": dict(value=worst_bin, pass_=worst_bin >= 0.85),
        "down_vs_level_gap<=10pts": dict(value=gap, pass_=abs(gap) <= 10),
        "false_closed<=5% (worst dataset)": dict(value=fc, pass_=fc <= 0.05),
        "occlusion_share>=60%": dict(value=share, pass_=share >= 0.60),
    }
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    (OUT / "results.md").write_text(to_md(res))
    print(to_md(res))


def pct(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


def to_md(res):
    L = ["# Eye-state classifier: test results", "",
         "Decision: CEW = mean p(closed) of both eyes >= 0.5 per face; MRL / RT-BENE per eye. Old model = AiDAS-Edge EfficientNet-B0 face classifier, eyes_closed if argmax == 1.", "",
         "| Model | Dataset | Slice | Closed recall | n closed | False-closed | n open |", "|---|---|---|---|---|---|---|"]
    for mname in ("new", "old"):
        for d, m in res[mname].items():
            L.append(f"| {mname} | {d} | all | {pct(m['closed_recall'])} | {m['n_closed']} | {pct(m['false_closed'])} | {m['n_open']} |")
            for b, bm in m.get("by_pitch", {}).items():
                L.append(f"| {mname} | {d} | pitch {b} | {pct(bm['closed_recall'])} | {bm['n_closed']} | {pct(bm['false_closed'])} | {bm['n_open']} |")
    o = res["occlusion"]
    L += ["", f"Occlusion share in central 32x32 (new model, {o['n']} closed test crops): **{pct(o['central_share'])}** (uniform would be 25%)", "",
          "## Acceptance", "", "| Check | Value | Pass |", "|---|---|---|"]
    for k, v in res["acceptance"].items():
        val = f"{v['value']:.1f} pts" if "gap" in k else pct(v["value"])
        L.append(f"| {k} | {val} | {'PASS' if v['pass_'] else 'FAIL'} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()

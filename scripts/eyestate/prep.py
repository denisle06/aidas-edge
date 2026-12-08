"""Build 64x64 grayscale eye crops + one split CSV from MRL, RT-BENE and CEW.

Usage: python -I scripts/eyestate/prep.py <data_dir> <out_dir> <yunet.onnx>
Writes <data_dir>/crops/..., <out_dir>/splits.csv, <out_dir>/cew_faces.csv, <out_dir>/prep_log.json
"""
import glob
import json
import os
import re
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eyegeom import eye_crops, face_ok, largest_face, pitch_ratio, square_resize  # noqa: E402

DATA = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2]).resolve()
YUNET = sys.argv[3]
CROPS = DATA / "crops"
SEED = 0
OUT.mkdir(parents=True, exist_ok=True)
LOG = {}
rows = []


def imread_gray(p):
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return im


def eye_only(src, dst, mirror=False):
    """Returns drop reason or None."""
    g = imread_gray(src)
    if g is None:
        return "unreadable"
    if min(g.shape[:2]) < 24:
        return "small"
    if float(g.std()) < 5:
        return "flat"
    c = square_resize(g)
    if mirror:
        c = cv2.flip(c, 1)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), c)
    return None


# ---------------- MRL ----------------
def do_mrl():
    files = sorted(glob.glob(str(DATA / "ex/mrl/mrlEyes_2018_01/s*/*.png")))
    drops = {}
    kept = 0
    for f in files:
        name = Path(f).stem
        parts = name.split("_")
        subj, state = parts[0], int(parts[4])
        dst = CROPS / "mrl" / subj / (name + ".png")
        reason = None if dst.exists() else eye_only(f, dst)
        if reason:
            drops[reason] = drops.get(reason, 0) + 1
            continue
        kept += 1
        rows.append(dict(path=str(dst), dataset="mrl", person=subj, state=1 - state, pitch_bin="", split="",
                         glasses=int(parts[3]), side=""))
    LOG["mrl"] = dict(found=len(files), kept=kept, dropped=drops)


# ---------------- RT-BENE ----------------
def do_rtbene():
    rt = DATA / "rtbene"
    ex = DATA / "ex/rtbene"
    drops = {"uncertain_0.5": 0}
    kept = 0
    found = 0
    for tar in sorted(rt.glob("s*_noglasses_eyes.tar")):
        subj = tar.name[:4]
        tdir = ex / subj
        if not (tdir / ".done").exists():
            tdir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar) as t:
                t.extractall(tdir, filter="data")
            (tdir / ".done").write_text("ok")
        index = {q.name: q for q in tdir.glob("*/natural/*/*.png")}
        lab = pd.read_csv(rt / f"{subj}_blink_labels.csv", header=None, names=["img", "label"])
        for img, label in zip(lab.img, lab.label):
            idx = img.replace("left_", "").replace("_rgb.png", "")
            for side in ("left", "right"):
                found += 1
                if label == 0.5:
                    drops["uncertain_0.5"] += 1
                    continue
                src = index.get(f"{side}_{idx}_rgb.png")
                if src is None:
                    drops["missing"] = drops.get("missing", 0) + 1
                    continue
                dst = CROPS / "rtbene" / subj / f"{side}_{idx}.png"
                reason = None if dst.exists() else eye_only(src, dst, mirror=(side == "left"))
                if reason:
                    drops[reason] = drops.get(reason, 0) + 1
                    continue
                kept += 1
                rows.append(dict(path=str(dst), dataset="rtbene", person=subj, state=int(label == 1.0),
                                 pitch_bin="", split="", glasses=0, side=side))
    LOG["rtbene"] = dict(found=found, kept=kept, dropped=drops)


# ---------------- CEW ----------------
def do_cew():
    base = DATA / "ex/cew_faces/dataset_B_FacialImages"
    faces = []
    drops = {}
    det = None
    for folder, state in (("ClosedFace", 1), ("OpenFace", 0)):
        for f in sorted(base.joinpath(folder).iterdir()):
            if f.suffix.lower() not in (".jpg", ".png"):
                continue
            im = cv2.imread(str(f))
            if im is None:
                drops["unreadable"] = drops.get("unreadable", 0) + 1
                continue
            h, w = im.shape[:2]
            if det is None:
                det = cv2.FaceDetectorYN.create(YUNET, "", (w, h), 0.6, 0.3, 5000)
            det.setInputSize((w, h))
            _, fa = det.detect(im)
            row = largest_face(fa)
            if row is None:
                drops["no_face"] = drops.get("no_face", 0) + 1
                continue
            if not face_ok(row):
                drops["low_score_or_eye_outside"] = drops.get("low_score_or_eye_outside", 0) + 1
                continue
            crops, boxes = eye_crops(im, row)
            stem = f.stem
            paths = []
            for side, c in zip(("right", "left"), crops):
                dst = CROPS / "cew" / folder / f"{stem}_{side}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(dst), c)
                paths.append(str(dst))
            faces.append(dict(face_id=stem, image=str(f), state=state, r=pitch_ratio(row),
                              yunet=json.dumps([float(v) for v in row]), right=paths[0], left=paths[1]))
    fdf = pd.DataFrame(faces)
    rng = np.random.default_rng(SEED)
    u = rng.random(len(fdf))
    fdf["split"] = np.where(u < 0.7, "train", np.where(u < 0.8, "val", "test"))
    t = fdf[fdf.split == "test"].r
    q1, q2 = np.nanquantile(t, [1 / 3, 2 / 3])
    fdf["pitch_bin"] = np.where(fdf.r < q1, "up", np.where(fdf.r < q2, "level", "down"))
    fdf.to_csv(OUT / "cew_faces.csv", index=False)
    for _, fr in fdf.iterrows():
        for side in ("right", "left"):
            rows.append(dict(path=fr[side], dataset="cew", person=fr.face_id, state=fr.state, pitch_bin=fr.pitch_bin,
                             split=fr.split, glasses=0, side=side))
    LOG["cew"] = dict(faces_kept=len(fdf), eye_crops=2 * len(fdf), dropped=drops, pitch_terciles=[float(q1), float(q2)],
                      faces_by_split=fdf.split.value_counts().to_dict())


def split_people(people, n_val, n_test, rng):
    p = sorted(people)
    rng.shuffle(p)
    return set(p[:n_test]), set(p[n_test:n_test + n_val])


def assign_splits(df):
    rng = np.random.default_rng(SEED)
    # MRL: 26 / 6 / 5 subjects
    m = df.dataset == "mrl"
    subj = sorted(df[m].person.unique())
    test, val = split_people(subj, 6, 5, rng)
    df.loc[m, "split"] = df[m].person.map(lambda s: "test" if s in test else "val" if s in val else "train")
    LOG["mrl_split_subjects"] = dict(test=sorted(test), val=sorted(val), n_subjects=len(subj))
    # RT-BENE: folds from rt_bene_subjects.csv
    m = df.dataset == "rtbene"
    # rt_bene_subjects.csv has no header: id, labels csv, left dir, right dir, category, fold
    info = pd.read_csv(DATA / "rtbene/rt_bene_subjects.csv", header=None,
                       names=["id", "labels", "left", "right", "category", "fold"])
    info["subj"] = info.id.map(lambda v: f"s{int(v):03d}")
    discarded = set(info[info.category.str.strip() == "discarded"].subj)
    folds = sorted(f for f in info.fold.unique() if f >= 0)
    test_fold = int(max(folds))  # fold 3 = RT-BENE's own held-out ("validation") subjects
    test = set(info[info.fold == test_fold].subj)
    rest = sorted(set(info.subj) - test - discarded)
    rng.shuffle(rest)
    nval = max(1, round(0.2 * len(rest)))
    val = set(rest[:nval])
    df.loc[m, "split"] = df[m].person.map(
        lambda s: "discarded" if s in discarded else "test" if s in test else "val" if s in val else "train")
    LOG["rtbene_split"] = dict(test_fold=test_fold, test=sorted(test), val=sorted(val), discarded=sorted(discarded))
    return df[df.split != "discarded"]


if __name__ == "__main__":
    do_mrl()
    print("mrl", LOG["mrl"], flush=True)
    do_rtbene()
    print("rtbene", LOG["rtbene"], flush=True)
    do_cew()
    print("cew", LOG["cew"], flush=True)
    df = assign_splits(pd.DataFrame(rows))
    df[["path", "dataset", "person", "state", "pitch_bin", "split", "glasses", "side"]].to_csv(OUT / "splits.csv", index=False)
    LOG["counts"] = {f"{d}/{s}": {"open": int(((g.state == 0)).sum()), "closed": int((g.state == 1).sum())}
                     for (d, s), g in df.groupby(["dataset", "split"])}
    (OUT / "prep_log.json").write_text(json.dumps(LOG, indent=1))
    print(json.dumps(LOG["counts"], indent=1))

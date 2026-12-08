"""Train MobileNetV3-Small eye-state classifier (0=open, 1=closed) on 64x64 gray crops.

Usage: python -I scripts/eyestate/train.py <out_dir> [epochs]
Reads <out_dir>/splits.csv, writes <out_dir>/eye_state_mobilenetv3s.pt and train_log.json
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

OUT = Path(sys.argv[1]).resolve()
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 25
BATCH = 128
SEED = 0
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model(pretrained=True):
    w = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    m = torchvision.models.mobilenet_v3_small(weights=w)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    return m


def load_images(paths):
    arr = np.zeros((len(paths), 64, 64), np.uint8)
    for i, p in enumerate(paths):
        arr[i] = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    return arr


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, imgs, labels, seed):
        self.imgs, self.labels = imgs, labels
        self.seed = seed

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        img = self.imgs[i]
        rng = np.random.default_rng()
        q = int(rng.integers(50, 91))
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
        return torch.from_numpy(img.copy()), int(self.labels[i])


def gpu_augment(x):
    """x: float [B,1,64,64] in 0..1 on device."""
    B = x.shape[0]
    dev = x.device
    # brightness / contrast +-30%
    b = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 0.6 - 0.3)
    c = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 0.6 - 0.3)
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = ((x - mean) * c + mean) * b
    x = x.clamp(0, 1)
    # gamma 0.7 - 1.5
    g = 0.7 + torch.rand(B, 1, 1, 1, device=dev) * 0.8
    x = x.clamp_min(1e-6) ** g
    # slight Gaussian blur on half the batch (sigma 0.1-1.0)
    sig = 0.1 + torch.rand(B, device=dev) * 0.9
    k = torch.arange(-2, 3, device=dev, dtype=x.dtype)
    ker = torch.exp(-(k[None] ** 2) / (2 * sig[:, None] ** 2))
    ker = ker / ker.sum(1, keepdim=True)
    apply = (torch.rand(B, device=dev) < 0.5)
    if apply.any():
        xb = x[apply]
        kb = ker[apply]
        n = xb.shape[0]
        xp = F.pad(xb.view(1, n, 64, 64), (2, 2, 0, 0), mode="replicate")
        xb2 = F.conv2d(xp, kb.view(n, 1, 1, 5), groups=n)
        xp = F.pad(xb2, (0, 0, 2, 2), mode="replicate")
        xb2 = F.conv2d(xp, kb.view(n, 1, 5, 1), groups=n)
        x = x.clone()
        x[apply] = xb2.view(n, 1, 64, 64)
    # rotation +-10 deg, shift up to 10%, scale up to 10%
    ang = (torch.rand(B, device=dev) * 20 - 10) * np.pi / 180
    sc = 1 + (torch.rand(B, device=dev) * 0.2 - 0.1)
    tx = torch.rand(B, device=dev) * 0.2 - 0.1
    ty = torch.rand(B, device=dev) * 0.2 - 0.1
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx * 2], 1), torch.stack([sin, cos, ty * 2], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return x.clamp(0, 1)


def normalise(x):
    x = x.repeat(1, 3, 1, 1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def predict(model, imgs, dev, bs=1024):
    model.eval()
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(imgs[i:i + bs]).to(dev).float().div(255).unsqueeze(1)
        out.append(torch.softmax(model(normalise(x)), 1)[:, 1].float().cpu())
    return torch.cat(out).numpy()


def val_metrics(df, p):
    res = {}
    for d, g in df.groupby("dataset"):
        pr = p[g.index.values] >= 0.5
        st = g.state.values
        res[d] = dict(closed_recall=float(pr[st == 1].mean()) if (st == 1).any() else float("nan"),
                      false_closed=float(pr[st == 0].mean()) if (st == 0).any() else float("nan"))
    return res


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(OUT / "splits.csv")
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    t0 = time.time()
    tr_imgs = load_images(tr.path.tolist())
    va_imgs = load_images(va.path.tolist())
    print(f"loaded {len(tr)} train / {len(va)} val in {time.time() - t0:.0f}s", flush=True)
    key = tr.dataset + "_" + tr.state.astype(str)
    w = 1.0 / key.map(key.value_counts()).values
    n_per_epoch = min(len(tr), 150_000)
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double), n_per_epoch, replacement=True,
                                                     generator=torch.Generator().manual_seed(SEED))
    dl = torch.utils.data.DataLoader(TrainSet(tr_imgs, tr.state.values, SEED), batch_size=BATCH, sampler=sampler,
                                     num_workers=4, persistent_workers=True, drop_last=True)
    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = EPOCHS * len(dl)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    log = dict(device=str(dev), gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None, epochs=[],
               n_train=len(tr), n_val=len(va), samples_per_epoch=n_per_epoch)
    best = None
    for ep in range(EPOCHS):
        model.train()
        te = time.time()
        tot = 0.0
        for xb, yb in dl:
            x = xb.to(dev, non_blocking=True).float().div(255).unsqueeze(1)
            x = normalise(gpu_augment(x))
            loss = F.cross_entropy(model(x), yb.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        p = predict(model, va_imgs, dev)
        vm = val_metrics(va, p)
        worst_rec = min(v["closed_recall"] for v in vm.values())
        worst_fc = max(v["false_closed"] for v in vm.values())
        mean_bal = float(np.mean([(v["closed_recall"] + 1 - v["false_closed"]) / 2 for v in vm.values()]))
        # selection: best worst-dataset closed recall among epochs with worst false-closed <= 10%;
        # tie-break by mean balanced accuracy. (Guard against an all-closed model.)
        score = (worst_fc <= 0.10, round(worst_rec, 4), mean_bal)
        rec = dict(epoch=ep + 1, loss=tot / len(dl), val=vm, worst_closed_recall=worst_rec, worst_false_closed=worst_fc,
                   mean_balanced_acc=mean_bal, secs=time.time() - te)
        log["epochs"].append(rec)
        print(json.dumps(rec), flush=True)
        if best is None or score > best[0]:
            best = (score, ep + 1)
            torch.save(model.state_dict(), OUT / "eye_state_mobilenetv3s.pt")
    log["best_epoch"] = best[1]
    log["train_minutes"] = (time.time() - t0) / 60
    (OUT / "train_log.json").write_text(json.dumps(log, indent=1))
    print("best epoch", best, "minutes", log["train_minutes"], flush=True)


if __name__ == "__main__":
    main()

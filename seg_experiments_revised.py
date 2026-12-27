"""
Residual Attention U-Net: controlled experiments for the major revision.

What this adds compared with the original training script:
  * lesion-level split (no lesion in both train and test) using HAM10000_metadata.csv
  * k-fold cross-validation (StratifiedGroupKFold) and a validation split inside each fold
  * identical architecture/training for every input mode, so the six-channel input is isolated:
        raw3     : original image only            (3 channels)
        hf3      : hair-free image only           (3 channels)
        dual6    : original + hair-free           (6 channels, proposed)
        rawraw6  : original + original            (6 channels, control for extra capacity)
  * augmentation on/off (same spatial transform for image, hair-free image and mask)
  * per-image Dice / IoU / precision / recall / accuracy, mean and SD over folds
  * best-validation checkpoint, evaluated once on the held-out fold
  * parameter count, FLOPs and latency
  * fixed seeds

Usage (example, 5-fold, proposed model, with augmentation):
  python seg_experiments.py train --mode dual6 --aug 1 --seed 42 \
      --img_dirs  "D:/.../HAM10000_images_part_1" "D:/.../HAM10000_images_part_2" \
      --proc_dir  "D:/.../Processed_output_HAM10000" \
      --mask_dir  "D:/.../HAM10000_segmentations_lesion_tschandl" \
      --metadata  "D:/.../HAM10000_metadata.csv" --out results

  python seg_experiments.py summarize --out results
  python seg_experiments.py profile --mode dual6
"""
import argparse, glob, json, os, random, time
from pathlib import Path
import pandas as pd
import cv2
from make_folds import split_for_fold
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

IN_CH = {"raw3": 3, "hf3": 3, "dual6": 6, "rawraw6": 6}


# ----------------------------------------------------------------------------- model
class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, bn=True, res=True):
        super().__init__()
        self.res = res
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch) if bn else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch) if bn else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
        self.skip = (nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()) if res else None

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.skip(x)) if self.res else self.relu(out)


class AttentionGate(nn.Module):
    def __init__(self, g_ch, x_ch, inter_ch):
        super().__init__()
        self.Wg = nn.Conv2d(g_ch, inter_ch, 1)
        self.Wx = nn.Conv2d(x_ch, inter_ch, 1)
        self.psi = nn.Sequential(nn.Conv2d(inter_ch, 1, 1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        return x * self.psi(self.relu(self.Wg(g) + self.Wx(x)))


class ResidualAttentionUNet(nn.Module):
    def __init__(self, in_ch=6, bn=True, attention=True, res=True):
        super().__init__()
        RB = lambda a, b: ResidualBlock(a, b, bn, res)
        self.attention = attention
        self.e1, self.e2 = RB(in_ch, 64), RB(64, 128)
        self.e3, self.e4 = RB(128, 256), RB(256, 512)
        self.b = RB(512, 1024)
        self.pool = nn.MaxPool2d(2)
        self.att1, self.att2 = AttentionGate(512, 512, 256), AttentionGate(256, 256, 128)
        self.att3, self.att4 = AttentionGate(128, 128, 64), AttentionGate(64, 64, 32)
        if not attention:
            self.att1 = self.att2 = self.att3 = self.att4 = nn.Identity()
        self.u1, self.d1 = nn.ConvTranspose2d(1024, 512, 2, 2), RB(1024, 512)
        self.u2, self.d2 = nn.ConvTranspose2d(512, 256, 2, 2), RB(512, 256)
        self.u3, self.d3 = nn.ConvTranspose2d(256, 128, 2, 2), RB(256, 128)
        self.u4, self.d4 = nn.ConvTranspose2d(128, 64, 2, 2), RB(128, 64)
        self.out_seg = nn.Conv2d(64, 1, 1)

    def _gate(self, att, g, x):
        return att(g, x) if self.attention else x

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        e4 = self.e4(self.pool(e3))
        b = self.b(self.pool(e4))
        g1 = self.u1(b); d1 = self.d1(torch.cat([g1, self._gate(self.att1, g1, e4)], 1))
        g2 = self.u2(d1); d2 = self.d2(torch.cat([g2, self._gate(self.att2, g2, e3)], 1))
        g3 = self.u3(d2); d3 = self.d3(torch.cat([g3, self._gate(self.att3, g3, e2)], 1))
        g4 = self.u4(d3); d4 = self.d4(torch.cat([g4, self._gate(self.att4, g4, e1)], 1))
        return self.out_seg(d4)  # logits


# ----------------------------------------------------------------------------- losses
def dice_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits.float())
    inter = (p * target).sum()
    return 1 - (2 * inter + eps) / (p.sum() + target.sum() + eps)


def make_loss(kind):
    bce = nn.BCEWithLogitsLoss()
    if kind == "bce_dice":  # what the original script used
        return lambda lg, t: bce(lg, t) + dice_loss(lg, t)
    from pytorch_msssim import ssim  # paper: 0.4 BCE + 0.3 Dice + 0.2 MSE + 0.1 (1-SSIM)
    def compound(lg, t):
        p = torch.sigmoid(lg.float())
        return (0.4 * bce(lg.float(), t) + 0.3 * dice_loss(lg.float(), t)
                + 0.2 * F.mse_loss(p, t) + 0.1 * (1 - ssim(p, t, data_range=1.0, win_size=7)))
    return compound


# ----------------------------------------------------------------------------- data
class HamDataset(Dataset):
    def __init__(self, ids, img_index, proc_dir, mask_dir, mode, size, augment):
        self.ids, self.img_index = ids, img_index
        self.proc_dir, self.mask_dir, self.mode, self.size = proc_dir, mask_dir, mode, size
        self.aug = None
        if augment:
            import albumentations as A
            self.aug = A.Compose([
                A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),  # paper lists rotation 0-90 degrees
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.10, rotate_limit=30, p=0.5),
                A.RandomBrightnessContrast(p=0.3), A.GaussianBlur(blur_limit=(3, 3), p=0.2),
            ], additional_targets={"proc": "image"}, seed=42)

    def _load(self, path, gray=False, resample=Image.BICUBIC):
        if gray:
            im = Image.open(path).convert("L")
            return np.array(im.resize(
                (self.size, self.size), Image.NEAREST
            ))

        im = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Cannot read image: {path}")

        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        return cv2.resize(
            im, (self.size, self.size),
            interpolation=cv2.INTER_CUBIC
        )

    def __getitem__(self, i):
        iid = self.ids[i]
        img = self._load(self.img_index[iid])
        proc = img
        if self.mode in ("hf3", "dual6"):
            pp = os.path.join(self.proc_dir, iid + ".png")
            if not os.path.exists(pp):
                pp = os.path.join(self.proc_dir, iid + ".jpg")
            proc = self._load(pp)
        mask = (self._load(os.path.join(self.mask_dir, iid + "_segmentation.png"), True, Image.NEAREST) > 127).astype(np.uint8)
        if self.aug is not None:
            out = self.aug(image=img, proc=proc, mask=mask)
            img, proc, mask = out["image"], out["proc"], out["mask"]
        t = lambda a: torch.from_numpy(a).permute(2, 0, 1).float() / 127.5 - 1.0  # [-1, 1]
        img_t, proc_t = t(img), t(proc)
        x = {"raw3": img_t, "hf3": proc_t, "dual6": torch.cat([img_t, proc_t]),
             "rawraw6": torch.cat([img_t, img_t])}[self.mode]
        return x, torch.from_numpy(mask).float().unsqueeze(0)

    def __len__(self):
        return len(self.ids)


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def batch_metrics(logits, target, thr=0.5, eps=1e-7):
    pred = (torch.sigmoid(logits.float()) > thr).float()
    tp = (pred * target).sum((1, 2, 3)); fp = (pred * (1 - target)).sum((1, 2, 3))
    fn = ((1 - pred) * target).sum((1, 2, 3)); tn = ((1 - pred) * (1 - target)).sum((1, 2, 3))
    return {"dice": (2 * tp + eps) / (2 * tp + fp + fn + eps), "iou": (tp + eps) / (tp + fp + fn + eps),
            "precision": (tp + eps) / (tp + fp + eps), "recall": (tp + eps) / (tp + fn + eps),
            "specificity": (tn + eps) / (tn + fp + eps),
            "accuracy": (tp + tn) / (tp + tn + fp + fn)}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); acc = {k: [] for k in ["dice", "iou", "precision", "recall", "specificity", "accuracy"]}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        for k, v in batch_metrics(model(x), y).items():
            acc[k].append(v.cpu())
    return {k: torch.cat(v).numpy() for k, v in acc.items()}  # per-image arrays


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- train
def build_index(args):
    import pandas as pd
    meta = pd.read_csv(args.metadata)
    idx = {}
    for d in args.img_dirs:
        for p in glob.glob(os.path.join(d, "*.jpg")):
            idx[os.path.splitext(os.path.basename(p))[0]] = p
    meta = meta[meta["image_id"].isin(idx) & meta["image_id"].map(
        lambda i: os.path.exists(os.path.join(args.mask_dir, i + "_segmentation.png")))]
    return meta.reset_index(drop=True), idx


def train(args):
    from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta, idx = build_index(args)
    print(f"{len(meta)} images, {meta['lesion_id'].nunique()} lesions with masks")
    os.makedirs(args.out, exist_ok=True)
    folds = pd.read_csv(args.folds_csv)

    assert len(folds) == 10015
    assert folds["image_id"].is_unique
    assert folds["lesion_id"].nunique() == 7470
    assert folds.groupby("lesion_id")["fold"].nunique().max() == 1
    assert set(folds["image_id"]) == set(meta["image_id"])
    assert set(folds["fold"]) == set(range(5))
    assert args.folds == 5

    for fold in range(5):
        if args.run_folds and fold not in args.run_folds:
            continue
        tag = f"{args.mode}_aug{args.aug}_bn{args.bn}_att{args.att}" + ("" if args.res else "_res0") + f"_{args.loss}_seed{args.seed}_fold{fold}"
        out_json = os.path.join(args.out, tag + ".json")
        if os.path.exists(out_json):
            print("skip", tag); continue
        parts = split_for_fold(
            folds, fold, val_frac=0.10, seed=42
        )
        tr_ids = parts["train"]["image_id"].tolist()
        va_ids = parts["val"]["image_id"].tolist()
        te_ids = parts["test"]["image_id"].tolist()

        assert len(tr_ids) + len(va_ids) + len(te_ids) == 10015

        if args.mode in ("hf3", "dual6"):
            proc = Path(args.proc_dir.replace("{fold}", str(fold)))
            available = {x.stem for x in proc.glob("*.png")}
            assert set(folds["image_id"]) == available, (
                f"Incomplete predictions in {proc}"
            )
        # hard check: no lesion shared between partitions
        L = lambda ids: set(meta[meta["image_id"].isin(ids)]["lesion_id"])
        assert not (L(tr_ids) & L(te_ids)) and not (L(va_ids) & L(te_ids)) and not (L(tr_ids) & L(va_ids))
        print(f"[{tag}] train {len(tr_ids)} | val {len(va_ids)} | test {len(te_ids)}")

        mk = lambda ids, aug, sh: DataLoader(
            HamDataset(ids, idx, args.proc_dir.replace("{fold}", str(fold)), args.mask_dir, args.mode, args.size, aug),
            batch_size=args.batch, shuffle=sh, num_workers=args.workers, drop_last=False)
        tr_l, va_l, te_l = mk(tr_ids, bool(args.aug), True), mk(va_ids, False, False), mk(te_ids, False, False)

        set_seed(args.seed)
        model = ResidualAttentionUNet(IN_CH[args.mode], bool(args.bn), bool(args.att), bool(args.res)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=5, min_lr=1e-6)
        loss_fn = make_loss(args.loss)
        use_amp = device == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best, best_ep, bad = -1, 0, 0
        hist = []
        ckpt = os.path.join(args.out, tag + ".pth")
        for ep in range(args.epochs):
            epoch_start = time.perf_counter()
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            model.train(); run, nb = 0.0, 0
            for x, y in tr_l:
                x, y = x.to(device), y.to(device)
                with torch.autocast(device, enabled=use_amp):
                    loss = loss_fn(model(x), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(opt); scaler.update()
                run += loss.item(); nb += 1
            vd = float(evaluate(model, va_l, device)["dice"].mean())
            sched.step(vd)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - epoch_start
            peak = (
                torch.cuda.max_memory_allocated() / 1024**3
                if device == "cuda" else 0
            )
            print(f"  Epoch seconds: {elapsed:.2f} | Peak GPU GiB: {peak:.3f}", flush=True)
            hist.append({"epoch": ep + 1, "train_loss": run / max(nb, 1), "val_dice": vd, "lr": opt.param_groups[0]["lr"]})
            print(f"  epoch {ep+1:02d} mean_loss {run/max(nb,1):.4f} val_dice {vd:.4f}")
            if vd > best:
                best, best_ep, bad = vd, ep + 1, 0; torch.save(model.state_dict(), ckpt)
            else:
                bad += 1
                if bad >= args.patience:
                    break
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))  # best-validation weights
        if args.pilot:
            print("Pilot completed. Held-out test set not evaluated.")
            return

        res = evaluate(model, te_l, device)

        per_image = parts["test"][["image_id", "lesion_id", "dx"]].copy()
        per_image["fold"] = fold
        per_image["mode"] = args.mode

        for metric, values in res.items():
            assert len(values) == len(per_image)
            assert np.isfinite(values).all()
            per_image[metric] = values

        per_image.to_csv(
            os.path.join(args.out, tag + "_per_image.csv"),
            index=False
        )
        np.save(os.path.join(args.out, tag + "_per_image_dice.npy"), res["dice"])
        rec = {"tag": tag, "args": vars(args), "fold": fold, "best_epoch": best_ep, "val_dice": best,
               "history": hist, "n_train": len(tr_ids), "n_val": len(va_ids), "n_test": len(te_ids),
               **{k: float(v.mean()) for k, v in res.items()}}
        json.dump(rec, open(out_json, "w"), indent=1)
        print(f"  TEST dice {rec['dice']:.4f} iou {rec['iou']:.4f} acc {rec['accuracy']:.4f}")


# ----------------------------------------------------------------------------- summary / stats
def summarize(args):
    import collections
    groups = collections.defaultdict(list)
    for f in glob.glob(os.path.join(args.out, "*.json")):
        r = json.load(open(f)); groups[r["tag"].rsplit("_fold", 1)[0]].append(r)
    print(f"{'configuration':62s} folds  Dice            IoU             Prec            Recall          Acc")
    for k, rs in sorted(groups.items()):
        ms = lambda m: f"{np.mean([r[m] for r in rs]):.4f}+-{np.std([r[m] for r in rs], ddof=1) if len(rs) > 1 else 0:.4f}"
        print(f"{k:62s} {len(rs):3d}    {ms('dice')}  {ms('iou')}  {ms('precision')}  {ms('recall')}  {ms('accuracy')}")
    # paired Wilcoxon on per-image Dice between two configs (same folds => same test images)
    if args.compare:
        from scipy.stats import wilcoxon
        a, b = args.compare
        da = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(args.out, a + "_fold*_per_image_dice.npy")))])
        db = np.concatenate([np.load(f) for f in sorted(glob.glob(os.path.join(args.out, b + "_fold*_per_image_dice.npy")))])
        print(f"Wilcoxon {a} vs {b}: n={len(da)}, p={wilcoxon(da, db).pvalue:.3g}, mean diff={np.mean(da-db):+.4f}")


def plot(args):
    """Training curves (mean train loss and validation Dice per epoch) from the saved JSON files."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), dpi=300)
    for f in sorted(glob.glob(os.path.join(args.out, f"{args.mode}_*.json"))):
        r = json.load(open(f)); h = r.get("history")
        if not h: continue
        e = [x["epoch"] for x in h]
        ax[0].plot(e, [x["train_loss"] for x in h], label=f"fold {r['fold']}")
        ax[1].plot(e, [x["val_dice"] for x in h], label=f"fold {r['fold']}")
    ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Mean training loss"); ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Validation Dice")
    for a in ax: a.grid(alpha=.3); a.legend()
    plt.tight_layout(); plt.savefig(os.path.join(args.out, f"training_curves_{args.mode}.png")); print("saved training curves")


# ----------------------------------------------------------------------------- cost
def profile(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m = ResidualAttentionUNet(IN_CH[args.mode], bool(args.bn), bool(args.att), bool(args.res)).to(device).eval()
    x = torch.randn(1, IN_CH[args.mode], args.size, args.size, device=device)
    print(f"params: {sum(p.numel() for p in m.parameters())/1e6:.3f} M")
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            m(x)
        print(f"FLOPs (2 x MACs): {fc.get_total_flops()/1e9:.2f} G")
    except Exception as e:
        print("FLOP counter unavailable:", e)
    with torch.no_grad():
        for _ in range(10): m(x)
        if device == "cuda": torch.cuda.synchronize()
        t = time.time()
        for _ in range(50): m(x)
        if device == "cuda": torch.cuda.synchronize()
    print(f"latency: {(time.time()-t)/50*1000:.2f} ms/image on {device}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "summarize", "profile", "plot"])
    ap.add_argument("--mode", choices=list(IN_CH), default="dual6")
    ap.add_argument("--aug", type=int, default=1)
    ap.add_argument("--bn", type=int, default=1, help="1 = BatchNorm after each conv (as the paper states)")
    ap.add_argument("--att", type=int, default=1, help="0 = remove attention gates (ablation)")
    ap.add_argument("--res", type=int, default=1, help="0 = remove residual shortcuts (ablation)")
    ap.add_argument("--loss", choices=["compound", "bce_dice"], default="compound")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--folds_csv", default="folds.csv")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--run_folds", type=int, nargs="*", default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--img_dirs", nargs="+")
    ap.add_argument("--proc_dir"); ap.add_argument("--mask_dir"); ap.add_argument("--metadata")
    ap.add_argument("--out", default="results")
    ap.add_argument("--compare", nargs=2, default=None, help="two config tags (without _foldK) for a paired test")
    a = ap.parse_args()
    {"train": train, "summarize": summarize, "profile": profile, "plot": plot}[a.cmd](a)

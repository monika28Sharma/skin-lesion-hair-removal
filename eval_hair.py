"""Score hair-removal outputs against the clean references (Section 5.1, Table 6).

Each --method NAME=FOLDER is a folder of outputs named like the test hairy images.
The do-nothing baseline (hairy input scored against the clean reference) is always added.
Metrics per image: PSNR, SSIM, MS-SSIM, MSE over the whole image, and PSNR and MSE inside
the hair mask only. Summary: mean, SD over images, and a bootstrap 95% CI of the mean.
A paired Wilcoxon test compares every method with the first one given.

Usage:
  python eval_hair.py --pairs pairs/fold0 --method Proposed=preds/proposed_fold0 \
      --method DullRazor=preds/dullrazor_fold0 --out results/hair_fold0
To pool several folds, run this per fold, then: python eval_hair.py --pool results/hair_fold*/per_image.csv --out results/hair_all
"""
import argparse, os, glob
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from skimage.metrics import peak_signal_noise_ratio as sk_psnr, structural_similarity as sk_ssim
from tqdm import tqdm
from common import load_rgb

try:
    import torch
    from pytorch_msssim import ms_ssim as _ms_ssim
except ImportError:
    _ms_ssim = None


def ms_ssim(a, b):
    if _ms_ssim is None:
        return np.nan
    t = lambda x: torch.from_numpy(x.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    # default 5-scale weights, 11-pixel Gaussian window; valid for 256 x 256 inputs (side > 160)
    return float(_ms_ssim(t(a), t(b), data_range=1.0))


def score(pred, clean, mask):
    p, c = pred.astype(np.float64), clean.astype(np.float64)
    m = mask > 0
    mse_in = ((p - c) ** 2)[m].mean() if m.any() else np.nan
    return {
        "PSNR": sk_psnr(clean, pred, data_range=255),
        "SSIM": sk_ssim(clean, pred, channel_axis=2, data_range=255),
        "MS_SSIM": ms_ssim(pred, clean),
        "MSE": ((p - c) ** 2).mean() / 255.0 ** 2,
        "PSNR_hair": 10 * np.log10(255.0 ** 2 / max(mse_in, 1e-10)) if m.any() else np.nan,
        "MSE_hair": mse_in / 255.0 ** 2 if m.any() else np.nan,
    }


def summarise(per, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    metrics = ["PSNR", "SSIM", "MS_SSIM", "MSE", "PSNR_hair", "MSE_hair"]
    methods = list(dict.fromkeys(per.method))
    ref = methods[0]
    for meth in methods:
        d = per[per.method == meth].sort_values("image")
        r = {"method": meth, "n": len(d)}
        for k in metrics:
            v = d[k].dropna().values
            if len(v) == 0:
                continue
            boots = rng.choice(v, (n_boot, len(v))).mean(1)
            r[f"{k}_mean"], r[f"{k}_sd"] = v.mean(), v.std(ddof=1)
            r[f"{k}_ci_low"], r[f"{k}_ci_high"] = np.percentile(boots, [2.5, 97.5])
        if meth != ref:
            a_ = per[per.method == ref].set_index("image").PSNR
            b_ = d.set_index("image").PSNR
            common = a_.index.intersection(b_.index)
            r[f"p_PSNR_vs_{ref}"] = wilcoxon(a_[common], b_[common]).pvalue
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs")
    ap.add_argument("--method", action="append", default=[], help="NAME=FOLDER, first one is the reference")
    ap.add_argument("--pool", nargs="*", help="per_image.csv files to pool instead of scoring")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.pool:
        per = pd.concat([pd.read_csv(f).assign(fold=i) for i, f in enumerate(a.pool)])
        per["image"] = per["fold"].astype(str) + "/" + per["image"]
    else:
        if _ms_ssim is None:
            print("pytorch_msssim not installed: MS-SSIM will be empty (pip install pytorch-msssim)")
        idx = pd.read_csv(os.path.join(a.pairs, "index.csv"))
        idx = idx[idx.part == "test"]
        methods = [m.split("=", 1) for m in a.method] + [["Do-nothing (hairy input)", None]]
        rows = []
        for _, r in tqdm(idx.iterrows(), total=len(idx)):
            clean = load_rgb(os.path.join(a.pairs, r.clean), None)
            mask = load_rgb(os.path.join(a.pairs, r["mask"]), None)[..., 0]
            name = os.path.basename(r.hairy)
            for meth, folder in methods:
                src = os.path.join(a.pairs, r.hairy) if folder is None else os.path.join(folder, name)
                rows.append({"method": meth, "image": name, **score(load_rgb(src, None), clean, mask)})
        per = pd.DataFrame(rows)
    per.to_csv(os.path.join(a.out, "per_image.csv"), index=False)
    summ = summarise(per)
    summ.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    cols = ["method", "n"] + [c for c in summ.columns if c.endswith(("_mean", "_sd")) and c.split("_")[0] in ("PSNR", "SSIM", "MS")]
    print(summ[cols].round(4).to_string(index=False))
    print("Table 6: use PSNR/SSIM/MS_SSIM mean +- SD; Section 5.1: quote PSNR_hair and the do-nothing row.")

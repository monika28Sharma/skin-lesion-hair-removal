"""Regenerate Figures 5, 6 and 7 from your own results.

fig5:  hair-removal comparison, exactly the methods of Table 6 (published values are
       drawn hatched and labelled "reported", re-run values solid with SD error bars).
fig6:  training curves from train_hair.py log.csv (and optionally your segmentation log with
       columns epoch, train_dice, val_dice).
fig7:  qualitative grid with the TRUE predicted contour (green) and ground truth contour (white).

Usage:
  python plot_figures.py fig5 --summary results/hair_all/summary.csv --out fig5.pdf
  python plot_figures.py fig6 --hair-log runs/hair_fold0/log.csv --seg-log seg_fold0_log.csv --out fig6.pdf
  python plot_figures.py fig7 --rows rows.csv --out fig7.pdf
      rows.csv columns: original, hairfree, gt_mask, pred_mask   (one row per example; include failure cases)
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2

PUBLISHED = [  # Table 6, values quoted from the papers (different protocols)
    ("Lee et al. 1997", 29.158, 0.8900, 0.9450),
    ("Abbas et al. 2011", 26.080, 0.8670, 0.8700),
    ("Bibiloni et al. 2017", 29.785, 0.8850, 0.9130),
    ("Talavera-Martinez et al. 2021", 35.137, 0.9260, 0.9750),
    ("El-Shafai et al. 2024", 36.815, 0.9358, 0.9767),
    ("Halladja et al. 2025", 40.97, 0.950, 0.985),
]
plt.rcParams.update({"font.size": 10, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})


def fig5(summary, out):
    s = pd.read_csv(summary)
    names = [p[0] for p in PUBLISHED] + list(s.method)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, (k, col) in zip(axes, [("PSNR (dB)", "PSNR"), ("SSIM", "SSIM"), ("MS-SSIM", "MS_SSIM")]):
        pub = [p[{"PSNR": 1, "SSIM": 2, "MS_SSIM": 3}[col]] for p in PUBLISHED]
        ours = s.get(f"{col}_mean", pd.Series(np.nan, index=s.index)).tolist()
        sd = s.get(f"{col}_sd", pd.Series(0.0, index=s.index)).fillna(0).tolist()
        y = np.arange(len(names))
        ax.barh(y[:len(pub)], pub, color="#cfd8e3", hatch="///", edgecolor="#5b6b7f", label="reported in paper")
        ax.barh(y[len(pub):], ours, xerr=sd, color="#2f6db3", capsize=3, label="re-run on our test set")
        ax.set_title(k)
        vals = [v for v in pub + ours if np.isfinite(v)]
        ax.set_xlim(min(vals) * 0.9, max(vals) * 1.03)
    axes[0].set_yticks(np.arange(len(names)), names)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=300)


def fig6(hair_log, seg_log, out):
    h = pd.read_csv(hair_log)
    n = 2 if seg_log else 1
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 3.8))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    ax.plot(h.epoch, h.train_L_hair, label="train $L_{hair}$")
    ax.plot(h.epoch, h.val_L_hair, label="validation $L_{hair}$")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title("Hair removal")
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    ax2.plot(h.epoch, h.val_PSNR, "k--", lw=1, label="validation PSNR")
    ax2.plot(h.epoch, h.val_PSNR_do_nothing, "k:", lw=1, label="do-nothing PSNR")
    ax2.set_ylabel("PSNR (dB)")
    l1, b1 = ax.get_legend_handles_labels(); l2, b2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, b1 + b2, frameon=False, fontsize=8)
    if seg_log:
        s = pd.read_csv(seg_log)
        axes[1].plot(s.epoch, s.train_dice, label="train Dice")
        axes[1].plot(s.epoch, s.val_dice, label="validation Dice")
        axes[1].set_xlabel("epoch"); axes[1].set_ylabel("Dice"); axes[1].set_title("Segmentation")
        axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=300)


def _read(p, gray=False):
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_NEAREST if gray else cv2.INTER_CUBIC)
    return im if gray else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def fig7(rows_csv, out):
    rows = pd.read_csv(rows_csv)
    titles = ["Original", "Hair-free", "Ground truth", "Predicted mask", "Contours"]
    fig, axes = plt.subplots(len(rows), 5, figsize=(10, 2.1 * len(rows)))
    axes = np.atleast_2d(axes)
    for i, r in rows.iterrows():
        o, hf = _read(r.original), _read(r.hairfree)
        gt, pr = _read(r.gt_mask, True) > 127, _read(r.pred_mask, True) > 127
        ov = o.copy()
        for m, col in [(gt, (255, 255, 255)), (pr, (0, 220, 0))]:
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cs, -1, col, 2, lineType=cv2.LINE_AA)
        dice = 2 * (gt & pr).sum() / max(gt.sum() + pr.sum(), 1)
        for j, im in enumerate([o, hf, gt, pr, ov]):
            ax = axes[i, j]
            ax.imshow(im, cmap="gray" if im.ndim == 2 else None); ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(titles[j])
        axes[i, 4].set_xlabel(f"Dice {dice:.3f}", fontsize=9)
    fig.text(0.5, 0.005, "white: ground truth contour   green: predicted contour", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(out, dpi=300)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["fig5", "fig6", "fig7"])
    ap.add_argument("--summary"); ap.add_argument("--hair-log"); ap.add_argument("--seg-log")
    ap.add_argument("--rows"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    {"fig5": lambda: fig5(a.summary, a.out), "fig6": lambda: fig6(a.hair_log, a.seg_log, a.out),
     "fig7": lambda: fig7(a.rows, a.out)}[a.which]()
    print("wrote", a.out)

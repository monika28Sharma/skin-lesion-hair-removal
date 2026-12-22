"""Train DenoiseNet and HairRemovalNet against clean references (Section 3.2, Table 5).

DenoiseNet:     input = hairy + Gaussian noise (sigma ~ U(0, --noise-max)), target = noise-free hairy image
                L_denoise = 0.5 MSE + 0.5 L1                                             (Eq. 2)
HairRemovalNet: input = DenoiseNet output (detached), target = CLEAN reference image
                L_hair = 0.7 L1 + 0.3 MSE                                                (Eq. 3)

The hair-removal loss therefore penalises any hair left in the output, which answers
Reviewer 2 comment 2. DenoiseNet no longer learns an identity map, because its input
is noisier than its target.

Usage:
  python train_hair.py --pairs pairs/fold0 --out runs/hair_fold0
Writes best.pt (lowest validation L_hair), last.pt and log.csv (one row per epoch).
"""
import argparse, os, time
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from common import seed_everything
from datasets import PairDataset
from models import DenoiseNet, HairRemovalNet, count_params


def l_denoise(pred, target):
    return 0.5 * F.mse_loss(pred, target) + 0.5 * F.l1_loss(pred, target)


def l_hair(pred, target):
    return 0.7 * F.l1_loss(pred, target) + 0.3 * F.mse_loss(pred, target)


def psnr(pred, target):
    mse = F.mse_loss(pred.clamp(0, 1), target, reduction="none").flatten(1).mean(1)
    return (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).mean().item()


def add_noise(x, noise_max):
    sigma = torch.rand(x.size(0), 1, 1, 1, device=x.device) * noise_max
    return (x + sigma * torch.randn_like(x)).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--noise-max", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    seed_everything(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    tr = DataLoader(PairDataset(a.pairs, "train", augment=True), a.batch, shuffle=True,
                    num_workers=a.workers, drop_last=True)
    va = DataLoader(PairDataset(a.pairs, "val"), a.batch, num_workers=a.workers)
    dn, hr = DenoiseNet().to(dev), HairRemovalNet().to(dev)
    print(f"DenoiseNet {count_params(dn):,} params, HairRemovalNet {count_params(hr):,} params")
    opt_d = torch.optim.Adam(dn.parameters(), a.lr, betas=(0.9, 0.999))
    opt_h = torch.optim.Adam(hr.parameters(), a.lr, betas=(0.9, 0.999))

    log, best = [], float("inf")
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        dn.train(); hr.train()
        s = {"ld": 0.0, "lh": 0.0, "n": 0}
        for hairy, clean, _ in tr:
            hairy, clean = hairy.to(dev), clean.to(dev)
            den = dn(add_noise(hairy, a.noise_max))
            ld = l_denoise(den, hairy)
            opt_d.zero_grad(); ld.backward(); opt_d.step()
            out = hr(den.detach())                      # no gradient into DenoiseNet
            lh = l_hair(out, clean)
            opt_h.zero_grad(); lh.backward(); opt_h.step()
            s["ld"] += ld.item(); s["lh"] += lh.item(); s["n"] += 1
        dn.eval(); hr.eval()
        v = {"lh": 0.0, "psnr": 0.0, "psnr_in": 0.0, "n": 0}
        with torch.no_grad():
            for hairy, clean, _ in va:
                hairy, clean = hairy.to(dev), clean.to(dev)
                out = hr(dn(hairy)).clamp(0, 1)
                v["lh"] += l_hair(out, clean).item()
                v["psnr"] += psnr(out, clean)
                v["psnr_in"] += psnr(hairy, clean)      # do-nothing reference
                v["n"] += 1
        row = {"epoch": ep, "train_L_denoise": s["ld"] / s["n"], "train_L_hair": s["lh"] / s["n"],
               "val_L_hair": v["lh"] / v["n"], "val_PSNR": v["psnr"] / v["n"],
               "val_PSNR_do_nothing": v["psnr_in"] / v["n"], "seconds": time.time() - t0}
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(a.out, "log.csv"), index=False)
        print(" ".join(f"{k}={x:.4f}" if isinstance(x, float) else f"{k}={x}" for k, x in row.items()))
        ckpt = {"denoise": dn.state_dict(), "hair": hr.state_dict(), "epoch": ep, "args": vars(a)}
        torch.save(ckpt, os.path.join(a.out, "last.pt"))
        if row["val_L_hair"] < best:
            best = row["val_L_hair"]
            torch.save(ckpt, os.path.join(a.out, "best.pt"))
    print("done; best val L_hair", best)


if __name__ == "__main__":
    main()

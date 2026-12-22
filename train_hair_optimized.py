
import argparse
import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from datasets import PairDataset
from models import DenoiseNet, HairRemovalNet, count_params
from common import seed_everything


def l_denoise(pred, target):
    return (
        0.5 * F.mse_loss(pred, target)
        + 0.5 * F.l1_loss(pred, target)
    )


def l_hair(pred, target, mask, lam=0.0):
    error = (
        0.7 * torch.abs(pred - target)
        + 0.3 * (pred - target).square()
    )

    global_loss = error.mean()

    if lam == 0:
        return global_loss

    mask = mask.expand_as(error)

    masked_loss = (
        (error * mask).sum()
        / mask.sum().clamp_min(1.0)
    )

    return global_loss + lam * masked_loss


def add_noise(x, noise_max):
    sigma = torch.rand(
        x.size(0), 1, 1, 1, device=x.device
    ) * noise_max

    return (
        x + sigma * torch.randn_like(x)
    ).clamp(0, 1)


def validate(dn, hr, loader, device):
    dn.eval()
    hr.eval()

    global_psnr = []
    hair_psnr = []
    losses = []
    baseline_psnr = []

    with torch.no_grad():
        for hairy, clean, mask in loader:

            hairy = hairy.to(device)
            clean = clean.to(device)
            mask = mask.to(device)

            pred = hr(dn(hairy)).clamp(0, 1)

            error = (pred - clean).square()

            mse = error.flatten(1).mean(1)

            global_psnr.extend(
                (-10 * torch.log10(
                    mse.clamp_min(1e-10)
                )).cpu().tolist()
            )

            m = mask.expand_as(error)
            count = m.flatten(1).sum(1)

            masked_mse = (
                (error * m).flatten(1).sum(1)
                / count.clamp_min(1)
            )

            valid = count > 0

            hair_psnr.extend(
                (-10 * torch.log10(
                    masked_mse[valid].clamp_min(1e-10)
                )).cpu().tolist()
            )

            loss = (
                0.7 * (pred - clean).abs()
                + 0.3 * error
            ).flatten(1).mean(1)

            losses.extend(loss.cpu().tolist())

            base_mse = (
                (hairy - clean).square()
                .flatten(1).mean(1)
            )

            baseline_psnr.extend(
                (-10 * torch.log10(
                    base_mse.clamp_min(1e-10)
                )).cpu().tolist()
            )

    return {
        "val_L_hair": float(np.mean(losses)),
        "val_PSNR": float(np.mean(global_psnr)),
        "val_PSNR_hair": float(np.mean(hair_psnr)),
        "val_PSNR_do_nothing": float(
            np.mean(baseline_psnr)
        )
    }


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", required=True)

    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--noise-max", type=float, default=0.03)
    ap.add_argument("--lambda-mask", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)

    a = ap.parse_args()

    seed_everything(a.seed)

    os.makedirs(a.out, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    tr = DataLoader(
        PairDataset(a.pairs, "train", augment=True),
        batch_size=a.batch,
        shuffle=True,
        num_workers=a.workers,
        drop_last=True
    )

    va = DataLoader(
        PairDataset(a.pairs, "val", augment=False),
        batch_size=a.batch,
        shuffle=False,
        num_workers=a.workers
    )

    dn = DenoiseNet().to(device)
    hr = HairRemovalNet().to(device)

    ckpt = torch.load(
        a.resume,
        map_location=device,
        weights_only=True
    )

    dn.load_state_dict(ckpt["denoise"])
    hr.load_state_dict(ckpt["hair"])

    print("Loaded checkpoint epoch:", ckpt["epoch"])

    print("DenoiseNet parameters:", count_params(dn))
    print("HairRemovalNet parameters:", count_params(hr))

    opt_d = torch.optim.Adam(
        dn.parameters(), lr=a.lr
    )

    opt_h = torch.optim.Adam(
        hr.parameters(), lr=a.lr
    )

    sch_d = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_d,
        T_max=a.epochs,
        eta_min=a.min_lr
    )

    sch_h = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_h,
        T_max=a.epochs,
        eta_min=a.min_lr
    )

    initial = validate(dn, hr, va, device)

    print("Initial validation:", initial)

    best = initial["val_PSNR"]
    wait = 0

    torch.save({
        "denoise": dn.state_dict(),
        "hair": hr.state_dict(),
        "epoch": ckpt["epoch"],
        "args": vars(a)
    }, os.path.join(a.out, "best.pt"))

    logs = []

    for epoch in range(1, a.epochs + 1):

        start = time.time()

        dn.train()
        hr.train()

        train_d = []
        train_h = []

        current_lr = opt_h.param_groups[0]["lr"]

        for hairy, clean, mask in tr:

            hairy = hairy.to(device)
            clean = clean.to(device)
            mask = mask.to(device)

            den = dn(add_noise(hairy, a.noise_max))

            ld = l_denoise(den, hairy)

            opt_d.zero_grad()
            ld.backward()
            opt_d.step()

            pred = hr(den.detach())

            lh = l_hair(
                pred, clean, mask, a.lambda_mask
            )

            opt_h.zero_grad()
            lh.backward()
            opt_h.step()

            train_d.append(ld.item())
            train_h.append(lh.item())

        metrics = validate(dn, hr, va, device)

        row = {
            "epoch": epoch,
            "train_L_denoise": np.mean(train_d),
            "train_L_hair": np.mean(train_h),
            **metrics,
            "lr": current_lr,
            "seconds": time.time() - start
        }

        logs.append(row)

        pd.DataFrame(logs).to_csv(
            os.path.join(a.out, "log.csv"),
            index=False
        )

        print(
            f"epoch={epoch} "
            f"train_L_hair={row['train_L_hair']:.6f} "
            f"val_L_hair={row['val_L_hair']:.6f} "
            f"val_PSNR={row['val_PSNR']:.4f} "
            f"val_PSNR_hair={row['val_PSNR_hair']:.4f} "
            f"lr={current_lr:.8f} "
            f"seconds={row['seconds']:.2f}"
        )

        state = {
            "denoise": dn.state_dict(),
            "hair": hr.state_dict(),
            "epoch": ckpt["epoch"] + epoch,
            "args": vars(a)
        }

        torch.save(
            state,
            os.path.join(a.out, "last.pt")
        )

        if metrics["val_PSNR"] > best:

            best = metrics["val_PSNR"]
            wait = 0

            torch.save(
                state,
                os.path.join(a.out, "best.pt")
            )

            print(f"New best PSNR: {best:.4f} dB")

        else:
            wait += 1

        sch_d.step()
        sch_h.step()

        if wait >= a.patience:
            print("Early stopping at epoch", epoch)
            break

    print("Done. Best validation PSNR:", best)


if __name__ == "__main__":
    main()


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


# ==========================================================
# 1. DENOISING LOSS
# ==========================================================

def l_denoise(pred, target):

    return (
        0.5 * F.mse_loss(pred, target)
        + 0.5 * F.l1_loss(pred, target)
    )


# ==========================================================
# 2. HAIR REMOVAL LOSS
# ==========================================================

def l_hair(pred, target, mask, lam=0.0, mse_weight=0.3):

    error = (
        (1.0 - mse_weight) * torch.abs(pred - target)
        + mse_weight * (pred - target).square()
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


# ==========================================================
# 3. GAUSSIAN NOISE AUGMENTATION
# ==========================================================

def add_noise(x, noise_max):

    sigma = torch.rand(
        x.size(0), 1, 1, 1,
        device=x.device
    ) * noise_max

    return (
        x + sigma * torch.randn_like(x)
    ).clamp(0, 1)


# ==========================================================
# 4. VALIDATION
# ==========================================================

def validate(dn, hr, loader, device):

    dn.eval()
    hr.eval()

    global_psnr = []
    hair_psnr = []
    nonhair_psnr = []
    losses = []
    baseline_psnr = []

    with torch.no_grad():

        for hairy, clean, mask in loader:

            hairy = hairy.to(device)
            clean = clean.to(device)
            mask = mask.to(device)

            # Forward pass
            pred = hr(dn(hairy)).clamp(0, 1)

            error = (pred - clean).square()

            # Global PSNR
            mse = error.flatten(1).mean(1)

            global_psnr.extend(
                (-10 * torch.log10(
                    mse.clamp_min(1e-10)
                )).cpu().tolist()
            )

            # Hair-region PSNR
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

            # Non-hair-region PSNR
            nonhair_mask = 1.0 - m

            nonhair_count = (
                nonhair_mask.flatten(1).sum(1)
            )

            nonhair_mse = (
                (error * nonhair_mask)
                .flatten(1).sum(1)
                / nonhair_count.clamp_min(1)
            )

            valid_nonhair = nonhair_count > 0

            nonhair_psnr.extend(
                (-10 * torch.log10(
                    nonhair_mse[valid_nonhair]
                    .clamp_min(1e-10)
                )).cpu().tolist()
            )

            # Fixed validation loss for fair comparison
            loss = (
                0.7 * (pred - clean).abs()
                + 0.3 * error
            ).flatten(1).mean(1)

            losses.extend(loss.cpu().tolist())

            # Do-nothing baseline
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

        "val_PSNR_hair": (
            float(np.mean(hair_psnr))
            if hair_psnr else float("nan")
        ),

        "val_PSNR_nonhair": (
            float(np.mean(nonhair_psnr))
            if nonhair_psnr else float("nan")
        ),

        "val_PSNR_do_nothing": float(
            np.mean(baseline_psnr)
        )
    }


# ==========================================================
# 5. MAIN TRAINING FUNCTION
# ==========================================================

def main():

    ap = argparse.ArgumentParser(
        description="Joint end-to-end hair removal training"
    )

    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", required=True)

    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)

    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-lr", type=float, default=1e-6)

    ap.add_argument("--noise-max", type=float, default=0.03)

    ap.add_argument("--lambda-mask", type=float, default=0.0)

    ap.add_argument("--alpha", type=float, default=0.1)

    ap.add_argument("--mse-weight", type=float, default=0.3)

    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)

    a = ap.parse_args()

    # Validate arguments
    if not 0.0 <= a.mse_weight <= 1.0:
        ap.error("--mse-weight must be between 0 and 1")

    if a.alpha < 0:
        ap.error("--alpha must be non-negative")

    if a.lambda_mask < 0:
        ap.error("--lambda-mask must be non-negative")

    if a.epochs < 1 or a.batch < 1 or a.patience < 1:
        ap.error("epochs, batch and patience must be positive")

    if not 0 <= a.min_lr <= a.lr or a.lr <= 0:
        ap.error("Invalid learning rate configuration")

    if a.noise_max < 0:
        ap.error("--noise-max must be non-negative")

    if not os.path.isfile(a.resume):
        raise FileNotFoundError(a.resume)

    # Prevent accidental overwriting of previous experiments
    if os.path.exists(os.path.join(a.out, "best.pt")):
        raise FileExistsError(
            "Output folder already contains best.pt. "
            "Please use a new output folder."
        )

    seed_everything(a.seed)

    os.makedirs(a.out, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("JOINT END-TO-END HAIR REMOVAL TRAINING")
    print("=" * 65)

    print("Device:", device)
    print("Epochs:", a.epochs)
    print("Batch size:", a.batch)
    print("Initial learning rate:", a.lr)
    print("Minimum learning rate:", a.min_lr)
    print("Denoising loss weight:", a.alpha)
    print("L1 weight:", 1.0 - a.mse_weight)
    print("MSE weight:", a.mse_weight)
    print("Mask loss weight:", a.lambda_mask)
    print("Seed:", a.seed)


    # ======================================================
    # 6. DATA LOADERS
    # ======================================================

    tr = DataLoader(
        PairDataset(
            a.pairs,
            "train",
            augment=True
        ),
        batch_size=a.batch,
        shuffle=True,
        num_workers=a.workers,
        drop_last=True
    )

    va = DataLoader(
        PairDataset(
            a.pairs,
            "val",
            augment=False
        ),
        batch_size=a.batch,
        shuffle=False,
        num_workers=a.workers
    )

    if len(tr) == 0 or len(va) == 0:
        raise ValueError(
            "Training or validation loader is empty."
        )

    print("Training pairs:", len(tr.dataset))
    print("Validation pairs:", len(va.dataset))


    # ======================================================
    # 7. LOAD PRETRAINED NETWORKS
    # ======================================================

    dn = DenoiseNet().to(device)
    hr = HairRemovalNet().to(device)

    ckpt = torch.load(
        a.resume,
        map_location=device,
        weights_only=True
    )

    dn.load_state_dict(ckpt["denoise"])
    hr.load_state_dict(ckpt["hair"])

    start_epoch = int(ckpt["epoch"])

    print("Loaded checkpoint epoch:", start_epoch)

    dn_params = count_params(dn)
    hr_params = count_params(hr)

    print("DenoiseNet parameters:", dn_params)
    print("HairRemovalNet parameters:", hr_params)
    print("Total parameters:", dn_params + hr_params)


    # ======================================================
    # 8. OPTIMIZERS
    # ======================================================

    opt_d = torch.optim.Adam(
        dn.parameters(),
        lr=a.lr
    )

    opt_h = torch.optim.Adam(
        hr.parameters(),
        lr=a.lr
    )


    # ======================================================
    # 9. LEARNING RATE SCHEDULERS
    # ======================================================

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


    # ======================================================
    # 10. INITIAL VALIDATION
    # ======================================================

    initial = validate(dn, hr, va, device)

    print("\nInitial validation results:")

    for key, value in initial.items():
        print(f"{key}: {value:.6f}")

    best = initial["val_PSNR"]

    best_epoch = 0

    wait = 0

    # Save initial model as a fallback
    torch.save({
        "denoise": dn.state_dict(),
        "hair": hr.state_dict(),
        "epoch": start_epoch,
        "args": vars(a)
    }, os.path.join(a.out, "best.pt"))

    # Include initial validation in the log
    logs = [{
        "epoch": 0,
        "total_epoch": start_epoch,
        "train_L_denoise": float("nan"),
        "train_L_hair": float("nan"),
        "train_L_total": float("nan"),
        **initial,
        "lr": a.lr,
        "seconds": 0.0
    }]

    pd.DataFrame(logs).to_csv(
        os.path.join(a.out, "log.csv"),
        index=False
    )


    # ======================================================
    # 11. JOINT END-TO-END TRAINING
    # ======================================================

    for epoch in range(1, a.epochs + 1):

        start = time.time()

        dn.train()
        hr.train()

        train_d = []
        train_h = []
        train_total = []

        current_lr = opt_h.param_groups[0]["lr"]

        for hairy, clean, mask in tr:

            hairy = hairy.to(device)
            clean = clean.to(device)
            mask = mask.to(device)

            # Reset both optimizers
            opt_d.zero_grad()
            opt_h.zero_grad()

            # ----------------------------------------------
            # Auxiliary denoising pathway
            # ----------------------------------------------

            noisy_hairy = add_noise(
                hairy,
                a.noise_max
            )

            den_noisy = dn(noisy_hairy)

            ld = l_denoise(
                den_noisy,
                hairy
            )

            # ----------------------------------------------
            # Joint hair removal pathway
            # ----------------------------------------------

            den = dn(hairy)

            # No detach: gradients flow through both networks
            pred = hr(den)

            lh = l_hair(
                pred,
                clean,
                mask,
                lam=a.lambda_mask,
                mse_weight=a.mse_weight
            )

            # ----------------------------------------------
            # Combined loss
            # ----------------------------------------------

            total_loss = a.alpha * ld + lh

            if not torch.isfinite(total_loss).item():
                raise RuntimeError(
                    "Non-finite training loss detected."
                )

            # Single backward pass
            total_loss.backward()

            # Update both networks
            opt_d.step()
            opt_h.step()

            train_d.append(ld.item())
            train_h.append(lh.item())
            train_total.append(total_loss.item())


        # ==================================================
        # 12. VALIDATION AFTER EACH EPOCH
        # ==================================================

        metrics = validate(
            dn,
            hr,
            va,
            device
        )

        row = {
            "epoch": epoch,

            "total_epoch": start_epoch + epoch,

            "train_L_denoise": np.mean(train_d),

            "train_L_hair": np.mean(train_h),

            "train_L_total": np.mean(train_total),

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
            f"train_L_denoise={row['train_L_denoise']:.6f} "
            f"train_L_hair={row['train_L_hair']:.6f} "
            f"train_L_total={row['train_L_total']:.6f} "
            f"val_L_hair={row['val_L_hair']:.6f} "
            f"val_PSNR={row['val_PSNR']:.4f} "
            f"val_PSNR_hair={row['val_PSNR_hair']:.4f} "
            f"val_PSNR_nonhair={row['val_PSNR_nonhair']:.4f} "
            f"lr={current_lr:.8f} "
            f"seconds={row['seconds']:.2f}"
        )


        # ==================================================
        # 13. SAVE CHECKPOINTS
        # ==================================================

        state = {
            "denoise": dn.state_dict(),
            "hair": hr.state_dict(),
            "epoch": start_epoch + epoch,
            "args": vars(a)
        }

        torch.save(
            state,
            os.path.join(a.out, "last.pt")
        )

        if metrics["val_PSNR"] > best:

            best = metrics["val_PSNR"]

            best_epoch = epoch

            wait = 0

            torch.save(
                state,
                os.path.join(a.out, "best.pt")
            )

            print(
                f"New best PSNR: {best:.4f} dB"
            )

        else:

            wait += 1


        # ==================================================
        # 14. UPDATE LEARNING RATE
        # ==================================================

        sch_d.step()
        sch_h.step()


        # ==================================================
        # 15. EARLY STOPPING
        # ==================================================

        if wait >= a.patience:

            print(
                "Early stopping at epoch",
                epoch
            )

            break


    # ======================================================
    # 16. FINAL TRAINING SUMMARY
    # ======================================================

    results = pd.DataFrame(logs)

    best_row = results.loc[
        results["val_PSNR"].idxmax()
    ]

    best_row.to_frame().T.to_csv(
        os.path.join(a.out, "best_summary.csv"),
        index=False
    )

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print(
        f"Initial validation PSNR: "
        f"{initial['val_PSNR']:.4f} dB"
    )

    print(
        f"Best validation PSNR: "
        f"{best:.4f} dB"
    )

    print(
        f"PSNR improvement: "
        f"{best - initial['val_PSNR']:.4f} dB"
    )

    print(
        f"Best hair-region PSNR at selected checkpoint: "
        f"{best_row['val_PSNR_hair']:.4f} dB"
    )

    print(
        f"Non-hair-region PSNR at selected checkpoint: "
        f"{best_row['val_PSNR_nonhair']:.4f} dB"
    )

    print("Best additional epoch:", best_epoch)

    print(
        "Best total checkpoint epoch:",
        start_epoch + best_epoch
    )

    print("Results saved in:", a.out)

    print("=" * 65)


if __name__ == "__main__":
    main()

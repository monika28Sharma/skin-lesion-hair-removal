import argparse
import random
import time
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from datasets import PairDataset
from unet_baseline import UNetBaseline


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    losses = []
    psnrs = []

    for hairy, clean, mask in loader:
        hairy = hairy.to(device)
        clean = clean.to(device)

        pred = model(hairy)

        l1 = (pred - clean).abs().flatten(1).mean(1)
        mse = (pred - clean).square().flatten(1).mean(1)

        loss = 0.7 * l1 + 0.3 * mse
        psnr = -10 * torch.log10(mse.clamp_min(1e-12))

        losses.extend(loss.cpu().tolist())
        psnrs.extend(psnr.cpu().tolist())

    return float(np.mean(losses)), float(np.mean(psnrs))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if (out / "best.pt").exists():
        raise RuntimeError("Checkpoint already exists")

    train_ds = PairDataset(
        args.pairs, "train", augment=True
    )

    val_ds = PairDataset(
        args.pairs, "val", augment=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda")
    )

    model = UNetBaseline().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=10,
        min_lr=args.min_lr
    )

    print("Device:", device)
    print("Training pairs:", len(train_ds))
    print("Validation pairs:", len(val_ds))
    print("Parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    best_psnr = -float("inf")
    best_epoch = 0
    stale_epochs = 0

    start = time.perf_counter()

    with (out / "history.csv").open("w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "epoch", "train_loss", "val_loss",
            "val_psnr", "lr", "seconds"
        ])

        for epoch in range(1, args.epochs + 1):

            epoch_start = time.perf_counter()
            model.train()

            running_loss = 0.0
            count = 0

            for hairy, clean, mask in train_loader:

                hairy = hairy.to(device)
                clean = clean.to(device)

                optimizer.zero_grad(set_to_none=True)

                pred = model(hairy)

                loss = (
                    0.7 * F.l1_loss(pred, clean)
                    + 0.3 * F.mse_loss(pred, clean)
                )

                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite loss")

                loss.backward()
                optimizer.step()

                running_loss += loss.item() * hairy.size(0)
                count += hairy.size(0)

            train_loss = running_loss / count

            val_loss, val_psnr = validate(
                model, val_loader, device
            )

            if not np.isfinite(val_psnr):
                raise RuntimeError("Non-finite validation PSNR")

            lr = optimizer.param_groups[0]["lr"]
            scheduler.step(val_psnr)

            elapsed = time.perf_counter() - epoch_start

            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"train_loss={train_loss:.6f} | "
                f"val_loss={val_loss:.6f} | "
                f"val_PSNR={val_psnr:.4f} | "
                f"lr={lr:.2e} | "
                f"time={elapsed:.1f}s",
                flush=True
            )

            writer.writerow([
                epoch, train_loss, val_loss,
                val_psnr, lr, elapsed
            ])

            f.flush()

            if val_psnr > best_psnr:

                best_psnr = val_psnr
                best_epoch = epoch
                stale_epochs = 0

                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "best_psnr": best_psnr,
                    "args": vars(args)
                }, out / "best.pt")

                print("Saved best checkpoint", flush=True)

            else:
                stale_epochs += 1

            if stale_epochs >= args.patience:
                print("Early stopping triggered")
                break

    print("TRAINING COMPLETED")
    print("Best epoch:", best_epoch)
    print("Best validation PSNR:", best_psnr)
    print("Total seconds:", time.perf_counter() - start)
    print("Checkpoint:", out / "best.pt")


if __name__ == "__main__":
    main()
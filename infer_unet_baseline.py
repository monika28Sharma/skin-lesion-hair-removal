import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from unet_baseline import UNetBaseline


@torch.no_grad()
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", required=True)

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    pairs_dir = Path(args.pairs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        args.ckpt,
        map_location=device,
        weights_only=True
    )

    if Path(checkpoint["args"]["pairs"]).resolve() != pairs_dir.resolve():
        raise RuntimeError("Checkpoint and dataset fold mismatch")

    model = UNetBaseline().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    df = pd.read_csv(pairs_dir / "index.csv")
    df = df[df["part"] == "test"].reset_index(drop=True)

    assert len(df) > 0, "No test images found"

    names = df["hairy"].map(lambda p: Path(p).name)
    assert names.is_unique, "Duplicate test filenames"

    print("Device:", device)
    print("Checkpoint:", args.ckpt)
    print("Best epoch:", checkpoint["epoch"])
    print("Test images:", len(df))

    start = time.perf_counter()

    for i, row in df.iterrows():

        src = Path(row["hairy"])

        if not src.exists():
            src = pairs_dir / src

        image = cv2.imread(str(src))

        if image is None:
            raise RuntimeError(f"Cannot read {src}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        assert image.shape == (256, 256, 3)

        x = torch.from_numpy(
            image.astype(np.float32) / 255.0
        ).permute(2, 0, 1).unsqueeze(0).to(device)

        pred = model(x)

        if not torch.isfinite(pred).all():
            raise RuntimeError("Non-finite prediction")

        pred = pred.squeeze(0).permute(1, 2, 0)
        pred = pred.cpu().numpy()

        pred = np.rint(
            np.clip(pred, 0, 1) * 255
        ).astype(np.uint8)

        pred = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR)

        saved = cv2.imwrite(
            str(out / src.name), pred
        )

        if not saved:
            raise RuntimeError(f"Cannot save {src.name}")

        print(f"[{i+1}/{len(df)}] {src.name}", flush=True)

    print("INFERENCE COMPLETED")
    print("Total images:", len(df))
    print("Total seconds:", time.perf_counter() - start)
    print("Output folder:", out)


if __name__ == "__main__":
    main()
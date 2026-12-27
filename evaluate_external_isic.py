import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from torch.utils.data import DataLoader

from common import load_rgb
from infer_hair import load_pipeline, run

from seg_experiments_revised import (
    ResidualAttentionUNet,
    HamDataset,
    IN_CH,
    evaluate,
    set_seed
)

OUT = Path("results/external_validation")
SEG = Path("results/seg_final")

MODES = ["dual6", "raw3", "hf3", "rawraw6"]

ap = argparse.ArgumentParser()
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--folds", type=int, nargs="+",
                default=list(range(5)))
args = ap.parse_args()

set_seed(42)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)

df = pd.read_csv(OUT / "isic_external_final.csv")

assert len(df) == 2008
assert df.image_id.is_unique

ids = df.image_id.tolist()

img_index = dict(
    zip(df.image_id, df.image_path)
)

mask_dirs = {
    str(Path(p).parent)
    for p in df.mask_path
}

assert len(mask_dirs) == 1

mask_dir = next(iter(mask_dirs))

for row in df.itertuples():

    expected = (
        Path(mask_dir)
        / (row.image_id + "_segmentation.png")
    )

    assert expected.resolve() == Path(
        row.mask_path
    ).resolve()

print("External images:", len(ids))

start = time.perf_counter()

for fold in args.folds:

    assert fold in range(5)

    print("\n" + "=" * 60)
    print("EXTERNAL EVALUATION - FOLD", fold)
    print("=" * 60)

    proc_dir = OUT / f"processed_fold{fold}"
    proc_dir.mkdir(parents=True, exist_ok=True)

    hair_ckpt = (
        Path("runs")
        / f"hair_fold{fold}_joint"
        / "best.pt"
    )

    assert hair_ckpt.is_file()

    # Stage 1 and Stage 2:
    # Frozen denoising and hair removal.

    hair_model = load_pipeline(
        str(hair_ckpt), device
    )

    for iid in tqdm(
        ids, desc=f"Hair removal fold {fold}"
    ):

        dst = proc_dir / (iid + ".png")

        img = load_rgb(img_index[iid])

        pred = run(
            hair_model, img, device
        )

        assert pred.shape == (256, 256, 3)
        assert pred.dtype == np.uint8

        ok = cv2.imwrite(
            str(dst),
            cv2.cvtColor(
                pred, cv2.COLOR_RGB2BGR
            )
        )

        assert ok, str(dst)

    available = {
        p.stem for p in proc_dir.glob("*.png")
    }

    assert available == set(ids)

    del hair_model

    if device == "cuda":
        torch.cuda.empty_cache()

    # Stage 3:
    # Frozen segmentation models.

    for mode in MODES:

        tag = (
            f"{mode}_aug1_bn1_att1_"
            f"compound_seed42_fold{fold}"
        )

        ckpt = SEG / (tag + ".pth")

        assert ckpt.is_file(), str(ckpt)

        model = ResidualAttentionUNet(
            in_ch=IN_CH[mode],
            bn=True,
            attention=True,
            res=True
        ).to(device)

        state = torch.load(
            ckpt,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(
            state, strict=True
        )

        model.eval()

        dataset = HamDataset(
            ids=ids,
            img_index=img_index,
            proc_dir=str(proc_dir),
            mask_dir=mask_dir,
            mode=mode,
            size=256,
            augment=False
        )

        loader = DataLoader(
            dataset,
            batch_size=args.batch,
            shuffle=False,
            num_workers=0,
            drop_last=False
        )

        t0 = time.perf_counter()

        metrics = evaluate(
            model, loader, device
        )

        result = pd.DataFrame({
            "image_id": ids,
            "fold": fold,
            "mode": mode
        })

        for name, values in metrics.items():

            assert len(values) == len(ids)
            assert np.isfinite(values).all()

            result[name] = values

        path = OUT / (
            f"external_{mode}_fold{fold}"
            "_per_image.csv"
        )

        result.to_csv(path, index=False)

        print(f"\nMode: {mode} | Fold: {fold}")

        for name, values in metrics.items():
            print(
                f"{name}: "
                f"{values.mean():.6f}"
            )

        print(
            "Evaluation seconds:",
            round(time.perf_counter() - t0, 2)
        )

        print("Saved:", path)

        del model, state, loader, dataset

        if device == "cuda":
            torch.cuda.empty_cache()

print("\nEXTERNAL INFERENCE COMPLETED")

print(
    "Total elapsed minutes:",
    round(
        (time.perf_counter() - start) / 60,
        2
    )
)
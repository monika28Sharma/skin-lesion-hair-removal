import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

OUT = Path("results/external_validation")
OUT.mkdir(parents=True, exist_ok=True)

IMG = Path(os.environ["ISIC_IMG"])
MASK = Path(os.environ["ISIC_MASK"])
HAM = Path(os.environ["HAM_IMG"])

images = {
    p.stem: p
    for p in IMG.glob("*.jpg")
}

masks = {
    p.stem.replace("_segmentation", ""): p
    for p in MASK.glob("*.png")
}

ham_ids = {
    p.stem
    for p in HAM.glob("*.jpg")
}

assert len(images) == 2594
assert len(masks) == 2594
assert len(ham_ids) == 10015
assert set(images) == set(masks)

overlap = pd.read_csv(
    OUT / "isic_overlap.csv"
)

excluded = set(overlap.isic_id)
excluded |= set(images) & ham_ids

assert excluded.issubset(images)
assert len(excluded) == 586

records = []
invalid = []

for iid in sorted(images):

    if iid in excluded:
        continue

    img = cv2.imread(str(images[iid]))

    mask = cv2.imread(
        str(masks[iid]),
        cv2.IMREAD_GRAYSCALE
    )

    reason = None

    if img is None:
        reason = "Unreadable image"

    elif mask is None:
        reason = "Unreadable mask"

    elif img.shape[:2] != mask.shape:
        reason = "Image-mask dimension mismatch"

    elif not np.isin(mask, [0, 255]).all():
        reason = "Non-binary reference mask"

    elif not np.any(mask > 127):
        reason = "Empty reference mask"

    elif np.all(mask > 127):
        reason = "Full foreground reference mask"

    if reason is not None:

        invalid.append({
            "image_id": iid,
            "reason": reason
        })

        continue

    records.append({
        "image_id": iid,
        "image_path": str(images[iid].resolve()),
        "mask_path": str(masks[iid].resolve()),
        "height": img.shape[0],
        "width": img.shape[1],
        "mask_fraction": float(
            (mask > 127).mean()
        )
    })

df = pd.DataFrame(records)

assert len(df) > 0
assert df.image_id.is_unique
assert not set(df.image_id) & excluded
assert not set(df.image_id) & ham_ids

assert (
    len(df) + len(invalid) + len(excluded)
    == len(images)
)

df.to_csv(
    OUT / "isic_external_manifest.csv",
    index=False
)

pd.DataFrame(
    invalid,
    columns=["image_id", "reason"]
).to_csv(
    OUT / "isic_invalid_pairs.csv",
    index=False
)

print("\nEXTERNAL DATASET PREPARATION")

print("Original images:", len(images))
print("Potential overlaps excluded:", len(excluded))
print("Remaining candidates:", len(images) - len(excluded))
print("Invalid image-mask pairs:", len(invalid))
print("Final eligible images:", len(df))
print("Unique image IDs:", df.image_id.nunique())

print("\nMask foreground fraction:")
print(df.mask_fraction.describe())

print("\nManifest saved:")
print(OUT / "isic_external_manifest.csv")
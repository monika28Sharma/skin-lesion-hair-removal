import os
import hashlib
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

OUT = Path("results/external_validation")
HAM = Path(os.environ["HAM_IMG"])

df = pd.read_csv(
    OUT / "isic_external_manifest.csv"
)

assert len(df) == 2008
assert df.image_id.is_unique


def hashes(path):
    path = Path(path)

    file_hash = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    img = cv2.imread(str(path))

    if img is None:
        raise RuntimeError(
            f"Unreadable image: {path}"
        )

    h = hashlib.sha256()
    h.update(str(img.shape).encode())
    h.update(img.tobytes())

    return file_hash, h.hexdigest()


file_index = {}
pixel_index = {}

ham_files = sorted(HAM.glob("*.jpg"))

assert len(ham_files) == 10015

for p in tqdm(
    ham_files, desc="Audit HAM10000"
):
    fh, ph = hashes(p)
    file_index[fh] = p.stem
    pixel_index[ph] = p.stem

excluded = []

for row in tqdm(
    df.itertuples(),
    total=len(df),
    desc="Audit external ISIC"
):
    fh, ph = hashes(row.image_path)

    if fh in file_index:
        excluded.append({
            "image_id": row.image_id,
            "match": file_index[fh],
            "reason": "Identical file SHA256"
        })

    elif ph in pixel_index:
        excluded.append({
            "image_id": row.image_id,
            "match": pixel_index[ph],
            "reason": "Identical decoded pixels"
        })

audit = pd.DataFrame(
    excluded,
    columns=["image_id", "match", "reason"]
)

audit.to_csv(
    OUT / "isic_exact_content_overlap.csv",
    index=False
)

final = df[
    ~df.image_id.isin(audit.image_id)
].copy()

assert final.image_id.is_unique
assert len(final) + len(audit) == len(df)

final.to_csv(
    OUT / "isic_external_final.csv",
    index=False
)

print("\nFINAL CONTENT AUDIT")
print("Candidates:", len(df))
print("Additional exact matches:", len(audit))
print("Final eligible images:", len(final))
print("Saved:", OUT / "isic_external_final.csv")
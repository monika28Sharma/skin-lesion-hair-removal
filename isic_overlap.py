"""Find ISIC 2018 Task 1 images that are also in HAM10000 (Section 4.1.2).

Step 1: exact ISIC image-ID match (both datasets use ISIC_xxxxxxx names).
Step 2: near-duplicate check with a 64-bit difference hash on 256 x 256 grey images,
        Hamming distance <= --max-dist (default 6) between any ISIC and any HAM10000 image.
Both lists are written; remove their union from the external test set and report the count.

Usage:
  python isic_overlap.py --isic ISIC2018_Task1-2_Test_Input --ham HAM10000_images --out isic_overlap.csv
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm


def dhash(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits((g[:, 1:] > g[:, :-1]).flatten())


def ids(folder):
    fs = glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png"))
    return {os.path.splitext(os.path.basename(f))[0]: f for f in fs}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--isic", required=True)
    ap.add_argument("--ham", required=True)
    ap.add_argument("--out", default="isic_overlap.csv")
    ap.add_argument("--max-dist", type=int, default=6)
    a = ap.parse_args()
    isic, ham = ids(a.isic), ids(a.ham)
    id_overlap = sorted(set(isic) & set(ham))
    hh = np.stack([dhash(f) for f in tqdm(ham.values(), desc="hash HAM10000")])
    ham_names = list(ham)
    rows = [{"isic_id": i, "match": i, "reason": "same ID", "hamming": 0} for i in id_overlap]
    for iid, f in tqdm(isic.items(), desc="hash ISIC"):
        if iid in id_overlap:
            continue
        d = np.unpackbits(hh ^ dhash(f)[None], axis=1).sum(1)
        j = int(d.argmin())
        if d[j] <= a.max_dist:
            rows.append({"isic_id": iid, "match": ham_names[j], "reason": "near duplicate", "hamming": int(d[j])})
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"{len(isic)} ISIC images; {len(id_overlap)} share an ID with HAM10000; "
          f"{len(rows) - len(id_overlap)} more are near duplicates. Remove {len(rows)}; "
          f"{len(isic) - len(rows)} remain. Check the near-duplicate pairs by eye.")

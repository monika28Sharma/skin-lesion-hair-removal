"""Build paired (synthetic-hairy, clean) data for one fold.

Clean references from the training lesions of fold k give the training and validation
pairs; clean references from the test lesions of fold k give the fixed test pairs.
Test pairs are generated once with a fixed seed and stored, so every method is scored
on identical inputs.

Usage:
  python build_pairs.py --images HAM10000_images --scores hair_scores.csv --fold 0 --out pairs/fold0
"""
import argparse, os, json
import numpy as np
import pandas as pd
from tqdm import tqdm
from common import load_rgb, save_rgb, save_mask
from make_folds import split_for_fold
from synth_hair import add_synthetic_hair

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
ap.add_argument("--scores", required=True, help="output of select_clean.py")
ap.add_argument("--fold", type=int, required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--variants-train", type=int, default=4, help="hairy variants per clean training image")
ap.add_argument("--variants-test", type=int, default=1)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

scores = pd.read_csv(a.scores)
parts = split_for_fold(scores, a.fold)
rows = []
for part, df in parts.items():
    df = df[df.clean]
    nvar = a.variants_test if part == "test" else a.variants_train
    rng = np.random.default_rng(a.seed + 1000 * a.fold + {"train": 0, "val": 1, "test": 2}[part])
    for iid in tqdm(df.image_id, desc=part):
        clean = load_rgb(os.path.join(a.images, iid + ".jpg"))
        cpath = os.path.join(a.out, part, "clean", iid + ".png")
        save_rgb(cpath, clean)
        for v in range(nvar):
            hairy, mask, prm = add_synthetic_hair(clean, rng)
            name = f"{iid}_v{v}.png"
            save_rgb(os.path.join(a.out, part, "hairy", name), hairy)
            save_mask(os.path.join(a.out, part, "mask", name), mask)
            rows.append({"part": part, "image_id": iid, "variant": v, "hairy": f"{part}/hairy/{name}",
                         "clean": f"{part}/clean/{iid}.png", "mask": f"{part}/mask/{name}", **prm})
idx = pd.DataFrame(rows)
idx.to_csv(os.path.join(a.out, "index.csv"), index=False)
summary = idx.groupby("part").agg(pairs=("hairy", "size"), clean_images=("image_id", "nunique"))
print(summary.to_string())
json.dump({"fold": a.fold, "seed": a.seed, **summary.to_dict()}, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
print("Hair-removal row of Table 3: train / val / test clean images and pairs as above.")

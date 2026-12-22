"""Score every HAM10000 image by Black Top-Hat hair fraction and list clean-reference candidates.

Clean references (Section 4.2.4) are images whose hair fraction is below --max-hair
(default 0.005 = 0.5% of pixels). Check a sample of the selected images by eye and
put the images you reject in --reject-list (one image_id per line); they are excluded.

Usage:
  python select_clean.py --images HAM10000_images --folds folds.csv --out hair_scores.csv
"""
import argparse, os
import pandas as pd
from tqdm import tqdm
from common import load_rgb, blackhat_hair_mask

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True, help="folder with <image_id>.jpg")
ap.add_argument("--folds", required=True)
ap.add_argument("--out", default="hair_scores.csv")
ap.add_argument("--max-hair", type=float, default=0.005)
ap.add_argument("--reject-list", help="text file of image_ids rejected on visual check")
a = ap.parse_args()

folds = pd.read_csv(a.folds)
rows = []
for iid in tqdm(folds.image_id):
    img = load_rgb(os.path.join(a.images, iid + ".jpg"))
    _, frac, rejected = blackhat_hair_mask(img)
    rows.append({"image_id": iid, "hair_fraction": frac, "mask_rejected": rejected})
s = folds.merge(pd.DataFrame(rows), on="image_id")
s["clean"] = (s.hair_fraction < a.max_hair) & (~s.mask_rejected)
if a.reject_list:
    bad = set(open(a.reject_list).read().split())
    s.loc[s.image_id.isin(bad), "clean"] = False
s.to_csv(a.out, index=False)
print(f"{s.clean.sum()} clean candidates out of {len(s)} (threshold {a.max_hair:.3%}).")
print(s[s.clean].groupby("fold").size().rename("clean per fold").to_string())
print("Report the threshold and the final count in Section 4.2.4 and Table 3.")

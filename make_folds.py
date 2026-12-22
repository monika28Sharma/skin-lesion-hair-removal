"""Five-fold split grouped by lesion and stratified by diagnosis (Section 4.1.1).

Reproduces the split used for segmentation so that the hair-removal network of
fold k is trained only on lesions that are in the training part of fold k.
If you already have your own fold file, pass it with --existing and it is only checked.

Usage:
  python make_folds.py --metadata HAM10000_metadata.csv --out folds.csv
Output columns: image_id, lesion_id, dx, fold, part  (part = train / val / test for that row's fold view is
NOT stored; use folds.lesions_for(fold, part) below).
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit


def make_folds(meta, n_folds=5, seed=42):
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    meta = meta.copy()
    meta["fold"] = -1
    for k, (_, te) in enumerate(sgkf.split(meta, meta["dx"], groups=meta["lesion_id"])):
        meta.loc[meta.index[te], "fold"] = k
    return meta


def split_for_fold(folds, k, val_frac=0.10, seed=42):
    """Return dict part -> DataFrame for fold k: test = fold k; val = 10% of remaining lesions."""
    test = folds[folds.fold == k]
    rest = folds[folds.fold != k]
    gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    tr_idx, va_idx = next(gss.split(rest, groups=rest["lesion_id"]))
    return {"train": rest.iloc[tr_idx], "val": rest.iloc[va_idx], "test": test}


def check(folds, n_folds):
    rows = []
    for k in range(n_folds):
        p = split_for_fold(folds, k)
        lesion_sets = {n: set(d.lesion_id) for n, d in p.items()}
        assert not (lesion_sets["train"] & lesion_sets["test"]), "lesion leak train/test"
        assert not (lesion_sets["val"] & lesion_sets["test"]), "lesion leak val/test"
        assert not (lesion_sets["train"] & lesion_sets["val"]), "lesion leak train/val"
        rows.append({"fold": k, **{f"{n}_images": len(d) for n, d in p.items()},
                     **{f"{n}_lesions": len(lesion_sets[n]) for n in p}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True, help="HAM10000_metadata.csv (image_id, lesion_id, dx)")
    ap.add_argument("--out", default="folds.csv")
    ap.add_argument("--existing", help="your own fold file with image_id, fold; only checked")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    meta = pd.read_csv(a.metadata)
    if a.existing:
        f = pd.read_csv(a.existing).merge(meta[["image_id", "lesion_id", "dx"]], on="image_id", how="left")
    else:
        f = make_folds(meta, a.n_folds, a.seed)
        f[["image_id", "lesion_id", "dx", "fold"]].to_csv(a.out, index=False)
        print("wrote", a.out)
    counts = check(f, a.n_folds)
    print(counts.to_string(index=False))
    print(f"\n{f.lesion_id.nunique()} lesions, {len(f)} images. Copy these counts into Table 3.")
    counts.to_csv(a.out.replace(".csv", "_counts.csv"), index=False)

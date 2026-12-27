import argparse
from pathlib import Path

import cv2
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True)
args = ap.parse_args()

ROOT = Path("results/natural_hair_evaluation")
ROOT.mkdir(parents=True, exist_ok=True)

ORIGINAL = ROOT / "original"
ORIGINAL.mkdir(exist_ok=True)

SEED = 42

scores = pd.read_csv("hair_scores.csv")
folds = pd.read_csv("folds.csv")

keys = ["image_id", "lesion_id", "dx", "fold"]

assert len(scores) == 10015
assert scores.image_id.is_unique
assert scores.lesion_id.nunique() == 7470

check = scores[keys].merge(
    folds[keys],
    on=keys,
    how="outer",
    indicator=True,
    validate="one_to_one"
)

assert check["_merge"].eq("both").all()

clean = scores["clean"].astype(str).str.lower()

assert set(clean) == {"true", "false"}

pool = scores[clean == "false"].copy()

selected = []

for fold in range(5):

    part = pool[pool["fold"] == fold].copy()

    # Randomly retain one candidate per lesion
    part = part.sample(
        frac=1, random_state=SEED + fold
    ).drop_duplicates("lesion_id").copy()

    # Score quartiles, not verified hair-density groups
    part["score_quartile"] = pd.qcut(
        part["hair_fraction"].rank(method="first"),
        q=4,
        labels=["Q1", "Q2", "Q3", "Q4"]
    )

    for q in ["Q1", "Q2", "Q3", "Q4"]:

        group = part[part["score_quartile"] == q]

        sample = group.sample(
            n=5,
            random_state=SEED + fold
        )

        selected.append(sample)

df = pd.concat(selected, ignore_index=True)

assert len(df) == 100
assert df.image_id.nunique() == 100
assert df.lesion_id.nunique() == 100

df = df.sample(
    frac=1, random_state=SEED
).reset_index(drop=True)

df.insert(0, "candidate_no", range(1, 101))

df["visual_hair"] = ""
df["visual_density"] = ""
df["notes"] = ""

index = {
    p.stem: p
    for p in Path(args.images).glob("*.jpg")
}

for _, row in df.iterrows():

    iid = row["image_id"]

    assert iid in index, f"Missing image: {iid}"

    image = cv2.imread(str(index[iid]))

    assert image is not None

    image = cv2.resize(
        image, (256, 256),
        interpolation=cv2.INTER_CUBIC
    )

    saved = cv2.imwrite(
        str(ORIGINAL / f"{iid}.png"),
        image
    )

    assert saved

df.to_csv(
    ROOT / "candidate_images.csv",
    index=False
)

# Contact sheets for blinded visual screening
for start in range(0, len(df), 20):

    subset = df.iloc[start:start + 20]

    fig, axes = plt.subplots(
        4, 5, figsize=(12, 10)
    )

    for ax, (_, row) in zip(
        axes.ravel(), subset.iterrows()
    ):

        iid = row["image_id"]

        image = cv2.imread(
            str(ORIGINAL / f"{iid}.png")
        )

        image = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        ax.imshow(image)

        ax.set_title(
            f"{row['candidate_no']}: {iid}",
            fontsize=9
        )

        ax.axis("off")

    fig.tight_layout()

    fig.savefig(
        ROOT / f"screening_{start // 20 + 1}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

print("\nCANDIDATE SELECTION COMPLETED")
print("Total images:", len(df))
print("Unique lesions:", df.lesion_id.nunique())

print("\nCandidates per fold:")
print(df.groupby("fold").size())

print("\nCandidates per score quartile:")
print(df.groupby(["fold", "score_quartile"],
                 observed=True).size())

print("\nOutput:", ROOT)
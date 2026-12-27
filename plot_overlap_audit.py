import os
from pathlib import Path

import cv2
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

OUT = Path("results/external_validation")
ISIC = Path(os.environ["ISIC_IMG"])
HAM = Path(os.environ["HAM_IMG"])

df = pd.read_csv(OUT / "isic_overlap.csv")

for distance, group in df.groupby("hamming"):

    sample = group.sample(
        n=min(5, len(group)),
        random_state=42
    )

    fig, axes = plt.subplots(
        len(sample), 2,
        figsize=(7, 3 * len(sample)),
        squeeze=False
    )

    for r, row in enumerate(sample.itertuples()):

        paths = [
            ISIC / (row.isic_id + ".jpg"),
            HAM / (row.match + ".jpg")
        ]

        titles = [
            f"ISIC: {row.isic_id}",
            f"HAM: {row.match}"
        ]

        for c, path in enumerate(paths):

            img = cv2.imread(str(path))

            if img is None:
                raise RuntimeError(str(path))

            img = cv2.cvtColor(
                img, cv2.COLOR_BGR2RGB
            )

            axes[r, c].imshow(img)
            axes[r, c].set_title(titles[c])
            axes[r, c].axis("off")

    fig.suptitle(
        f"Potential overlaps: Hamming distance {distance}"
    )

    fig.tight_layout()

    path = OUT / f"Overlap_Audit_Distance_{distance}.png"

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", path)
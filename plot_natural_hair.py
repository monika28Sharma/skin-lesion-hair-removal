from pathlib import Path
import cv2
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path("results/natural_hair_evaluation")
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

SEED = 42

df = pd.read_csv(ROOT / "selected_images.csv")

assert len(df) == 63
assert df.image_id.is_unique
assert df.lesion_id.is_unique

methods = [
    ("original", "Original"),
    ("dullrazor", "DullRazor"),
    ("soft_morphology", "Soft Color\nMorphology"),
    ("unet", "U-Net"),
    ("proposed", "Proposed")
]

density_order = ["low", "moderate", "high"]

# Verify image readability and dimensions
for iid in df.image_id:
    for folder, _ in methods:

        path = ROOT / folder / f"{iid}.png"
        img = cv2.imread(str(path))

        assert img is not None, str(path)
        assert img.shape == (256, 256, 3), str(path)

print("All 315 required images verified.")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


def make_figure(rows, filename, dpi=600):

    rows = rows.reset_index(drop=True)
    n = len(rows)

    fig, axes = plt.subplots(
        n, 5,
        figsize=(10, 1.95 * n + 0.5),
        squeeze=False
    )

    for r, row in rows.iterrows():

        iid = row.image_id

        for c, (folder, title) in enumerate(methods):

            path = ROOT / folder / f"{iid}.png"

            img = cv2.imread(str(path))
            img = cv2.cvtColor(
                img, cv2.COLOR_BGR2RGB
            )

            ax = axes[r, c]

            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

            if r == 0:
                ax.set_title(
                    title,
                    fontsize=11,
                    fontweight="bold",
                    pad=8
                )

            if c == 0:
                ax.set_ylabel(
                    f"{iid}\n"
                    f"{row.visual_density.capitalize()}"
                    f" | Fold {row.fold}",
                    fontsize=8,
                    rotation=90,
                    labelpad=8
                )

    fig.subplots_adjust(
        left=0.10,
        right=0.99,
        top=0.95,
        bottom=0.01,
        wspace=0.025,
        hspace=0.06
    )

    fig.savefig(
        OUT / f"{filename}.png",
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor="white"
    )

    fig.savefig(
        OUT / f"{filename}.pdf",
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.08,
        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", filename, flush=True)


# Main manuscript figure:
# Random selection of two images per density.
# Selection does not depend on method performance.

main_rows = []

for density in density_order:

    subset = df[
        df.visual_density == density
    ].sort_values("image_id")

    assert len(subset) >= 2

    chosen = subset.sample(
        n=2,
        random_state=SEED
    )

    main_rows.append(chosen)

main = pd.concat(
    main_rows,
    ignore_index=True
)

main.to_csv(
    OUT / "main_figure_selection.csv",
    index=False
)

make_figure(
    main,
    "Fig_Natural_Hair_Comparison",
    dpi=600
)

print("\nMAIN FIGURE SELECTION")

print(
    main[
        ["image_id", "fold", "visual_density"]
    ].to_string(index=False)
)

# Supplementary figures:
# Include every selected image.

df["density_order"] = df.visual_density.map({
    "low": 0,
    "moderate": 1,
    "high": 2
})

df = df.sort_values(
    ["density_order", "fold", "image_id"]
).reset_index(drop=True)

df["supplementary_sheet"] = (
    df.index // 7 + 1
)

df.to_csv(
    OUT / "supplementary_figure_index.csv",
    index=False
)

for sheet, rows in df.groupby(
    "supplementary_sheet"
):

    make_figure(
        rows,
        f"Supplementary_Natural_Hair_{sheet:02d}",
        dpi=300
    )

print("\nFIGURE GENERATION COMPLETED")
print("Main figure: 6 images")
print("Supplementary images:", len(df))
print("Supplementary sheets:", 9)
print("Output:", OUT)
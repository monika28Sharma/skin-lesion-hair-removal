from pathlib import Path
import shutil

import cv2
import numpy as np
import pandas as pd
import torch

from dullrazor import dullrazor
from unet_baseline import UNetBaseline

ROOT = Path("results/natural_hair_evaluation")

df = pd.read_csv(ROOT / "candidate_images.csv")

assert len(df) == 100
assert df.review_status.eq("author_reviewed").all()
assert df.image_id.is_unique
assert df.lesion_id.is_unique

df = df[df.visual_hair == "yes"].copy()

assert len(df) > 0
assert df.visual_density.isin(
    ["low", "moderate", "high"]
).all()

folds = pd.read_csv("folds.csv")

keys = ["image_id", "lesion_id", "dx", "fold"]

check = df[keys].merge(
    folds[keys],
    on=keys,
    how="left",
    indicator=True,
    validate="one_to_one"
)

assert check["_merge"].eq("both").all()

df.to_csv(ROOT / "selected_images.csv", index=False)

for name in [
    "proposed", "dullrazor",
    "unet", "soft_morphology"
]:
    (ROOT / name).mkdir(exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)
print("Selected images:", len(df))

records = []

with torch.inference_mode():

    for fold in range(5):

        part = df[df.fold == fold]

        if part.empty:
            continue

        checkpoint_path = Path(
            f"runs/unet_fold{fold}/best.pt"
        )

        assert checkpoint_path.is_file()

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )

        assert Path(
            checkpoint["args"]["pairs"]
        ).resolve() == Path(
            f"pairs/fold{fold}"
        ).resolve()

        model = UNetBaseline().to(device)

        model.load_state_dict(
            checkpoint["model"]
        )

        model.eval()

        print(
            f"\nFold {fold}: {len(part)} images",
            flush=True
        )

        for _, row in part.iterrows():

            iid = row.image_id
            name = iid + ".png"

            src = ROOT / "original" / name

            bgr = cv2.imread(str(src))

            assert bgr is not None
            assert bgr.shape == (256, 256, 3)

            rgb = cv2.cvtColor(
                bgr, cv2.COLOR_BGR2RGB
            )

            # Proposed CNN: existing fold-specific output
            proposed = Path(
                f"preds/seg_clean_fold{fold}"
            ) / name

            assert proposed.is_file()

            p = cv2.imread(str(proposed))

            assert p is not None
            assert p.shape == (256, 256, 3)

            shutil.copy2(
                proposed,
                ROOT / "proposed" / name
            )

            # DullRazor-style baseline
            dr = dullrazor(rgb)

            assert cv2.imwrite(
                str(ROOT / "dullrazor" / name),
                cv2.cvtColor(
                    dr, cv2.COLOR_RGB2BGR
                )
            )

            # U-Net baseline
            x = torch.from_numpy(
                rgb.astype(np.float32) / 255.0
            ).permute(2, 0, 1).unsqueeze(0)

            x = x.to(device)

            pred = model(x)

            assert torch.isfinite(pred).all()

            pred = pred.squeeze(0).permute(
                1, 2, 0
            ).cpu().numpy()

            pred = np.rint(
                np.clip(pred, 0, 1) * 255
            ).astype(np.uint8)

            assert cv2.imwrite(
                str(ROOT / "unet" / name),
                cv2.cvtColor(
                    pred, cv2.COLOR_RGB2BGR
                )
            )

            records.append({
                "part": "test",
                "image_id": iid,
                "fold": fold,
                "hairy": str(src.resolve())
            })

            print(
                f"Completed: {iid}",
                flush=True
            )

        del model, checkpoint

        if device.type == "cuda":
            torch.cuda.empty_cache()

# Index for existing Soft Color Morphology script
index = pd.DataFrame(records)

assert len(index) == len(df)
assert index.image_id.is_unique

index.to_csv(
    ROOT / "index.csv",
    index=False
)

expected = {
    iid + ".png"
    for iid in df.image_id
}

print("\nOUTPUT VERIFICATION")

for method in ["proposed", "dullrazor", "unet"]:

    actual = {
        p.name
        for p in (ROOT / method).glob("*.png")
    }

    assert actual == expected, (
        f"Output mismatch: {method}"
    )

    print(method, ":", len(actual))

print("\nINFERENCE COMPLETED SUCCESSFULLY")
print("Selected images:", len(df))
print("Unique lesions:", df.lesion_id.nunique())
print("Output:", ROOT)
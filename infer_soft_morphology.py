
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from skimage import io, img_as_ubyte

ROOT = Path(__file__).resolve().parent

sys.path.insert(
    0, str(ROOT / "baselines" / "soft_morphology")
)

from hair_removal import (
    remove_and_inpaint,
    bank_of_structuring_elements,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--pairs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    pairs_dir = Path(args.pairs)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(pairs_dir / "index.csv")
    df = df[df["part"] == "test"].reset_index(drop=True)

    if args.limit is not None:
        df = df.head(args.limit)

    assert len(df) > 0, "No test images found"

    names = df["hairy"].map(lambda x: Path(x).name)
    assert names.is_unique, "Duplicate output filenames"

    tophats_se = bank_of_structuring_elements(
        side_enclosing_square_in_px=9,
        num_orientations=8,
    )

    inpainting_se = np.ones(
        (5, 5), dtype="float32"
    )

    records = []

    print("Method: Soft Color Morphology")
    print("Test images:", len(df))
    print("Output:", out_dir)

    start_total = time.perf_counter()

    for i, row in df.iterrows():

        src = Path(row["hairy"])

        if not src.is_file():
            src = pairs_dir / src

        if not src.is_file():
            raise FileNotFoundError(src)

        dst = out_dir / src.name

        image = io.imread(str(src))

        assert image.shape == (256, 256, 3), (
            f"Unexpected input shape: {image.shape}"
        )

        start = time.perf_counter()

        output, steps = remove_and_inpaint(
            image,
            tophats_se=tophats_se,
            inpainting_se=inpainting_se,
        )

        elapsed = time.perf_counter() - start

        assert output.shape == image.shape
        assert np.isfinite(output).all(), (
            f"Nonfinite output: {src.name}"
        )

        output = img_as_ubyte(
            np.clip(output, 0.0, 1.0)
        )

        io.imsave(
            str(dst),
            output,
            check_contrast=False,
        )

        records.append({
            "image": src.name,
            "seconds": elapsed,
        })

        print(
            f"[{i + 1}/{len(df)}] "
            f"{src.name} | {elapsed:.3f} sec",
            flush=True,
        )

        del steps

    timing = pd.DataFrame(records)

    timing.to_csv(
        out_dir / "timing.csv",
        index=False,
    )

    print("\nINFERENCE COMPLETED")
    print("Images processed:", len(timing))
    print("Mean seconds/image:", timing["seconds"].mean())
    print("SD seconds/image:", timing["seconds"].std())
    print("Total seconds:", time.perf_counter() - start_total)


if __name__ == "__main__":
    main()

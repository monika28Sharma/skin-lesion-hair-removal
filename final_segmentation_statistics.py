from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path("results")
OUT = ROOT / "final_segmentation_statistics"
OUT.mkdir(parents=True, exist_ok=True)

METRICS = [
    "dice", "iou", "precision",
    "recall", "specificity", "accuracy"
]

N_BOOT = 10000
SEED = 42

CONFIGS = {
    "dual6_aug1": (
        "seg_final",
        "dual6_aug1_bn1_att1_compound_seed42"
    ),
    "dual6_aug0": (
        "seg_final",
        "dual6_aug0_bn1_att1_compound_seed42"
    ),
    "raw3": (
        "seg_final",
        "raw3_aug1_bn1_att1_compound_seed42"
    ),
    "hf3": (
        "seg_final",
        "hf3_aug1_bn1_att1_compound_seed42"
    ),
    "rawraw6": (
        "seg_final",
        "rawraw6_aug1_bn1_att1_compound_seed42"
    ),
    "plain_unet": (
        "architecture_plain",
        "raw3_aug1_bn1_att0_res0_compound_seed42"
    ),
    "attention_unet": (
        "architecture_attention",
        "raw3_aug1_bn1_att1_res0_compound_seed42"
    ),
    "residual_unet": (
        "architecture_residual",
        "raw3_aug1_bn1_att0_compound_seed42"
    )
}

folds = pd.read_csv("folds.csv")

assert len(folds) == 10015
assert folds.image_id.nunique() == 10015
assert folds.lesion_id.nunique() == 7470
assert folds.groupby("lesion_id").fold.nunique().max() == 1


def validate_metrics(d):
    values = d[METRICS].to_numpy()
    assert np.isfinite(values).all()
    assert ((values >= 0) & (values <= 1)).all()


# --------------------------------------------------
# 1. Load and validate internal results
# --------------------------------------------------

internal = []

for name, (folder, prefix) in CONFIGS.items():
    parts = []

    for k in range(5):
        path = ROOT / folder / f"{prefix}_fold{k}_per_image.csv"

        assert path.exists(), f"Missing file: {path}"

        d = pd.read_csv(path)
        expected = folds.loc[folds.fold == k]

        assert len(d) == len(expected)
        assert d.image_id.is_unique
        assert (d.fold == k).all()
        assert set(d.image_id) == set(expected.image_id)

        check = d.merge(
            expected[["image_id", "lesion_id", "fold"]],
            on="image_id",
            suffixes=("", "_expected"),
            validate="one_to_one"
        )

        assert (
            check.lesion_id == check.lesion_id_expected
        ).all()

        assert (
            check.fold == check.fold_expected
        ).all()

        validate_metrics(d)

        d["configuration"] = name
        parts.append(d)

    d = pd.concat(parts, ignore_index=True)

    assert len(d) == 10015
    assert d.image_id.is_unique

    internal.append(d)

    print("Verified:", name, len(d))

internal = pd.concat(internal, ignore_index=True)

assert len(internal) == 80120

internal.to_csv(
    OUT / "internal_all_per_image.csv",
    index=False
)


# --------------------------------------------------
# 2. Load and validate external results
# --------------------------------------------------

external = []

manifest = pd.read_csv(
    ROOT / "external_validation/isic_external_final.csv"
)

expected_ids = set(manifest.image_id)

assert len(manifest) == 2008
assert len(expected_ids) == 2008

for mode in ["dual6", "raw3", "hf3", "rawraw6"]:
    for k in range(5):
        path = (
            ROOT / "external_validation"
            / f"external_{mode}_fold{k}_per_image.csv"
        )

        assert path.exists(), f"Missing file: {path}"

        d = pd.read_csv(path)

        assert len(d) == 2008
        assert d.image_id.is_unique
        assert set(d.image_id) == expected_ids
        assert (d.fold == k).all()
        assert (d["mode"] == mode).all()

        validate_metrics(d)

        d["configuration"] = mode
        external.append(d)

external = pd.concat(external, ignore_index=True)

assert len(external) == 40160

assert not external.duplicated(
    ["configuration", "fold", "image_id"]
).any()

external.to_csv(
    OUT / "external_all_per_image.csv",
    index=False
)

print("\nAll internal and external files verified.")
print("Internal records:", len(internal))
print("External records:", len(external))


# --------------------------------------------------
# 3. Summary statistics
# --------------------------------------------------

def summarize(d, filename):
    foldwise = (
        d.groupby(["configuration", "fold"])[METRICS]
        .mean()
        .reset_index()
    )

    rows = []

    for name, g in d.groupby("configuration"):
        f = foldwise[foldwise.configuration == name]

        for metric in METRICS:
            rows.append({
                "configuration": name,
                "metric": metric,
                "n_images": g.image_id.nunique(),
                "n_models": len(f),
                "pooled_mean": g[metric].mean(),
                "per_record_sd": g[metric].std(ddof=1),
                "fold_mean": f[metric].mean(),
                "fold_sd": f[metric].std(ddof=1)
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        OUT / f"{filename}_summary.csv",
        index=False
    )

    foldwise.to_csv(
        OUT / f"{filename}_foldwise.csv",
        index=False
    )

    return result


# --------------------------------------------------
# 4. Holm correction
# --------------------------------------------------

def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)

    adjusted = np.maximum.accumulate(
        p[order] * (len(p) - np.arange(len(p)))
    )

    result = np.empty(len(p))
    result[order] = np.minimum(adjusted, 1.0)

    return result


# --------------------------------------------------
# 5. Lesion-clustered bootstrap for HAM10000
# --------------------------------------------------

def clustered_ci(d):
    rng = np.random.default_rng(SEED)

    clusters = (
        d.groupby(["fold", "lesion_id"])["difference"]
        .agg(["sum", "count"])
        .reset_index()
    )

    numerator = np.zeros(N_BOOT)
    denominator = np.zeros(N_BOOT)

    for _, g in clusters.groupby("fold"):
        sums = g["sum"].to_numpy()
        counts = g["count"].to_numpy()

        n = len(g)

        for start in range(0, N_BOOT, 100):
            end = min(start + 100, N_BOOT)

            idx = rng.integers(
                0, n, size=(end - start, n)
            )

            numerator[start:end] += sums[idx].sum(axis=1)
            denominator[start:end] += counts[idx].sum(axis=1)

    boot = numerator / denominator

    return np.percentile(boot, [2.5, 97.5])


def safe_wilcoxon(x):
    x = np.asarray(x)

    if np.all(x == 0):
        return 1.0

    return wilcoxon(
        x,
        alternative="two-sided"
    ).pvalue


# --------------------------------------------------
# 6. Internal paired comparisons
# --------------------------------------------------

def internal_tests(d, pairs, filename):
    rows = []

    for a, b in pairs:
        x = d[d.configuration == a]
        y = d[d.configuration == b]

        keys = ["image_id", "lesion_id", "fold"]

        paired = x[keys + METRICS].merge(
            y[keys + METRICS],
            on=keys,
            suffixes=("_a", "_b"),
            validate="one_to_one"
        )

        assert len(paired) == len(x) == len(y)

        for metric in METRICS:
            paired["difference"] = (
                paired[f"{metric}_a"]
                - paired[f"{metric}_b"]
            )

            lesion_diff = (
                paired.groupby("lesion_id")["difference"]
                .mean()
                .to_numpy()
            )

            lo, hi = clustered_ci(paired)

            rows.append({
                "comparison": f"{a} minus {b}",
                "metric": metric,
                "n_images": len(paired),
                "n_lesions": len(lesion_diff),
                "mean_difference": paired.difference.mean(),
                "ci_lower": lo,
                "ci_upper": hi,
                "wilcoxon_p": safe_wilcoxon(lesion_diff),
                "lesion_win_percent":
                    100 * np.mean(lesion_diff > 0)
            })

        print("Completed comparison:", a, "vs", b)

    result = pd.DataFrame(rows)

    result["holm_p"] = holm_adjust(
        result.wilcoxon_p
    )

    result.to_csv(
        OUT / f"{filename}_tests.csv",
        index=False
    )

    return result


# --------------------------------------------------
# 7. External paired comparisons
# --------------------------------------------------

def external_tests(d):
    # Average repeated model evaluations per image.
    averaged = (
        d.groupby(["configuration", "image_id"])[METRICS]
        .mean()
        .reset_index()
    )

    averaged.to_csv(
        OUT / "external_image_averaged_metrics.csv",
        index=False
    )

    rows = []

    for a, b in combinations(
        ["dual6", "raw3", "hf3", "rawraw6"], 2
    ):
        x = averaged[averaged.configuration == a]
        y = averaged[averaged.configuration == b]

        paired = x.merge(
            y,
            on="image_id",
            suffixes=("_a", "_b"),
            validate="one_to_one"
        )

        assert len(paired) == 2008

        for metric in METRICS:
            diff = (
                paired[f"{metric}_a"]
                - paired[f"{metric}_b"]
            ).to_numpy()

            rng = np.random.default_rng(SEED)
            boot = np.empty(N_BOOT)

            for start in range(0, N_BOOT, 100):
                end = min(start + 100, N_BOOT)

                idx = rng.integers(
                    0,
                    len(diff),
                    size=(end - start, len(diff))
                )

                boot[start:end] = diff[idx].mean(axis=1)

            lo, hi = np.percentile(boot, [2.5, 97.5])

            rows.append({
                "comparison": f"{a} minus {b}",
                "metric": metric,
                "n_images": len(diff),
                "mean_difference": diff.mean(),
                "ci_lower": lo,
                "ci_upper": hi,
                "wilcoxon_p": safe_wilcoxon(diff),
                "image_win_percent":
                    100 * np.mean(diff > 0)
            })

        print("External comparison:", a, "vs", b)

    result = pd.DataFrame(rows)

    result["holm_p"] = holm_adjust(
        result.wilcoxon_p
    )

    result.to_csv(
        OUT / "external_paired_tests.csv",
        index=False
    )

    return result


# --------------------------------------------------
# 8. Define experimental comparisons
# --------------------------------------------------

architecture_names = [
    "plain_unet",
    "attention_unet",
    "residual_unet",
    "raw3"
]

architecture_pairs = list(
    combinations(architecture_names, 2)
)

augmentation_pairs = [
    ("dual6_aug1", "dual6_aug0")
]


# --------------------------------------------------
# 9. Execute all analyses
# --------------------------------------------------

internal_summary = summarize(
    internal, "internal"
)

external_summary = summarize(
    external, "external"
)

augmentation = internal_tests(
    internal,
    augmentation_pairs,
    "augmentation"
)

architecture = internal_tests(
    internal,
    architecture_pairs,
    "architecture"
)

sensitivity = internal[
    internal.fold != 0
].copy()

summarize(
    sensitivity,
    "exclude_fold0"
)

internal_tests(
    sensitivity,
    augmentation_pairs,
    "augmentation_exclude_fold0"
)

internal_tests(
    sensitivity,
    architecture_pairs,
    "architecture_exclude_fold0"
)

external_stats = external_tests(external)


# --------------------------------------------------
# 10. Display manuscript results
# --------------------------------------------------

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

print("\n" + "=" * 70)
print("INTERNAL RESULTS - POOLED MEANS")
print("=" * 70)

print(
    internal_summary.pivot(
        index="configuration",
        columns="metric",
        values="pooled_mean"
    ).round(6).to_string()
)

print("\nINTERNAL FOLD-LEVEL STANDARD DEVIATIONS")

print(
    internal_summary.pivot(
        index="configuration",
        columns="metric",
        values="fold_sd"
    ).round(6).to_string()
)

print("\nAUGMENTATION PAIRED TESTS")

print(
    augmentation.to_string(index=False)
)

print("\nARCHITECTURE PAIRED TESTS - DICE")

print(
    architecture[
        architecture.metric == "dice"
    ].to_string(index=False)
)

print("\nEXTERNAL RESULTS - FIVE-MODEL MEANS")

print(
    external_summary.pivot(
        index="configuration",
        columns="metric",
        values="fold_mean"
    ).round(6).to_string()
)

print("\nEXTERNAL MODEL-LEVEL STANDARD DEVIATIONS")

print(
    external_summary.pivot(
        index="configuration",
        columns="metric",
        values="fold_sd"
    ).round(6).to_string()
)

print("\nEXTERNAL PAIRED TESTS - DICE")

print(
    external_stats[
        external_stats.metric == "dice"
    ].to_string(index=False)
)

print("\nFINAL STATISTICAL ANALYSIS COMPLETED")
print("Results saved in:", OUT.resolve())

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path("results/seg_final")
OUT = Path("results/segmentation_statistics")
OUT.mkdir(parents=True, exist_ok=True)

METRICS = [
    "dice", "iou", "precision",
    "recall", "specificity", "accuracy"
]

MODES = ["dual6", "raw3", "hf3", "rawraw6"]

N_BOOT = 10000
SEED = 42

# Load all segmentation results
files = sorted(ROOT.glob("*_per_image.csv"))
assert len(files) == 20, "Expected 20 result files"

df = pd.concat(
    [pd.read_csv(p) for p in files],
    ignore_index=True
)

assert len(df) == 40060
assert df.isna().sum().sum() == 0
assert not df.duplicated(["mode", "image_id"]).any()
assert set(df["mode"]) == set(MODES)
assert np.isfinite(df[METRICS].to_numpy()).all()
assert df[METRICS].ge(0).all().all()
assert df[METRICS].le(1).all().all()

# Verify against original lesion-level folds
folds = pd.read_csv("folds.csv")

assert len(folds) == 10015
assert folds.image_id.nunique() == 10015
assert folds.lesion_id.nunique() == 7470
assert folds.groupby("lesion_id").fold.nunique().max() == 1

keys = ["image_id", "lesion_id", "dx", "fold"]

for mode in MODES:
    part = df[df["mode"] == mode]

    assert len(part) == 10015
    assert part.image_id.nunique() == 10015
    assert part.lesion_id.nunique() == 7470

    check = part[keys].merge(
        folds[keys],
        on=keys,
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    assert check["_merge"].eq("both").all()

print("All image and lesion assignments verified.")


# Stratified lesion-cluster bootstrap
def cluster_ci(data, column):

    rng = np.random.default_rng(SEED)

    groups = data.groupby(
        ["fold", "lesion_id"]
    )[column].agg(["sum", "count"])

    strata = [
        g[["sum", "count"]].to_numpy()
        for _, g in groups.groupby(level=0)
    ]

    boot = np.empty(N_BOOT)

    for b in range(N_BOOT):
        total = 0.0
        count = 0

        for arr in strata:
            idx = rng.integers(
                0, len(arr), size=len(arr)
            )

            sampled = arr[idx]
            total += sampled[:, 0].sum()
            count += sampled[:, 1].sum()

        boot[b] = total / count

    return np.percentile(boot, [2.5, 97.5])


# Holm multiple-comparison correction
def holm(pvalues):

    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    n = len(pvalues)

    adjusted = np.empty(n)

    adjusted[order] = np.minimum(
        1.0,
        np.maximum.accumulate(
            (n - np.arange(n)) * pvalues[order]
        )
    )

    return adjusted


def analyse(data, name):

    summaries = []
    tests = []

    print("\nAnalysing:", name)
    print("Images:", data.image_id.nunique())
    print("Lesions:", data.lesion_id.nunique())

    # Descriptive statistics
    for mode in MODES:

        part = data[data["mode"] == mode]

        for metric in METRICS:

            lo, hi = cluster_ci(part, metric)

            summaries.append({
                "mode": mode,
                "metric": metric,
                "images": len(part),
                "lesions": part.lesion_id.nunique(),
                "mean": part[metric].mean(),
                "sd": part[metric].std(ddof=1),
                "ci95_lower": lo,
                "ci95_upper": hi
            })

    # Planned comparisons
    comparisons = [
        ("dual6", "raw3"),
        ("dual6", "hf3"),
        ("dual6", "rawraw6"),
        ("hf3", "raw3")
    ]

    for method_a, method_b in comparisons:

        a = data[data["mode"] == method_a]
        b = data[data["mode"] == method_b]

        paired = a.merge(
            b,
            on=keys,
            suffixes=("_a", "_b"),
            validate="one_to_one"
        )

        assert len(paired) == len(a) == len(b)

        for metric in METRICS:

            paired["difference"] = (
                paired[metric + "_a"]
                - paired[metric + "_b"]
            )

            lesion_diff = paired.groupby(
                ["fold", "lesion_id"]
            )["difference"].mean()

            lo, hi = cluster_ci(
                paired, "difference"
            )

            if np.all(lesion_diff.to_numpy() == 0):
                statistic, pvalue = 0.0, 1.0
            else:
                statistic, pvalue = wilcoxon(
                    lesion_diff.to_numpy(),
                    alternative="two-sided",
                    zero_method="wilcox"
                )

            tests.append({
                "method_a": method_a,
                "method_b": method_b,
                "metric": metric,
                "images": len(paired),
                "lesions": len(lesion_diff),
                "mean_difference": paired["difference"].mean(),
                "ci95_lower": lo,
                "ci95_upper": hi,
                "lesion_win_percent": (
                    100 * (lesion_diff > 0).mean()
                ),
                "lesion_tie_percent": (
                    100 * (lesion_diff == 0).mean()
                ),
                "wilcoxon_statistic": statistic,
                "p_raw": pvalue
            })

    summary = pd.DataFrame(summaries)
    results = pd.DataFrame(tests)

    results["p_holm"] = holm(results["p_raw"])
    results["significant"] = results["p_holm"] < 0.05

    summary.to_csv(
        OUT / f"{name}_summary.csv",
        index=False
    )

    results.to_csv(
        OUT / f"{name}_statistical_tests.csv",
        index=False
    )

    print("\nSUMMARY")
    print(summary.to_string(index=False))

    print("\nPAIRED STATISTICAL TESTS")
    print(results.to_string(index=False))


# Save fold-wise results
df.groupby(["mode", "fold"])[METRICS].mean().to_csv(
    OUT / "foldwise_summary.csv"
)

df.to_csv(
    OUT / "all_per_image_results.csv",
    index=False
)

# Primary analysis
analyse(df, "all_5folds")

# Sensitivity analysis
analyse(df[df["fold"] != 0].copy(), "exclude_fold0")

print("\nANALYSIS COMPLETED SUCCESSFULLY")
print("Results saved in:", OUT)
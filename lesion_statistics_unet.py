import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon

# Configuration
N_BOOT = 10000
SEED = 42

OUT = Path("results/hair_comparison_unet_lesion_statistics")
OUT.mkdir(parents=True, exist_ok=True)

METRICS = [
    "PSNR", "SSIM", "MS_SSIM",
    "MSE", "PSNR_hair", "MSE_hair"
]

METHODS = [
    "Proposed",
    "DullRazor",
    "SoftMorphology",
    "UNet",
    "Do-nothing (hairy input)"
]

# --------------------------------------------------
# 1. Load original fold-wise evaluation results
# --------------------------------------------------

frames = []

for k in range(5):
    path = Path(
        f"results/hair_comparison_unet_fold{k}/per_image.csv"
    )

    df = pd.read_csv(path)
    df["fold"] = k

    df["image_id"] = df["image"].str.extract(
        r"(ISIC_\d+)", expand=False
    )

    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# --------------------------------------------------
# 2. Load lesion metadata
# --------------------------------------------------

meta = pd.read_csv("folds.csv")

meta = meta[
    ["image_id", "lesion_id", "fold"]
].rename(columns={"fold": "metadata_fold"})

data = data.merge(
    meta,
    on="image_id",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# 3. Verify evaluation integrity
# --------------------------------------------------

assert len(data) == 2715
assert data["image_id"].nunique() == 543
assert data["lesion_id"].nunique() == 495
assert not data["lesion_id"].isna().any()
assert not data[METRICS].isna().any().any()
assert np.isfinite(data[METRICS]).all().all()

assert (
    data["fold"] == data["metadata_fold"]
).all()

assert not data.duplicated(
    ["method", "image_id"]
).any()

assert set(data["method"]) == set(METHODS)

assert (
    data.groupby("image_id")["method"].nunique() == 5
).all()

assert (
    data.groupby("lesion_id")["fold"].nunique() == 1
).all()

# Verify exact correspondence to test pair indices
for k in range(5):
    idx = pd.read_csv(f"pairs/fold{k}/index.csv")

    expected = set(
        idx.loc[idx["part"] == "test", "image_id"]
    )

    observed = set(
        data.loc[data["fold"] == k, "image_id"]
    )

    assert expected == observed, f"Fold {k} mismatch"

print("DATA VERIFICATION PASSED")
print("Evaluation records:", len(data))
print("Unique images:", data["image_id"].nunique())
print("Unique lesions:", data["lesion_id"].nunique())

data.to_csv(
    OUT / "per_image_with_lesion.csv",
    index=False
)

# --------------------------------------------------
# 4. Stratified lesion-cluster bootstrap
# --------------------------------------------------

def cluster_bootstrap(df, metric):

    rng = np.random.default_rng(SEED)

    total_sum = np.zeros(N_BOOT)
    total_count = np.zeros(N_BOOT)

    for _, fold_df in df.groupby("fold"):

        clusters = fold_df.groupby(
            "lesion_id"
        )[metric].agg(["sum", "count"])

        sums = clusters["sum"].to_numpy()
        counts = clusters["count"].to_numpy()

        n = len(clusters)

        samples = rng.integers(
            0, n, size=(N_BOOT, n)
        )

        total_sum += sums[samples].sum(axis=1)
        total_count += counts[samples].sum(axis=1)

    boot = total_sum / total_count

    return np.percentile(boot, [2.5, 97.5])

# --------------------------------------------------
# 5. Holm multiple-comparison correction
# --------------------------------------------------

def holm_adjust(pvalues):

    pvalues = np.asarray(pvalues, dtype=float)

    order = np.argsort(pvalues)
    ranked = pvalues[order]

    m = len(ranked)

    adjusted = np.maximum.accumulate(
        ranked * np.arange(m, 0, -1)
    )

    adjusted = np.minimum(adjusted, 1.0)

    result = np.empty(m)
    result[order] = adjusted

    return result

# --------------------------------------------------
# 6. Statistical analysis
# --------------------------------------------------

def analyse(df, label):

    summaries = []
    comparisons = []

    for method in METHODS:

        sub = df[df["method"] == method]

        for metric in METRICS:

            low, high = cluster_bootstrap(
                sub, metric
            )

            lesion_means = sub.groupby(
                "lesion_id"
            )[metric].mean()

            summaries.append({
                "analysis": label,
                "method": method,
                "metric": metric,
                "n_images": len(sub),
                "n_lesions": len(lesion_means),
                "image_mean": sub[metric].mean(),
                "image_sd": sub[metric].std(ddof=1),
                "lesion_mean": lesion_means.mean(),
                "lesion_sd": lesion_means.std(ddof=1),
                "cluster_ci_low": low,
                "cluster_ci_high": high
            })

    for baseline in METHODS[1:]:

        for metric in METRICS:

            paired = df.pivot(
                index=["fold", "lesion_id", "image_id"],
                columns="method",
                values=metric
            ).reset_index()

            # Positive differences favour Proposed.
            if metric in ["MSE", "MSE_hair"]:
                paired["difference"] = (
                    paired[baseline] - paired["Proposed"]
                )
            else:
                paired["difference"] = (
                    paired["Proposed"] - paired[baseline]
                )

            lesion_diff = paired.groupby(
                "lesion_id"
            )["difference"].mean()

            if np.all(lesion_diff.to_numpy() == 0):
                statistic, pvalue = 0.0, 1.0
            else:
                statistic, pvalue = wilcoxon(
                    lesion_diff.to_numpy(),
                    alternative="two-sided",
                    zero_method="wilcox"
                )

            low, high = cluster_bootstrap(
                paired, "difference"
            )

            comparisons.append({
                "analysis": label,
                "comparison": f"Proposed vs {baseline}",
                "metric": metric,
                "n_images": len(paired),
                "n_lesions": len(lesion_diff),
                "mean_image_improvement":
                    paired["difference"].mean(),
                "mean_lesion_improvement":
                    lesion_diff.mean(),
                "improvement_ci_low": low,
                "improvement_ci_high": high,
                "lesion_win_percent":
                    100 * (lesion_diff > 0).mean(),
                "wilcoxon_statistic": statistic,
                "p_raw": pvalue
            })

    summary = pd.DataFrame(summaries)
    tests = pd.DataFrame(comparisons)

    tests["p_holm"] = holm_adjust(tests["p_raw"])

    tests["significant_0.05"] = (
        tests["p_holm"] < 0.05
    )

    summary.to_csv(
        OUT / f"{label}_summary.csv",
        index=False
    )

    tests.to_csv(
        OUT / f"{label}_statistical_tests.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print(label.upper())
    print("=" * 70)

    print(
        summary[
            [
                "method", "metric",
                "n_images", "n_lesions",
                "image_mean", "image_sd",
                "cluster_ci_low", "cluster_ci_high"
            ]
        ].to_string(index=False)
    )

    print("\nPAIRED LESION-LEVEL STATISTICAL TESTS")

    print(
        tests[
            [
                "comparison", "metric",
                "mean_image_improvement",
                "improvement_ci_low",
                "improvement_ci_high",
                "lesion_win_percent",
                "p_raw", "p_holm"
            ]
        ].to_string(index=False)
    )

# --------------------------------------------------
# 7. Full five-fold analysis
# --------------------------------------------------

analyse(data, "all_5folds")

# --------------------------------------------------
# 8. Sensitivity analysis excluding exploratory Fold 0
# --------------------------------------------------

sensitivity = data[data["fold"] != 0].copy()

assert sensitivity["image_id"].nunique() == 431
assert sensitivity["lesion_id"].nunique() == 390

analyse(sensitivity, "exclude_fold0")

# --------------------------------------------------
# 9. Fold-wise performance
# --------------------------------------------------

fold_summary = data.groupby(
    ["fold", "method"]
)[METRICS].agg(["mean", "std"])

fold_summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in fold_summary.columns
]

fold_summary.reset_index().to_csv(
    OUT / "foldwise_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("ALL LESION-LEVEL STATISTICAL ANALYSES COMPLETED")
print("Results saved in:", OUT)
print("=" * 70)
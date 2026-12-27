from pathlib import Path
import pandas as pd

OUT = Path("results/clean_reference_analysis")
OUT.mkdir(parents=True, exist_ok=True)

folds = pd.read_csv("folds.csv")
scores = pd.read_csv("hair_scores.csv")

assert len(folds) == 10015
assert folds.image_id.is_unique
assert scores.image_id.is_unique
assert set(folds.image_id) == set(scores.image_id)

accepted = scores.loc[
    scores["clean"].astype(str).str.lower() == "true",
    ["image_id"]
]

assert len(accepted) == 543

clean = folds.merge(
    accepted,
    on="image_id",
    validate="one_to_one"
)

assert len(clean) == 543
assert clean.lesion_id.nunique() == 495

names = {
    "akiec": "Actinic keratoses",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions"
}

table = pd.DataFrame({
    "HAM10000_count": folds.dx.value_counts(),
    "Clean_reference_count": clean.dx.value_counts()
}).fillna(0).astype(int)

table["HAM10000_percent"] = (
    100 * table.HAM10000_count / len(folds)
)

table["Clean_reference_percent"] = (
    100 * table.Clean_reference_count / len(clean)
)

table["Selection_rate_percent"] = (
    100 * table.Clean_reference_count
    / table.HAM10000_count
)

table["Diagnosis"] = table.index.map(names)

table = table[[
    "Diagnosis",
    "HAM10000_count",
    "HAM10000_percent",
    "Clean_reference_count",
    "Clean_reference_percent",
    "Selection_rate_percent"
]]

table = table.round(2)

table.to_csv(
    OUT / "diagnosis_distribution.csv"
)

clean[["image_id", "lesion_id", "dx", "fold"]].to_csv(
    OUT / "verified_clean_reference_ids.csv",
    index=False
)

print("\nDIAGNOSIS DISTRIBUTION")
print(table.to_string())

print("\nTotal HAM10000 images:", len(folds))
print("Clean reference images:", len(clean))
print("Unique clean lesions:", clean.lesion_id.nunique())

print("\nClean references per fold:")
print(clean.groupby("fold").size().to_string())

print("\nResults saved in:", OUT.resolve())
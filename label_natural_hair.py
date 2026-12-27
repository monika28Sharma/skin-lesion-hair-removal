from pathlib import Path
import pandas as pd

ROOT = Path("results/natural_hair_evaluation")
path = ROOT / "candidate_images.csv"

df = pd.read_csv(path)

assert len(df) == 100
assert df.candidate_no.is_unique
assert set(df.candidate_no) == set(range(1, 101))

low = [
    1, 4, 7, 13,
    24, 25, 28, 30, 37, 39,
    41, 44, 49, 52, 55,
    64, 70, 76, 79,
    81, 84, 87, 93, 98
]

moderate = [
    5, 9, 10,
    22, 26, 34, 36, 38, 40,
    42, 43, 45, 46, 50, 53, 54, 59,
    61, 65, 78, 80,
    83, 88, 89, 90, 92, 95, 97, 99
]

high = [
    2, 11, 17, 18,
    31,
    48, 56,
    62, 71,
    100
]

no_hair = [
    3, 8, 12, 14, 15, 20,
    21, 23, 27, 29, 32, 33, 35,
    47, 51, 57, 58, 60,
    63, 66, 67, 68, 72, 74, 77,
    82, 85, 91, 94, 96
]

uncertain = [
    6, 16, 19,
    69, 73, 75,
    86
]

all_ids = low + moderate + high + no_hair + uncertain

assert len(all_ids) == 100
assert len(set(all_ids)) == 100
assert set(all_ids) == set(range(1, 101))

# Preserve original candidate records
backup = ROOT / "candidate_images_before_annotation.csv"

if not backup.exists():
    df.to_csv(backup, index=False)

df["visual_hair"] = ""
df["visual_density"] = ""
df["notes"] = "AI-assisted preliminary visual assessment"
df["review_status"] = "pending_author_review"

for density, ids in [
    ("low", low),
    ("moderate", moderate),
    ("high", high)
]:
    mask = df.candidate_no.isin(ids)
    df.loc[mask, "visual_hair"] = "yes"
    df.loc[mask, "visual_density"] = density

df.loc[
    df.candidate_no.isin(no_hair),
    "visual_hair"
] = "no"

df.loc[
    df.candidate_no.isin(uncertain),
    "visual_hair"
] = "uncertain"

df.loc[
    df.candidate_no.isin(uncertain),
    "notes"
] = "Ambiguous structures; manual review required"

df.to_csv(path, index=False)

selected = df[df.visual_hair == "yes"].copy()

selected.to_csv(
    ROOT / "provisional_selected_images.csv",
    index=False
)

print("\nPRELIMINARY ANNOTATION COMPLETED")

print("\nHair presence:")
print(df.visual_hair.value_counts())

print("\nHair density:")
print(selected.visual_density.value_counts())

print("\nHairy images per fold:")
print(selected.groupby("fold").size())

print("\nTotal candidates:", len(df))
print("Provisional hairy images:", len(selected))
print("Unique lesions:", selected.lesion_id.nunique())

print("\nAuthor review required before final selection.")
print("Output:", ROOT)
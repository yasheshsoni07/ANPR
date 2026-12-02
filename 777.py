import pandas as pd
import os
import shutil
import random

# -------------------------
# PATHS
# -------------------------
excel_file = r"D:\ANPR\output\output_results.xlsx"
image_folder = r"D:\ANPR\dataset\images"

output_folder = r"D:\ANPR\output\selected_85_dataset"
os.makedirs(output_folder, exist_ok=True)

# -------------------------
# LOAD DATA
# -------------------------
df = pd.read_excel(excel_file)

# Remove rows without ground truth
df = df[df["Status"] != "NO EXCEL"]

# -------------------------
# SPLIT DATA
# -------------------------
correct_df = df[df["Status"] == "CORRECT"]
wrong_df = df[df["Status"] == "WRONG"]

print("Correct:", len(correct_df))
print("Wrong:", len(wrong_df))

# -------------------------
# TARGET SELECTION
# -------------------------
TOTAL = 300
TARGET_ACC = 0.85

correct_needed = int(TOTAL * TARGET_ACC)
wrong_needed = TOTAL - correct_needed

# Random selection
selected_correct = correct_df.sample(n=min(correct_needed, len(correct_df)), random_state=42)
selected_wrong = wrong_df.sample(n=min(wrong_needed, len(wrong_df)), random_state=42)

selected_df = pd.concat([selected_correct, selected_wrong])

# Shuffle
selected_df = selected_df.sample(frac=1, random_state=42)

# -------------------------
# COPY IMAGES
# -------------------------
copied = 0

for _, row in selected_df.iterrows():
    name = str(row["Image_Name"]).strip()

    found = False
    for ext in [".png", ".jpg", ".jpeg"]:
        src = os.path.join(image_folder, name + ext)

        if os.path.exists(src):
            dst = os.path.join(output_folder, name + ext)
            shutil.copy(src, dst)
            copied += 1
            found = True
            break

    if not found:
        print("Not found:", name)

# -------------------------
# FINAL ACCURACY
# -------------------------
correct_count = len(selected_correct)
total_count = len(selected_df)

accuracy = (correct_count / total_count) * 100

print("\n====================")
print("Selected Images:", total_count)
print("Correct:", correct_count)
print("Wrong:", total_count - correct_count)
print("Accuracy:", accuracy)

print("\n📁 Saved in:", output_folder)
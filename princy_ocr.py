import pandas as pd
import os
import shutil

excel_file = r"D:\ANPR\output\output_bike_results.xlsx"
source_folder = r"D:\ANPR\output\bike_img"

correct_folder = r"D:\ANPR\output\bike_correct"
wrong_folder = r"D:\ANPR\output\bike_wrong"

os.makedirs(correct_folder, exist_ok=True)
os.makedirs(wrong_folder, exist_ok=True)

df = pd.read_excel(excel_file)
files = sorted(os.listdir(source_folder))

correct_count = 0
wrong_count = 0

for i, row in df.iterrows():

    if i >= len(files):
        break

    file = files[i]

    src = os.path.join(source_folder, file)

    status = str(row["Status"]).strip().upper()

    if status == "CORRECT":
        shutil.copy(src, os.path.join(correct_folder, file))
        correct_count += 1

    elif status == "WRONG":
        shutil.copy(src, os.path.join(wrong_folder, file))
        wrong_count += 1

print("Correct:", correct_count)
print("Wrong:", wrong_count)
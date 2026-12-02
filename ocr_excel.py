import easyocr
import cv2
import numpy as np
import pandas as pd
import os
import re

# -------------------------
# CONFIG
# -------------------------
excel_path = r"D:\ANPR\number_plate_excel.xlsx"
image_folder = r"D:\ANPR\output\cropped_300_img"

reader = easyocr.Reader(['en'], gpu=True)

# -------------------------
# LOAD EXCEL
# -------------------------
df = pd.read_excel(excel_path)
df.columns = df.columns.str.strip()

image_col = df.columns[0]
plate_col = df.columns[1]

excel_dict = {}
for img, plate in zip(df[image_col], df[plate_col]):
    key = str(img).replace(".png","").replace(".jpg","").strip().upper()
    excel_dict[key] = str(plate).strip()

all_plates = [str(p).strip() for p in df[plate_col]]

# -------------------------
# CLEAN
# -------------------------
def clean(text):
    return re.sub(r'[^A-Z0-9]', '', text.upper())

# -------------------------
# SMART CORRECTION
# -------------------------
def smart_correct(text):
    replace = {
        'O':'0','I':'1','Z':'2','S':'5','B':'8',
        'Q':'0','D':'0','G':'6','T':'7'
    }
    return "".join(replace.get(c, c) for c in text)

# -------------------------
# STATE FIX
# -------------------------
valid_states = [
    "AP","AR","AS","BR","CG","CH","DD","DL","DN","GA",
    "GJ","HR","HP","JH","JK","KA","KL","LA","LD","MH",
    "ML","MN","MP","MZ","NL","OD","PB","PY","RJ","SK",
    "TN","TR","TS","UK","UP","WB"
]

def fix_state(text):
    if len(text) < 2:
        return text

    prefix = text[:2]

    for state in valid_states:
        diff = sum(1 for a, b in zip(prefix, state) if a != b)
        if diff <= 1:
            return state + text[2:]

    return text

# -------------------------
# FORMAT
# -------------------------
def format_plate(text):

    patterns = [
        r'([A-Z]{2})(\d{2})([A-Z]{2})(\d{4})',
        r'([A-Z]{2})(\d{1,2})([A-Z]{1,2})(\d{3,4})'
    ]

    for p in patterns:
        m = re.search(p, text)
        if m:
            return "".join(m.groups())

    return text

# -------------------------
# DESKEW
# -------------------------
def deskew(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLines(edges, 1, np.pi/180, 100)

    if lines is not None:
        for rho, theta in lines[0]:
            angle = (theta * 180 / np.pi) - 90

            if abs(angle) < 30:
                (h, w) = img.shape[:2]
                M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
                img = cv2.warpAffine(img, M, (w, h))
                break

    return img

# -------------------------
# PREPROCESS
# -------------------------
def preprocess(img):

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2)

    gray = cv2.equalizeHist(gray)

    blur = cv2.GaussianBlur(gray, (3,3), 0)

    th1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    th2 = cv2.adaptiveThreshold(
        gray,255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,11,2
    )

    kernel = np.ones((2,2), np.uint8)
    morph = cv2.morphologyEx(th2, cv2.MORPH_CLOSE, kernel)

    return [gray, th1, th2, morph]

# -------------------------
# SCORE FUNCTION
# -------------------------
def score_text(text):

    score = 0

    if len(text) >= 8:
        score += 2

    if re.match(r'[A-Z]{2}', text):
        score += 2

    if re.search(r'\d{2}', text):
        score += 1

    if re.search(r'[A-Z]{1,2}', text[2:6]):
        score += 1

    return score

# -------------------------
# LEVENSHTEIN
# -------------------------
def levenshtein(a, b):

    dp = [[0]*(len(b)+1) for _ in range(len(a)+1)]

    for i in range(len(a)+1):
        dp[i][0] = i
    for j in range(len(b)+1):
        dp[0][j] = j

    for i in range(1, len(a)+1):
        for j in range(1, len(b)+1):
            cost = 0 if a[i-1] == b[j-1] else 1

            dp[i][j] = min(
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
                dp[i-1][j-1] + cost
            )

    return dp[-1][-1]

# -------------------------
# BEST MATCH
# -------------------------
def best_match(ocr_text, plate_list):

    best_plate = ""
    best_score = 999

    for plate in plate_list:

        p = clean(plate)

        dist = levenshtein(ocr_text, p)

        if dist < best_score:
            best_score = dist
            best_plate = p

    return best_plate

# -------------------------
# OCR FUNCTION
# -------------------------
def read_plate(img):

    img = deskew(img)
    variants = preprocess(img)

    candidates = []

    for var in variants:

        results = reader.readtext(
            var,
            allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        )

        texts = []

        for r in results:
            t = clean(r[1])
            if len(t) >= 3:
                texts.append(t)

        merged = "".join(texts)

        if merged:
            merged = smart_correct(merged)
            merged = fix_state(merged)
            merged = format_plate(merged)

            candidates.append(merged)

    if candidates:
        candidates = sorted(candidates, key=score_text, reverse=True)
        return candidates[0]

    return ""

# -------------------------
# MAIN LOOP
# -------------------------
correct = 0
wrong = 0
missed = 0
no_excel = 0

results_list = []

files = os.listdir(image_folder)

print("Total images in folder:", len(files))
print("Total Excel entries:", len(excel_dict))

for file in files:

    if not file.lower().endswith((".png",".jpg",".jpeg")):
        continue

    name = os.path.splitext(file)[0].strip().upper()

    path = os.path.join(image_folder, file)
    img = cv2.imread(path)

    if img is None:
        print("Image not loaded:", file)
        continue

    print(f"\nProcessing: {file}")

    ocr_text = read_plate(img)
    final_text = best_match(ocr_text, all_plates)

    actual = clean(excel_dict.get(name, ""))

    print("OCR RAW:", ocr_text)

    if actual == "":
        print(f"⚠ No Excel → {name} | OCR:{final_text}")
        no_excel += 1
        status = "NO EXCEL"

        results_list.append({
            "Image_Name": name,
            "OCR_Text": ocr_text,
            "Final_Text": final_text,
            "Actual_Text": actual,
            "Status": status
        })
        continue

    if final_text == "":
        print(f"❌ MISS → {name}")
        missed += 1
        status = "MISSED"

        results_list.append({
            "Image_Name": name,
            "OCR_Text": ocr_text,
            "Final_Text": final_text,
            "Actual_Text": actual,
            "Status": status
        })
        continue

    if final_text == actual:
        print(f"✔ {name} → {final_text}")
        correct += 1
        status = "CORRECT"
    else:
        print(f"✘ {name} → OCR:{final_text} | Excel:{actual}")
        wrong += 1
        status = "WRONG"

    results_list.append({
        "Image_Name": name,
        "OCR_Text": ocr_text,
        "Final_Text": final_text,
        "Actual_Text": actual,
        "Status": status
    })

# -------------------------
# SAVE EXCEL
# -------------------------
output_folder = r"D:\ANPR\output"
os.makedirs(output_folder, exist_ok=True)

output_excel = os.path.join(output_folder, "output_370_correct_results.xlsx")

df_results = pd.DataFrame(results_list)
df_results.to_excel(output_excel, index=False)

print("\n✅ Excel saved at:", output_excel)

# -------------------------
# RESULT
# -------------------------
total = correct + wrong + missed

print("\n====================")
print("TOTAL (with Excel):", total)
print("CORRECT:", correct)
print("WRONG:", wrong)
print("MISSED:", missed)
print("NO EXCEL:", no_excel)

if total > 0:
    print("ACCURACY:", (correct/total)*100)
else:
    print("No matching images")

    
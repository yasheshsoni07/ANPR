import os

import re

import cv2

import numpy as np

import pandas as pd

import easyocr

from collections import Counter





# ============================================================
# PATHS AND SETTINGS
# ============================================================

from pathlib import Path

BASE_DIR = Path(r"D:\ANPR\ANPR_VIDEO")
CROP_FOLDER = BASE_DIR / "output" / "crops"
OUTPUT_EXCEL = BASE_DIR / "output" / "vid3_ocr3.xlsx"

USE_GPU = True
UPSCALE_FACTOR = 3
ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# ============================================================
# EASY OCR
# ============================================================

print("=" * 70)
print("Loading EasyOCR...")
print("=" * 70)

try:
    reader = easyocr.Reader(["en"], gpu=USE_GPU)
    print(f"EasyOCR loaded. GPU requested: {USE_GPU}")
except Exception as exc:
    if not USE_GPU:
        raise
    print(f"GPU initialization failed ({exc}). Retrying on CPU...")
    reader = easyocr.Reader(["en"], gpu=False)

print()

# ============================================================

# VALID INDIAN STATE CODES

# ============================================================



VALID_STATES = {

    "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN",

    "GA", "GJ", "HR", "HP", "JH", "JK", "KA", "KL", "LA",

    "LD", "MH", "ML", "MN", "MP", "MZ", "NL", "OD", "PB",

    "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB"

}





# ============================================================

# CLEAN OCR TEXT

# IMPORTANT:

# This function DOES NOT convert 1 -> I or O -> 0.

# It only removes unwanted characters.

# ============================================================



def clean_text(text):



    text = str(text).upper()



    text = re.sub(

        r"[^A-Z0-9]",

        "",

        text

    )



    return text





# ============================================================

# POSITION-AWARE CORRECTION

#

# Typical Indian plate:

#

# GJ 01 MR 2335

# LL DD LL DDDD

#

# The important point:

# - Letter positions can convert digit-looking characters

# - Digit positions can convert letter-looking characters

#

# BUT:

# A real "1" in a digit position remains "1".

# ============================================================



def correct_by_position(text):
    """
    Correct characters by plausible plate positions, but do not blindly
    accept the first possible structure. Return the highest-ranked valid
    corrected candidate; otherwise return the cleaned original text.
    """
    text = clean_text(text)
    if len(text) < 8 or len(text) > 11:
        return text

    letter_corrections = {
        "0": "O", "1": "I", "2": "Z", "5": "S",
        "6": "G", "8": "B"
    }
    digit_corrections = {
        "O": "0", "I": "1", "Z": "2", "S": "5",
        "G": "6", "B": "8", "T": "7", "Q": "0", "D": "0"
    }

    # Resolve the state prefix using plausible OCR readings. In particular,
    # EasyOCR may read GJ as 6J, 61, or GI. Consider both I/J for a prefix 1,
    # but only accept a state code that matches the resulting character options.
    prefix_options = []
    for ch in text[:2]:
        options = {ch, letter_corrections.get(ch, ch)}
        if ch == "1":
            options.add("J")
        prefix_options.append(options)

    matching_states = [
        state for state in VALID_STATES
        if state[0] in prefix_options[0] and state[1] in prefix_options[1]
    ]
    if len(matching_states) == 1:
        prefix = matching_states[0]
    else:
        prefix = "".join(letter_corrections.get(ch, ch) for ch in text[:2])

    remainder = text[2:]
    candidates = []

    # Try all supported common plate structures.
    for district_len in (1, 2):
        for series_len in (1, 2, 3):
            final_len = len(text) - 2 - district_len - series_len
            if final_len not in (3, 4):
                continue

            district_raw = remainder[:district_len]
            series_raw = remainder[district_len:district_len + series_len]
            final_raw = remainder[district_len + series_len:]

            district = "".join(digit_corrections.get(c, c) for c in district_raw)
            series = "".join(letter_corrections.get(c, c) for c in series_raw)
            final_digits = "".join(digit_corrections.get(c, c) for c in final_raw)
            candidate = prefix + district + series + final_digits

            if validate_plate(candidate):
                candidates.append(candidate)

    if not candidates:
        return text

    # Prefer the common Indian format with a two-digit district and four
    # trailing digits when candidates are otherwise equally plausible.
    candidates = list(dict.fromkeys(candidates))

    def candidate_rank(candidate):
        match_count = sum(a == b for a, b in zip(candidate, text))
        match = re.match(r"^[A-Z]{2}(\d{1,2})([A-Z]{1,3})(\d{3,4})$", candidate)
        if match:
            district, series, final_digits = match.groups()
        else:
            district, series, final_digits = "", "", ""
        return (
            match_count,
            len(district) == 2,
            len(final_digits) == 4,
            len(series) in (2, 3),
        )

    candidates.sort(key=candidate_rank, reverse=True)
    return candidates[0]


# ============================================================

# STATE CODE FIX

#

# Only changes state prefix if there is exactly one

# plausible state code at Hamming distance <= 1.

# ============================================================



def fix_state_code(text):



    text = clean_text(text)



    if len(text) < 2:

        return text



    prefix = text[:2]



    # Already valid

    if prefix in VALID_STATES:

        return text



    possible = []



    for state in VALID_STATES:



        distance = sum(

            a != b

            for a, b in zip(

                prefix,

                state

            )

        )



        if distance <= 1:

            possible.append(state)



    # Only correct when unambiguous

    if len(possible) == 1:



        return (

            possible[0]

            + text[2:]

        )



    return text





# ============================================================

# PLATE VALIDATION

# ============================================================



def validate_plate(text):



    text = clean_text(text)



    if len(text) < 8 or len(text) > 11:

        return False



    if len(text) < 2:

        return False



    # State must be valid

    if text[:2] not in VALID_STATES:

        return False



    # --------------------------------------------------------

    # Indian plate patterns

    # --------------------------------------------------------



    patterns = [



        # GJ03MR2335

        r"^[A-Z]{2}\d{2}[A-Z]{1,3}\d{3,4}$",



        # GJ3MR2335

        r"^[A-Z]{2}\d{1}[A-Z]{1,3}\d{3,4}$"

    ]



    for pattern in patterns:



        if re.match(

            pattern,

            text

        ):



            return True



    return False





# ============================================================

# PLATE STRUCTURE SCORE

# ============================================================



def structure_score(text):



    text = clean_text(text)



    score = 0



    # Length

    if 8 <= len(text) <= 11:

        score += 3



    # Valid state

    if (

        len(text) >= 2

        and text[:2] in VALID_STATES

    ):

        score += 4



    # Starts with two letters

    if re.match(

        r"^[A-Z]{2}",

        text

    ):

        score += 2



    # Contains digits

    if re.search(

        r"\d",

        text

    ):

        score += 1



    # Ends with 3 or 4 digits

    if re.search(

        r"\d{3,4}$",

        text

    ):

        score += 3



    # Complete valid format

    if validate_plate(text):

        score += 5



    return score





# ============================================================

# UPSCALE

# ============================================================



def upscale(image):
    """Enlarge the crop using the configured scale factor."""
    scale = max(1, int(UPSCALE_FACTOR))
    if scale == 1:
        return image
    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )



def deskew(image):



    gray = cv2.cvtColor(

        image,

        cv2.COLOR_BGR2GRAY

    )



    edges = cv2.Canny(

        gray,

        50,

        150

    )



    lines = cv2.HoughLines(

        edges,

        1,

        np.pi / 180,

        80

    )



    if lines is None:

        return image



    angles = []



    for line in lines[:10]:



        rho, theta = line[0]



        angle = (

            theta * 180 / np.pi

        ) - 90



        if abs(angle) < 20:



            angles.append(angle)



    if not angles:

        return image



    angle = float(

        np.median(angles)

    )



    if abs(angle) < 1:

        return image



    h, w = image.shape[:2]



    matrix = cv2.getRotationMatrix2D(

        (w // 2, h // 2),

        angle,

        1

    )



    rotated = cv2.warpAffine(

        image,

        matrix,

        (w, h),

        flags=cv2.INTER_CUBIC,

        borderMode=cv2.BORDER_REPLICATE

    )



    return rotated





# ============================================================

# PREPROCESSING

# ============================================================



def generate_variants(image):



    image = upscale(image)



    gray = cv2.cvtColor(

        image,

        cv2.COLOR_BGR2GRAY

    )



    variants = []



    # --------------------------------------------------------

    # 1. GRAYSCALE

    # --------------------------------------------------------



    variants.append(

        ("GRAY", gray)

    )



    # --------------------------------------------------------

    # 2. CLAHE

    # --------------------------------------------------------



    clahe = cv2.createCLAHE(

        clipLimit=2.0,

        tileGridSize=(8, 8)

    )



    clahe_img = clahe.apply(

        gray

    )



    variants.append(

        ("CLAHE", clahe_img)

    )



    # --------------------------------------------------------

    # 3. SHARPEN

    # --------------------------------------------------------



    sharp_kernel = np.array([

        [0, -1, 0],

        [-1, 5, -1],

        [0, -1, 0]

    ])



    sharpened = cv2.filter2D(

        clahe_img,

        -1,

        sharp_kernel

    )



    variants.append(

        ("SHARP", sharpened)

    )



    # --------------------------------------------------------

    # 4. OTSU

    # --------------------------------------------------------



    blur = cv2.GaussianBlur(

        clahe_img,

        (3, 3),

        0

    )



    otsu = cv2.threshold(

        blur,

        0,

        255,

        cv2.THRESH_BINARY

        + cv2.THRESH_OTSU

    )[1]



    variants.append(

        ("OTSU", otsu)

    )



    # --------------------------------------------------------

    # 5. ADAPTIVE

    # --------------------------------------------------------



    adaptive = cv2.adaptiveThreshold(

        clahe_img,

        255,

        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,

        cv2.THRESH_BINARY,

        31,

        5

    )



    variants.append(

        ("ADAPTIVE", adaptive)

    )



    # --------------------------------------------------------

    # 6. MORPHOLOGY

    # --------------------------------------------------------



    kernel = np.ones(

        (2, 2),

        np.uint8

    )



    morph = cv2.morphologyEx(

        adaptive,

        cv2.MORPH_CLOSE,

        kernel

    )



    variants.append(

        ("MORPH", morph)

    )



    return variants





# ============================================================

# OCR ONE VARIANT

# ============================================================



def run_ocr(image):
    results = reader.readtext(
        image,
        allowlist=ALLOWLIST,
        detail=1,
        paragraph=False
    )

    if not results:
        return "", 0.0

    pieces = []
    for result in results:
        if len(result) < 3:
            continue

        bbox, text, confidence = result
        text = clean_text(text)
        if not text:
            continue

        # EasyOCR bounding boxes are ordered by position, not confidence.
        # Sort left-to-right to preserve number-plate reading order.
        try:
            x_center = float(np.mean([point[0] for point in bbox]))
            y_center = float(np.mean([point[1] for point in bbox]))
        except (TypeError, ValueError, IndexError):
            x_center, y_center = 0.0, 0.0

        pieces.append({
            "text": text,
            "confidence": float(confidence),
            "x": x_center,
            "y": y_center
        })

    if not pieces:
        return "", 0.0

    # Read multi-line plates row-by-row (top-to-bottom, then left-to-right).
    image_height = image.shape[0] if hasattr(image, "shape") else 0
    row_tolerance = max(10.0, image_height * 0.12)
    pieces.sort(key=lambda item: item["y"])

    rows = []
    for piece in pieces:
        if not rows or abs(piece["y"] - rows[-1]["mean_y"]) > row_tolerance:
            rows.append({"mean_y": piece["y"], "pieces": [piece]})
        else:
            rows[-1]["pieces"].append(piece)
            rows[-1]["mean_y"] = float(np.mean(
                [part["y"] for part in rows[-1]["pieces"]]
            ))

    ordered_pieces = []
    for row in rows:
        ordered_pieces.extend(sorted(row["pieces"], key=lambda item: item["x"]))

    merged_text = "".join(item["text"] for item in ordered_pieces)
    confidence = float(np.mean([item["confidence"] for item in ordered_pieces]))
    return merged_text, confidence


# ============================================================

# GENERATE CANDIDATES

# ============================================================



def generate_candidates(raw_text):



    raw_text = clean_text(

        raw_text

    )



    if not raw_text:

        return []



    candidates = []



    # --------------------------------------------------------

    # Candidate 1:

    # Raw OCR

    # --------------------------------------------------------



    candidates.append(

        raw_text

    )



    # --------------------------------------------------------

    # Candidate 2:

    # Position correction

    # --------------------------------------------------------



    corrected = correct_by_position(

        raw_text

    )



    if corrected not in candidates:



        candidates.append(

            corrected

        )



    # --------------------------------------------------------

    # Candidate 3:

    # State correction

    # --------------------------------------------------------



    state_fixed = fix_state_code(

        corrected

    )



    if state_fixed not in candidates:



        candidates.append(

            state_fixed

        )



    # --------------------------------------------------------

    # Candidate 4:

    # State correction on raw

    # --------------------------------------------------------



    state_raw = fix_state_code(

        raw_text

    )



    if state_raw not in candidates:



        candidates.append(

            state_raw

        )



    return candidates





# ============================================================

# PROCESS ONE IMAGE

# ============================================================



def process_image(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return {
            "raw": "",
            "plate": "",
            "confidence": 0.0,
            "votes": 0,
            "status": "IMAGE ERROR",
            "best_variant": "",
            "candidate_debug": "Image could not be read"
        }

    # Add a small white border to help OCR read characters near crop edges.
    image = cv2.copyMakeBorder(
        image, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )

    # Keep the original deskew + six preprocessing variants.
    image = deskew(image)
    variants = generate_variants(image)

    all_results = []
    for variant_name, variant in variants:
        raw_text, confidence = run_ocr(variant)
        if not raw_text:
            continue

        candidates = generate_candidates(raw_text)
        # A candidate may appear more than once in one variant due to
        # correction paths. Keep only its strongest record for that variant.
        per_variant = {}
        for candidate in candidates:
            candidate = clean_text(candidate)
            if not candidate:
                continue

            score = structure_score(candidate)
            record = {
                "variant": variant_name,
                "raw": raw_text,
                "candidate": candidate,
                "confidence": float(confidence),
                "score": int(score)
            }
            old = per_variant.get(candidate)
            if old is None or (record["score"], record["confidence"]) > (
                old["score"], old["confidence"]
            ):
                per_variant[candidate] = record

        all_results.extend(per_variant.values())

    if not all_results:
        return {
            "raw": "",
            "plate": "",
            "confidence": 0.0,
            "votes": 0,
            "status": "REJECTED",
            "best_variant": "",
            "candidate_debug": "No text detected in any preprocessing variant"
        }

    # Only structurally valid candidates can be accepted.
    valid_results = [r for r in all_results if validate_plate(r["candidate"])]

    # Count support by DISTINCT preprocessing variant, not repeated
    # correction paths. Confidence/structure break ties between candidates.
    candidate_groups = {}
    for record in valid_results:
        candidate_groups.setdefault(record["candidate"], {})
        variant = record["variant"]
        previous = candidate_groups[record["candidate"]].get(variant)
        if previous is None or (
            record["confidence"], record["score"]
        ) > (previous["confidence"], previous["score"]):
            candidate_groups[record["candidate"]][variant] = record

    debug_items = []
    for candidate, by_variant in candidate_groups.items():
        confidences = [r["confidence"] for r in by_variant.values()]
        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        best_record = max(
            by_variant.values(),
            key=lambda r: (r["confidence"], r["score"])
        )
        debug_items.append({
            "candidate": candidate,
            "votes": len(by_variant),
            "mean_confidence": mean_conf,
            "best_record": best_record
        })

    if debug_items:
        # Primary signal: agreement across distinct preprocessing variants.
        # Secondary signals: mean OCR confidence and plate-structure score.
        debug_items.sort(
            key=lambda item: (
                item["votes"],
                item["mean_confidence"],
                item["best_record"]["score"]
            ),
            reverse=True
        )
        winner = debug_items[0]
        best_record = winner["best_record"]
        candidate_debug = " | ".join(
            f'{item["candidate"]}:votes={item["votes"]},'
            f'conf={item["mean_confidence"]:.3f}'
            for item in debug_items[:10]
        )
        return {
            "raw": best_record["raw"],
            "plate": winner["candidate"],
            "confidence": round(winner["mean_confidence"], 4),
            "votes": winner["votes"],
            "status": "VALID PLATE",
            "best_variant": best_record["variant"],
            "candidate_debug": candidate_debug
        }

    # No valid format candidate: retain the best raw prediction for diagnosis,
    # but do not output it as an accepted plate.
    best = max(
        all_results,
        key=lambda r: (r["score"], r["confidence"])
    )
    candidate_debug = " | ".join(
        f'{r["variant"]}:{r["candidate"]}({r["confidence"]:.3f})'
        for r in sorted(
            all_results,
            key=lambda r: (r["score"], r["confidence"]),
            reverse=True
        )[:10]
    )
    return {
        "raw": best["raw"],
        "plate": "",
        "confidence": round(best["confidence"], 4),
        "votes": 0,
        "status": "REJECTED",
        "best_variant": best["variant"],
        "candidate_debug": candidate_debug
    }



def extract_track_id(filename):



    match = re.search(

        r"ID_(\d+)_",

        filename

    )



    if match:



        return int(

            match.group(1)

        )



    return -1





# ============================================================

# NORMALIZATION

#

# VERY IMPORTANT:

# NO character conversion here.

#

# 1 remains 1.

# I remains I.

# 0 remains 0.

# O remains O.

# ============================================================



def normalize_plate(text):



    if text is None:

        return ""



    text = str(text).upper()



    return re.sub(

        r"[^A-Z0-9]",

        "",

        text

    )





# ============================================================

# MAIN

# ============================================================



def main():



    os.makedirs(

        os.path.dirname(

            OUTPUT_EXCEL

        ),

        exist_ok=True

    )



    # --------------------------------------------------------

    # Find crops

    # --------------------------------------------------------



    if not CROP_FOLDER.exists():
        print(f"❌ Crop folder does not exist: {CROP_FOLDER}")
        return

    files = [

        f

        for f in os.listdir(

            CROP_FOLDER

        )

        if f.lower().endswith(

            (

                ".jpg",

                ".jpeg",

                ".png"

            )

        )

    ]



    if not files:



        print(

            "❌ No crop images found:"

        )



        print(

            CROP_FOLDER

        )



        return



    files.sort()



    print("=" * 70)

    print("             ANPR OCR V2 - MULTI-VIDEO REVIEW")

    print("=" * 70)



    print(

        f"Crop images: {len(files)}"

    )



    print()



    results = []



    # --------------------------------------------------------

    # Process images

    # --------------------------------------------------------



    for index, filename in enumerate(

        files,

        start=1

    ):



        print(

            f"[{index}/{len(files)}] "

            f"{filename}"

        )



        image_path = os.path.join(

            CROP_FOLDER,

            filename

        )



        track_id = extract_track_id(

            filename

        )



        result = process_image(

            image_path

        )



        normalized = normalize_plate(

            result["plate"]

        )



        row = {



            "Track_ID":

                track_id,



            "Image_Name":

                filename,



            "Raw_OCR":

                result["raw"],



            "OCR_Text":

                result["plate"],



            "OCR_Confidence":

                result["confidence"],



            "Votes":

                result["votes"],



            "Status":

                result["status"],



            "Normalized_Plate":

                normalized,
            "Best_Variant": result.get("best_variant", ""),
            "Candidate_Debug": result.get("candidate_debug", "")
        }



        results.append(row)



        print(

            f"   Raw OCR : "

            f"{result['raw']}"

        )



        print(

            f"   Final   : "

            f"{result['plate']}"

        )



        print(

            f"   Conf.   : "

            f"{result['confidence']}"

        )



        print(

            f"   Votes   : "

            f"{result['votes']}"

        )



        print(

            f"   Status  : "

            f"{result['status']}"

        )



        print()



    # ========================================================

    # DUPLICATE DETECTION

    # ========================================================



    plate_counts = Counter()



    for row in results:



        plate = row[

            "Normalized_Plate"

        ]



        if plate:



            plate_counts[

                plate

            ] += 1



    for row in results:



        plate = row[

            "Normalized_Plate"

        ]



        if not plate:



            row["Duplicate"] = ""



        elif plate_counts[plate] > 1:



            row["Duplicate"] = "YES"



        else:



            row["Duplicate"] = "NO"



    # ========================================================

    # SAVE EXCEL

    # ========================================================



    df = pd.DataFrame(

        results

    )



    df.to_excel(

        OUTPUT_EXCEL,

        index=False

    )



    # ========================================================

    # SUMMARY

    # ========================================================



    total = len(results)



    valid = sum(

        r["Status"] == "VALID PLATE"

        for r in results

    )



    rejected = sum(

        r["Status"] == "REJECTED"

        for r in results

    )



    print()

    print("=" * 70)

    print("                 COMPLETE")

    print("=" * 70)



    print(

        f"Total images : {total}"

    )



    print(

        f"Valid plates : {valid}"

    )



    print(

        f"Rejected     : {rejected}"

    )



    print()

    print(

        "Excel file:"

    )



    print(

        OUTPUT_EXCEL

    )



    print("=" * 70)





# ============================================================

# RUN

# ============================================================



if __name__ == "__main__":

    main()

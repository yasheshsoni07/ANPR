import os
import re
import cv2
import numpy as np
import pandas as pd
import easyocr
from collections import Counter


# ============================================================
# PATHS
# ============================================================

CROP_FOLDER = r"D:\ANPR\ANPR_VIDEO\output\crops"

OUTPUT_EXCEL = (
    r"D:\ANPR\ANPR_VIDEO\output\video_ocr_results_v1.xlsx"
)


# ============================================================
# EASY OCR
# ============================================================

print("=" * 70)
print("Loading EasyOCR...")
print("=" * 70)

reader = easyocr.Reader(
    ['en'],
    gpu=True
)

print("EasyOCR loaded with GPU.")
print()


# ============================================================
# ALLOWLIST
# ============================================================

ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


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

    text = clean_text(text)

    if len(text) < 4:
        return text

    chars = list(text)

    # --------------------------------------------------------
    # FIRST 2 CHARACTERS = STATE LETTERS
    # --------------------------------------------------------

    letter_corrections = {
        "0": "O",
        "1": "I",
        "2": "Z",
        "5": "S",
        "6": "G",
        "8": "B"
    }

    for i in range(min(2, len(chars))):

        if chars[i] in letter_corrections:
            chars[i] = letter_corrections[chars[i]]

    # --------------------------------------------------------
    # Try possible Indian plate structures
    #
    # LL + D + L + DDDD
    # LL + DD + L + DDDD
    # LL + DD + LL + DDDD
    # LL + DD + LLL + DDDD
    # etc.
    # --------------------------------------------------------

    possible_structures = []

    for district_len in [1, 2]:

        for series_len in [1, 2, 3]:

            final_digit_len = len(chars) - 2 - district_len - series_len

            if final_digit_len in [3, 4]:

                possible_structures.append(
                    (
                        district_len,
                        series_len,
                        final_digit_len
                    )
                )

    # --------------------------------------------------------
    # Try each structure
    # --------------------------------------------------------

    for district_len, series_len, final_digit_len in possible_structures:

        district_start = 2

        district_end = 2 + district_len

        series_start = district_end

        series_end = series_start + series_len

        final_start = series_end

        final_end = final_start + final_digit_len

        if final_end != len(chars):
            continue

        # ====================================================
        # DISTRICT NUMBER
        # ====================================================

        digit_corrections = {
            "O": "0",
            "I": "1",
            "Z": "2",
            "S": "5",
            "G": "6",
            "B": "8",
            "T": "7",
            "Q": "0",
            "D": "0"
        }

        for i in range(
            district_start,
            district_end
        ):

            if chars[i] in digit_corrections:

                chars[i] = digit_corrections[
                    chars[i]
                ]

        # ====================================================
        # SERIES LETTERS
        # ====================================================

        for i in range(
            series_start,
            series_end
        ):

            if chars[i] in letter_corrections:

                chars[i] = letter_corrections[
                    chars[i]
                ]

        # ====================================================
        # FINAL DIGITS
        # ====================================================

        for i in range(
            final_start,
            final_end
        ):

            if chars[i] in digit_corrections:

                chars[i] = digit_corrections[
                    chars[i]
                ]

        return "".join(chars)

    return "".join(chars)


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

    return cv2.resize(
        image,
        None,
        fx=4,
        fy=4,
        interpolation=cv2.INTER_CUBIC
    )


# ============================================================
# DESKEW
# ============================================================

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

        if len(text) < 2:
            continue

        pieces.append({
            "text": text,
            "confidence": float(
                confidence
            )
        })

    if not pieces:
        return "", 0.0

    # Highest confidence first
    pieces.sort(
        key=lambda x: x["confidence"],
        reverse=True
    )

    merged_text = "".join(
        item["text"]
        for item in pieces
    )

    confidence = np.mean([
        item["confidence"]
        for item in pieces
    ])

    return (
        merged_text,
        float(confidence)
    )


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

    image = cv2.imread(
        image_path
    )

    if image is None:

        return {
            "raw": "",
            "plate": "",
            "confidence": 0,
            "votes": 0,
            "status": "IMAGE ERROR"
        }

    # --------------------------------------------------------
    # Deskew
    # --------------------------------------------------------

    image = deskew(image)

    # --------------------------------------------------------
    # Generate preprocessing variants
    # --------------------------------------------------------

    variants = generate_variants(
        image
    )

    all_results = []

    # --------------------------------------------------------
    # OCR every variant
    # --------------------------------------------------------

    for variant_name, variant in variants:

        raw_text, confidence = run_ocr(
            variant
        )

        if not raw_text:
            continue

        candidates = generate_candidates(
            raw_text
        )

        for candidate in candidates:

            score = structure_score(
                candidate
            )

            all_results.append({

                "variant":
                    variant_name,

                "raw":
                    raw_text,

                "candidate":
                    candidate,

                "confidence":
                    confidence,

                "score":
                    score
            })

    # --------------------------------------------------------
    # Nothing detected
    # --------------------------------------------------------

    if not all_results:

        return {
            "raw": "",
            "plate": "",
            "confidence": 0,
            "votes": 0,
            "status": "REJECTED"
        }

    # --------------------------------------------------------
    # Only structurally valid plates
    # --------------------------------------------------------

    valid_results = [
        r
        for r in all_results
        if validate_plate(
            r["candidate"]
        )
    ]

    # --------------------------------------------------------
    # Vote
    # --------------------------------------------------------

    if valid_results:

        counter = Counter(
            r["candidate"]
            for r in valid_results
        )

        best_plate, votes = (
            counter.most_common(1)[0]
        )

        matching = [
            r
            for r in valid_results
            if r["candidate"]
            == best_plate
        ]

        best_result = max(
            matching,
            key=lambda x: (
                x["confidence"],
                x["score"]
            )
        )

        return {
            "raw":
                best_result["raw"],

            "plate":
                best_plate,

            "confidence":
                round(
                    best_result["confidence"],
                    4
                ),

            "votes":
                votes,

            "status":
                "VALID PLATE"
        }

    # --------------------------------------------------------
    # No valid plate
    # --------------------------------------------------------

    best = max(
        all_results,
        key=lambda x: (
            x["score"],
            x["confidence"]
        )
    )

    return {
        "raw":
            best["raw"],

        "plate":
            "",

        "confidence":
            round(
                best["confidence"],
                4
            ),

        "votes":
            0,

        "status":
            "REJECTED"
    }


# ============================================================
# GET TRACK ID
# ============================================================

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
    print("             ANPR OCR V3")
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
                normalized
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
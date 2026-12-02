from ultralytics import YOLO
import cv2
import os

# =========================================================
# CONFIGURATION
# =========================================================

import sys

# Your trained YOLO model
MODEL_PATH = r"D:\ANPR\ANPR_VIDEO\train\weights\best.pt"

# Input video (can be passed via CLI or default to night.mp4 / vid1.mp4)
if len(sys.argv) > 1:
    VIDEO_PATH = sys.argv[1]
else:
    VIDEO_PATH = r"D:\ANPR\ANPR_VIDEO\videos\10sec.mp4"

# Output folders
OUTPUT_FOLDER = r"D:\ANPR\ANPR_VIDEO\output"
CROP_FOLDER = os.path.join(OUTPUT_FOLDER, "crops")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(CROP_FOLDER, exist_ok=True)

# Output video
video_name = os.path.splitext(os.path.basename(VIDEO_PATH))[0]
OUTPUT_VIDEO = os.path.join(
    OUTPUT_FOLDER,
    f"processed_{video_name}.mp4"
)

# =========================================================
# LOAD MODEL
# =========================================================

print("Loading YOLO model...")

model = YOLO(MODEL_PATH)

print("✅ Model loaded successfully")

# =========================================================
# OPEN VIDEO
# =========================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    print("❌ Cannot open video:")
    print(VIDEO_PATH)
    exit()

# Video information
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Adaptive tracking parameters:
# For 4K / high-resolution videos, imgsz=1024 prevents downsampling thin license plate characters
is_high_res = max(width, height) >= 1920
TRACK_IMGSZ = 1024 if is_high_res else 640
TRACK_CONF = 0.35  # Robust threshold for night glare / low light tracking

print("\n==============================")
print("VIDEO INFORMATION")
print("==============================")
print("FPS:", fps)
print("Width:", width)
print("Height:", height)
print("Total Frames:", total_frames)
print(f"Tracking ImgSz: {TRACK_IMGSZ} (High-Res: {is_high_res})")
print(f"Tracking Conf : {TRACK_CONF}")

# =========================================================
# VIDEO WRITER
# =========================================================

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    fourcc,
    fps,
    (width, height)
)

# =========================================================
# BEST CROP STORAGE & TRACK HITS
# =========================================================

track_candidates = {}
track_hits = {}

# =========================================================
# FRAME COUNTER
# =========================================================

frame_number = 0

# =========================================================
# FUNCTION: CROP QUALITY
# =========================================================

def calculate_quality(crop, confidence):

    if crop is None or crop.size == 0:
        return -1

    # Convert to grayscale
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Sharpness using Laplacian variance
    sharpness = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    h, w = crop.shape[:2]

    if h == 0 or w == 0:
        return -1

    aspect_ratio = w / h

    # Prefer standard plate aspect ratio (wider than tall)
    if 2.0 <= aspect_ratio <= 5.5:
        aspect_score = 1.0
    elif 1.3 <= aspect_ratio < 2.0:
        aspect_score = 0.7
    else:
        aspect_score = 0.3

    sharpness_score = min(sharpness / 400.0, 1.0)
    confidence_score = float(confidence)
    area_score = min((w * h) / 16000.0, 1.0)

    # Balance score: penalizes headlight glare / one-sided shadows
    left_mean = float(gray[:, :w // 2].mean())
    right_mean = float(gray[:, w // 2:].mean())
    diff = abs(left_mean - right_mean)
    balance_score = max(0.0, 1.0 - (diff / 30.0))
    sat_penalty = min(float((gray > 230).mean()) * 4.0, 0.4)

    # Illumination score
    mean_brightness = float(gray.mean())
    if 55 <= mean_brightness <= 185:
        illum_score = 1.0
    elif 35 <= mean_brightness < 55 or 185 < mean_brightness <= 220:
        illum_score = 0.6
    else:
        illum_score = 0.2

    # FINAL QUALITY SCORE
    quality = (
        0.25 * sharpness_score +
        0.25 * confidence_score +
        0.20 * area_score +
        0.20 * balance_score +
        0.10 * illum_score
    ) - sat_penalty

    return quality


# =========================================================
# PROCESS VIDEO
# =========================================================

print("\n🚀 Starting video processing...\n")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_number += 1

    # =====================================================
    # YOLO + BYTETRACK
    # =====================================================

    results = model.track(
        frame,
        imgsz=TRACK_IMGSZ,
        device=0,
        half=True,
        conf=TRACK_CONF,
        tracker="bytetrack.yaml",
        persist=True,
        verbose=False
    )
    # =====================================================
    # PROCESS RESULTS
    # =====================================================

    for result in results:

        if result.boxes is None:
            continue

        if len(result.boxes) == 0:
            continue

        # -------------------------------------------------
        # BOUNDING BOXES
        # -------------------------------------------------

        boxes = result.boxes.xyxy.cpu().numpy()

        # -------------------------------------------------
        # CONFIDENCE
        # -------------------------------------------------

        confidences = result.boxes.conf.cpu().numpy()

        # -------------------------------------------------
        # TRACK IDs
        # -------------------------------------------------

        if result.boxes.id is not None:

            track_ids = (
                result.boxes.id
                .cpu()
                .numpy()
                .astype(int)
            )

        else:

            track_ids = [-1] * len(boxes)

        # =================================================
        # EACH DETECTION
        # =================================================

        for box, confidence, track_id in zip(
            boxes,
            confidences,
            track_ids
        ):

            # ------------------------------------------------
            # INVALID TRACK
            # ------------------------------------------------

            if track_id == -1:
                continue

            track_hits[track_id] = track_hits.get(track_id, 0) + 1

            # ------------------------------------------------
            # COORDINATES
            # ------------------------------------------------

            x1, y1, x2, y2 = map(int, box)

            # ------------------------------------------------
            # PADDING
            # Same as your old image code
            # ------------------------------------------------

            pad = 10

            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)

            x2 = min(frame.shape[1], x2 + pad)
            y2 = min(frame.shape[0], y2 + pad)

            # ------------------------------------------------
            # CROP PLATE
            # ------------------------------------------------

            plate = frame[y1:y2, x1:x2]

            if plate.size == 0:
                continue

            # =================================================
            # CALCULATE QUALITY
            # =================================================

            quality = calculate_quality(
                plate,
                confidence
            )

            # =================================================
            # CANDIDATE STORAGE FOR THIS TRACK
            # =================================================

            cand_entry = {
                "score": quality,
                "frame": frame_number,
                "image": plate.copy(),
                "confidence": float(confidence)
            }

            if track_id not in track_candidates:
                track_candidates[track_id] = [cand_entry]
            else:
                track_candidates[track_id].append(cand_entry)

            # =================================================
            # DRAW BOUNDING BOX
            # =================================================

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # =================================================
            # DISPLAY ID
            # =================================================

            label = (
                f"Plate ID: {track_id} "
                f"Conf: {confidence:.2f}"
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # =====================================================
    # DISPLAY FRAME NUMBER
    # =====================================================

    cv2.putText(
        frame,
        f"Frame: {frame_number}/{total_frames}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # =====================================================
    # WRITE OUTPUT VIDEO
    # =====================================================

    out.write(frame)

    # =====================================================
    # SHOW VIDEO
    # =====================================================

    try:
        cv2.imshow(
            "ANPR - YOLO + ByteTrack",
            cv2.resize(frame, (720, 1280)) if is_high_res else frame
        )
        # Press Q to stop
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\n⚠ Stopped by user.")
            break
    except Exception:
        pass


# =========================================================
# SAVE FINAL BEST CROPS
# =========================================================

print("\n====================================")
print("SAVING BEST CROPS")
print("====================================")

MIN_TRACK_FRAMES = 3
saved_count = 0

for track_id, cands in track_candidates.items():

    hits = track_hits.get(track_id, 0)
    if hits < MIN_TRACK_FRAMES:
        print(f"⏩ Skipping ID {track_id} (seen only {hits} frame(s), noise)")
        continue

    # Chronologically sort all observations
    cands_chrono = sorted(cands, key=lambda x: x["frame"])
    n = len(cands_chrono)

    # 1. Early-mid segment (first 40% of track): cleanest lighting before close-range headlight glare
    early_segment = cands_chrono[:max(1, int(n * 0.4))]
    best_early = max(early_segment, key=lambda x: x["score"])

    # 2. Overall peak quality frame from the rest of the track
    overall_best = max(cands, key=lambda x: x["score"])

    selected = [best_early]
    if abs(overall_best["frame"] - best_early["frame"]) >= 4:
        selected.append(overall_best)

    for rank, data in enumerate(selected, start=1):
        crop = data["image"]
        frame = data["frame"]
        quality = data["score"]

        save_name = (
            f"ID_{track_id}_rank{rank}_frame_{frame}.png"
        )

        save_path = os.path.join(
            CROP_FOLDER,
            save_name
        )

        cv2.imwrite(
            save_path,
            crop
        )

        saved_count += 1
        print(
            f"✔ ID {track_id} (Rank {rank}) | "
            f"Hits: {hits} | "
            f"Frame: {frame} | "
            f"Quality: {quality:.3f} | "
            f"Saved: {save_name}"
        )


# =========================================================
# RELEASE
# =========================================================

cap.release()
out.release()
cv2.destroyAllWindows()


# =========================================================
# FINAL
# =========================================================

print("\n====================================")
print("✅ VIDEO PROCESSING COMPLETED")
print("====================================")

print("Total frames processed:", frame_number)
print("Unique track IDs:", len(track_candidates))
print("Best crops saved in:")
print(CROP_FOLDER)

print("\nProcessed video:")
print(OUTPUT_VIDEO)
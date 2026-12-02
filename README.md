# Automatic Number Plate Recognition (ANPR)

End-to-end Automatic Number Plate Recognition (ANPR) pipeline for **images and videos** using **YOLO** (`ultralytics`) for license plate detection/tracking and **EasyOCR** with Indian CMVR plate normalization, multi-variant preprocessing, and Excel reporting.

## How It Works

### 1. Image Detection & OCR Pipeline (Root Scripts)
1. **Training & Detection**: `train.py` trains/resumes the YOLO plate detector configured via `data.yaml` (`plate` class), and `test.py` runs inference on validation images.
2. **Auto-Labeling & Cropping**: `auto_label.py` generates YOLO label files from predictions, and `cropped_plates.py` crops detected plate regions from images.
3. **OCR & Evaluation**: `new_ocr.py`, `ocr_excel.py`, and `ocr_evaluate.py` run EasyOCR over cropped plates, compare against ground truth in `number_plate_excel.xlsx`, and export evaluation spreadsheets (`output_results.xlsx`). Helper scripts `777.py` and `princy_ocr.py` assist with dataset selection and sorting.

### 2. Video Tracking & OCR Pipeline (`ANPR_VIDEO/`)
1. **Plate Detection & Tracking (`ANPR_VIDEO/main.py`)**: Reads an input video (default `10sec.mp4`, or passed as a CLI argument), runs YOLO with `best.pt`, exports an annotated `processed_<video>.mp4`, and saves ranked plate crops per vehicle track into `ANPR_VIDEO/output/crops/`.
2. **Progressive OCR Pipelines (`ocr.py` → `ocr5.py`)**:
   - `ocr.py` – `ocr3.py`: Baseline and iterative EasyOCR pipelines over tracked vehicle crops with voting and Excel export.
   - `ocr4.py`: Multi-variant preprocessing (2x/3x upscaling, LAB unsharp masking, Gaussian sharpening, inner-crop), multi-line plate grouping, Indian CMVR compliance checks, candidate permutation ranking, and Excel output.
   - `ocr5.py`: Night/low-light edition adding gamma correction (`gamma = 1.6`), dynamic-range normalization, illumination background division, CLAHE, and low-light character confusion permutations (`4↔0`, `1/J↔3`, `0/U↔V`, `2↔7/Z`, `6↔G`, `8↔B`, `5↔S`).
3. **GPU Check (`ANPR_VIDEO/gpu.py`)**: Verifies PyTorch CUDA availability and active GPU device.

## Project Structure

```text
ANPR/
├── data.yaml                  # YOLO dataset config (class 0: plate)
├── train.py                   # Resume/run YOLO training
├── test.py                    # Run YOLO inference on validation images
├── auto_label.py              # Auto-generate YOLO labels from model predictions
├── cropped_plates.py          # Detect and crop number plates from images
├── new_ocr.py                 # EasyOCR evaluation against Excel ground truth (CPU)
├── ocr_excel.py               # Batch EasyOCR + Excel reporting (GPU)
├── ocr_evaluate.py            # Evaluate OCR accuracy on cropped plates
├── princy_ocr.py              # Sort images based on OCR result sheet
├── 777.py                     # Subset dataset builder from Excel results
├── number_plate_excel.xlsx    # Ground-truth plate labels
├── output_results.xlsx        # Image OCR evaluation output
└── ANPR_VIDEO/
    ├── gpu.py                 # CUDA / PyTorch GPU check
    ├── main.py                # Video plate detection, tracking & crop extraction
    ├── ocr.py                 # Video OCR v1
    ├── ocr2.py                # Video OCR v2
    ├── ocr3.py                # Video OCR v3
    ├── ocr4.py                # Video OCR v4 (CMVR rules + multi-variant voting)
    ├── ocr5.py                # Video OCR v5 (night & low-light enhancement)
    └── train/
        ├── args.yaml          # Training hyperparameters
        └── results.csv        # Epoch training metrics
```

> **Note:** Large datasets (`dataset/`, `dataset_smallmodel/`), video files (`ANPR_VIDEO/videos/`), generated outputs/crops (`output/`, `runs/`, `cropped_plates/`), virtual environments (`.venv/`, `env/`), and model weights (`*.pt`) are excluded via `.gitignore`.

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install ultralytics easyocr opencv-python pandas openpyxl numpy torch
```

*(Install the CUDA-enabled PyTorch wheel matching your GPU driver if using `device=0` or `gpu=True`.)*

### 3. Verify GPU (optional)

```bash
python ANPR_VIDEO/gpu.py
```

## Usage

Before running, update the local file paths (such as `MODEL_PATH`, `VIDEO_PATH`, `data.yaml` `path`, and Excel paths) to match your workspace and place your trained YOLO weights (e.g. `best.pt`).

```bash
# Train / resume YOLO plate detector
python train.py

# Test plate detector on images
python test.py

# Run video detection & crop extraction
python ANPR_VIDEO/main.py path/to/video.mp4

# Run OCR on extracted video crops
python ANPR_VIDEO/ocr4.py
# Or for night/low-light footage:
python ANPR_VIDEO/ocr5.py
```

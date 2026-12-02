from ultralytics import YOLO
import cv2
import os

# -------------------------
# LOAD MODEL
# -------------------------
model = YOLO("runs/detect/train2/weights/best.pt")

# -------------------------
# PATHS
# -------------------------
input_folder = r"D:\ANPR\output\selected_300_dataset" 
output_folder = r"D:\ANPR\output\cropped_300_img"

os.makedirs(output_folder, exist_ok=True)

# -------------------------
# PROCESS IMAGES
# -------------------------
for img_name in os.listdir(input_folder):

    if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(input_folder, img_name)
    img = cv2.imread(img_path)

    if img is None:
        print("❌ Cannot read:", img_name)
        continue

    results = model(img, conf=0.4)

    for r in results:

        if r.boxes is None or len(r.boxes) == 0:
            print("⚠ No plate detected:", img_name)
            continue

        boxes = r.boxes.xyxy.cpu().numpy()

        #  Choose biggest box (main plate)
        box = max(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))

        x1, y1, x2, y2 = map(int, box)

        #  Add padding
        pad = 10
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(img.shape[1], x2 + pad)
        y2 = min(img.shape[0], y2 + pad)

        plate = img[y1:y2, x1:x2]

        # -------------------------
        # 🔥 FIX FILENAME (IMPORTANT)
        # -------------------------
        name = os.path.splitext(img_name)[0]

        # remove brackets + spaces
        name = name.replace("(", "").replace(")", "").replace(" ", "")

        save_name = name + ".png"

        save_path = os.path.join(output_folder, save_name)

        cv2.imwrite(save_path, plate)

        print(f"✔ Saved: {save_name}")

print("\n Cropping Done Successfully!")
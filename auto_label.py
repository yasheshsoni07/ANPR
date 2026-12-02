from ultralytics import YOLO
import os

# load your trained plate detector
model = YOLO("runs/detect/train2/weights/best.pt")

image_folder = "dataset/images"
label_folder = "dataset0/labels"

os.makedirs(label_folder, exist_ok=True)

for img_name in os.listdir(image_folder):

    if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img_path = os.path.join(image_folder, img_name)

    results = model.predict(
        img_path,
        conf=0.42,
        iou=0.5
    )

    label_file = os.path.join(
        label_folder,
        os.path.splitext(img_name)[0] + ".txt"
    )

    with open(label_file, "w") as f:

        for r in results:
            boxes = r.boxes.xywhn

            for box in boxes:
                x, y, w, h = box.tolist()
                f.write(f"0 {x} {y} {w} {h}\n")
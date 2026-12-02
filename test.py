from ultralytics import YOLO

# load trained model
model = YOLO("runs/detect/train2/weights/best.pt")

# run detection on validation images
model.predict(
    source="dataset/images/val",  # folder with test images
    conf=0.42,                    # confidence threshold
    iou=0.5,                      # remove overlapping boxes
    show=True,                    # show detection window
    save=True                     # save results
)
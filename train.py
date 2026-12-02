from ultralytics import YOLO

if __name__ == "__main__":

    model = YOLO(r"D:\ANPR\runs\detect\train2\weights\last.pt")

    model.train(
        data="data.yaml",
        resume=True,
        epochs=50,
        imgsz=768,
        batch=16,
        device=0,
        workers=0
    )
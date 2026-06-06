from ultralytics import YOLO

if __name__ == "__main__":

    model = YOLO("yolo11n.pt")

    model.train(
        data="helmet_dataset/data.yaml",
        epochs=20,
        imgsz=640,
        batch=4,
        workers=0,
        device=0
    )
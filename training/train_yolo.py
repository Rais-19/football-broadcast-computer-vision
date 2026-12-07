from ultralytics import YOLO

DATA_YAML = r"D:\Computer Vision\2DESTvsJSK\datasets\data.yaml"

def main():
    model = YOLO("yolo11s.pt")  # smaller model — fits 6 GB VRAM
    model.train(
        data=DATA_YAML,
        epochs=50,
        imgsz=1280,       # keep high res for the small ball
        batch=4,
        device=0,
        workers=4,        
        project="models",
        name="yolo11_football",
        patience=15,
    )

if __name__ == "__main__":
    main()
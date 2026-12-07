from ultralytics import YOLO


class Tracker:
    def __init__(self, model_path, tracker_config, conf=0.3, imgsz=1280, device=0):
        self.model = YOLO(model_path)
        self.tracker_config = tracker_config
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def track_frame(self, frame, classes=None):
        results = self.model.track(
            frame, persist=True, tracker=self.tracker_config,
            conf=self.conf, imgsz=self.imgsz, device=self.device,
            classes=classes, verbose=False,
        )[0]
        tracks = []
        if results.boxes is None or results.boxes.id is None:
            return tracks
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            track_id = int(box.id[0])
            tracks.append([x1, y1, x2, y2, conf, cls_id, track_id])
        return tracks
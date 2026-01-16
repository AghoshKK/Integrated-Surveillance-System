from ultralytics import YOLO

class WeaponDetector:
    def __init__(self, model_path="yolov8n.pt", device="cpu"):
        self.model = YOLO(model_path)
        self.device = device

    def detect(self, frame):
        results = self.model(
            frame,
            device=self.device,
            imgsz=416,
            conf=0.3,
            verbose=False
        )

        boxes = []
        scores = []

        for r in results:
            if r.boxes is None:
                continue
            for box, conf in zip(r.boxes.xyxy, r.boxes.conf):
                boxes.append(box.cpu().numpy())
                scores.append(float(conf))

        return boxes, scores

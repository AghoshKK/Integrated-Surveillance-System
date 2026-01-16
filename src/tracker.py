import numpy as np

class Track:
    def __init__(self, tid, box):
        self.id = tid
        self.box = box
        self.age = 0

class SimpleSORT:
    def __init__(self, iou_thresh=0.3, max_age=15):
        self.tracks = []
        self.next_id = 1
        self.iou_thresh = iou_thresh
        self.max_age = max_age

    def iou(self, a, b):
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0, x2-x1) * max(0, y2-y1)
        areaA = (a[2]-a[0]) * (a[3]-a[1])
        areaB = (b[2]-b[0]) * (b[3]-b[1])
        return inter / (areaA + areaB - inter + 1e-6)

    def update(self, detections):
        updated = []

        for box in detections:
            matched = False
            for tr in self.tracks:
                if self.iou(tr.box, box) > self.iou_thresh:
                    tr.box = box
                    tr.age = 0
                    updated.append(tr)
                    matched = True
                    break
            if not matched:
                updated.append(Track(self.next_id, box))
                self.next_id += 1

        for tr in self.tracks:
            tr.age += 1

        self.tracks = [t for t in updated if t.age <= self.max_age]
        return self.tracks

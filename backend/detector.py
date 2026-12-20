from functools import lru_cache

import cv2
import numpy as np
import openvino as ov

COCO = {46: "Banana", 47: "Apple", 48: "Sandwich", 49: "Orange", 50: "Broccoli",
        51: "Carrot", 52: "Hot dog", 53: "Pizza", 54: "Donut", 55: "Cake"}


class Detector:
    def __init__(self, path, labels=None):
        core = ov.Core()
        model = core.read_model(path)
        if len(model.inputs) != 1 or len(model.outputs) != 1:
            raise ValueError("Use a YOLOv8-style detector with one input and one raw output.")
        target = model.input().partial_shape
        if target.rank.is_dynamic or len(target) != 4:
            raise ValueError("The input must be a float RGB NCHW tensor.")
        if target.is_dynamic:
            model.reshape([1, 3, 640, 640])
        batch, channels, self.height, self.width = model.input().shape
        if (batch, channels) != (1, 3) or not (32 <= self.height <= 1280 and 32 <= self.width <= 1280):
            raise ValueError("The model must accept a single RGB image up to 1280 x 1280.")
        element_type = model.input().element_type
        if element_type not in (ov.Type.f16, ov.Type.f32):
            raise ValueError("Use a float16 or float32 detector input.")
        self.dtype = np.float16 if element_type == ov.Type.f16 else np.float32
        self.labels = dict(enumerate(labels)) if labels else COCO
        self.features = 4 + (len(labels) if labels else 80)
        self.model = core.compile_model(model, "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": 2})

    def detect(self, image):
        height, width = image.shape[:2]
        ratio = min(self.width / width, self.height / height)
        resized = cv2.resize(image, (max(1, round(width * ratio)), max(1, round(height * ratio))))
        top = (self.height - resized.shape[0]) // 2
        left = (self.width - resized.shape[1]) // 2
        padded = np.full((self.height, self.width, 3), 114, np.uint8)
        padded[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=self.dtype) / self.dtype(255)
        request = self.model.create_infer_request()
        output = request.infer([tensor])[self.model.output()]
        if output.ndim != 3 or output.shape[0] != 1 or self.features not in output.shape[1:]:
            raise ValueError(f"Expected {self.features} features per box. Check the labels and export without NMS.")
        rows = output[0].T if output.shape[1] == self.features else output[0]
        class_ids = rows[:, 4:].argmax(axis=1)
        confidence = rows[np.arange(len(rows)), class_ids + 4]
        results = []
        for class_id in np.unique(class_ids[confidence >= 0.3]):
            if int(class_id) not in self.labels:
                continue
            selection = (class_ids == class_id) & (confidence >= 0.3)
            scores = confidence[selection].astype(float)
            boxes = rows[selection, :4].astype(float)
            boxes[:, :2] -= boxes[:, 2:] / 2
            keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.3, 0.45)
            for index in np.asarray(keep, dtype=int).flatten():
                x, y, w, h = boxes[index]
                x1, x2 = np.clip((np.array([x, x + w]) - left) / ratio, 0, width).astype(int)
                y1, y2 = np.clip((np.array([y, y + h]) - top) / ratio, 0, height).astype(int)
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                label = self.labels[int(class_id)]
                results.append({
                    "label": label, "confidence": round(float(scores[index]), 3),
                    "box": [round(x1 / width, 5), round(y1 / height, 5),
                            round((x2 - x1) / width, 5), round((y2 - y1) / height, 5)],
                    "visual": visual_score(image[y1:y2, x1:x2], label),
                })
        return sorted(results, key=lambda item: item["confidence"], reverse=True)[:12]


def visual_score(crop, label):
    words = set(label.lower().replace("_", " ").replace("-", " ").split())
    if words & {"spoiled", "rotten", "moldy", "mouldy"}:
        return 15.0
    if words & {"aging", "overripe", "wilted", "stale"}:
        return 52.0
    if "fresh" in words:
        return 96.0
    height, width = crop.shape[:2]
    crop = crop[height // 5:height - height // 5, width // 5:width - width // 5]
    _, saturation, light = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    dull_or_dark = ((saturation < 52) & (light < 153)) | (light < 52)
    return round(float(np.clip(98 - dull_or_dark.mean() * 56, 0, 100)), 1)


@lru_cache(maxsize=1)
def bundled_detector(path):
    return Detector(path)

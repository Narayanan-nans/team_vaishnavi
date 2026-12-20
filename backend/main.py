from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from .detector import Detector, bundled_detector
from .simulation import BOUNDS, DEFAULTS, Settings, result

ROOT = Path(__file__).resolve().parent
MEDIA = ROOT / "media"
DEMO = MEDIA / "produce-input.mp4"
MAX_SECONDS = 180
MAX_VIDEO = 100 * 1024 * 1024
MAX_MODEL = 80 * 1024 * 1024
MAX_FRAME = 3 * 1024 * 1024
DEMO_CACHE = {}
CACHE_LOCK = Lock()
BUNDLED_LOCK = Lock()
MODELS = {}
MODEL_LOCK = Lock()
cv2.setNumThreads(1)
app = FastAPI(title="FreshScope")


def settings_from_json(value):
    try:
        return Settings.model_validate_json(value)
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)[0]["msg"]) from exc


def save_upload(file, destination, maximum):
    size = 0
    with destination.open("wb") as target:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > maximum:
                raise HTTPException(413, f"{file.filename} exceeds the {maximum // (1024 * 1024)} MB limit.")
            target.write(chunk)
    if not size:
        raise HTTPException(422, "The uploaded file is empty.")


def model_for(model_id):
    if model_id == "bundled":
        with BUNDLED_LOCK:
            return bundled_detector(MEDIA / "yolov8n.onnx")
    with MODEL_LOCK:
        model = MODELS.get(model_id)
    if model is None:
        raise HTTPException(404, "The uploaded model has expired. Select it again.")
    return model


@app.get("/api/config")
def configuration():
    return {"ranges": DEFAULTS, "bounds": BOUNDS, "video": "/media/produce-input.mp4"}


@app.post("/api/model")
def register_model(model: UploadFile = File(), weights: UploadFile | None = File(None), labels: str = Form("")):
    extension = Path(model.filename or "").suffix.lower()
    if extension not in {".xml", ".onnx"}:
        raise HTTPException(422, "Upload a YOLO .onnx or OpenVINO .xml model.")
    if extension == ".xml" and (weights is None or Path(weights.filename or "").suffix.lower() != ".bin"):
        raise HTTPException(422, "An OpenVINO XML model requires its matching BIN file.")
    classes = [line.strip() for line in labels.splitlines() if line.strip()] or None
    if classes and len(classes) > 500:
        raise HTTPException(422, "Provide at most 500 class labels.")
    try:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / f"model{extension}"
            save_upload(model, path, MAX_MODEL)
            if extension == ".xml" and weights is not None:
                save_upload(weights, path.with_suffix(".bin"), MAX_MODEL)
            detector = Detector(path, classes)
            detector.detect(np.zeros((320, 480, 3), dtype=np.uint8))
    except (RuntimeError, ValueError, OSError, cv2.error) as exc:
        raise HTTPException(422, f"OpenVINO could not load this detector. {str(exc).splitlines()[0][:250]}") from exc
    model_id = uuid4().hex
    with MODEL_LOCK:
        if len(MODELS) >= 6:
            expired = next(iter(MODELS))
            del MODELS[expired]
            with CACHE_LOCK:
                DEMO_CACHE.pop(expired, None)
        MODELS[model_id] = detector
    return {"id": model_id, "name": model.filename}


def sample_video(path, detector):
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or not np.isfinite(fps) or not np.isfinite(count) or fps <= 0 or count < 1:
            raise HTTPException(422, "Could not decode video. Try an H.264 MP4 or VP8/VP9 WebM file.")
        duration = count / fps
        if duration > MAX_SECONDS:
            raise HTTPException(422, f"Use a video of {MAX_SECONDS} seconds or less.")
        frames = []
        for second in np.arange(0, duration, 0.5):
            capture.set(cv2.CAP_PROP_POS_MSEC, float(second) * 1000)
            available, frame = capture.read()
            if available:
                frames.append((float(second), detector.detect(frame)))
        if not frames:
            raise HTTPException(422, "The video contains no readable frames.")
        return round(duration, 3), frames
    finally:
        capture.release()


@app.post("/api/analyze")
def analyze(settings: str = Form(), model_id: str = Form("bundled"), video: UploadFile | None = File(None)):
    config = settings_from_json(settings)
    detector = model_for(model_id)
    if video:
        extension = Path(video.filename or "").suffix.lower()
        if extension not in {".mp4", ".webm", ".mov", ".m4v", ".ogg", ".ogv"}:
            raise HTTPException(422, "Choose a browser-playable video, preferably H.264 MP4 or WebM.")
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / f"input{extension}"
            save_upload(video, path, MAX_VIDEO)
            duration, frames = sample_video(path, detector)
    else:
        with CACHE_LOCK:
            cached = DEMO_CACHE.get(model_id)
            if cached is None:
                cached = sample_video(DEMO, detector)
                if len(DEMO_CACHE) >= 7:
                    DEMO_CACHE.pop(next(iter(DEMO_CACHE)))
                DEMO_CACHE[model_id] = cached
        duration, frames = cached
    return {"duration": duration, "frames": [result(items, time, duration, config) for time, items in frames]}


@app.post("/api/frame")
def camera_frame(
    settings: str = Form(), model_id: str = Form("bundled"), elapsed: float = Form(ge=0, le=86400),
    image: UploadFile = File(),
):
    config = settings_from_json(settings)
    content = image.file.read(MAX_FRAME + 1)
    if len(content) > MAX_FRAME:
        raise HTTPException(413, "Camera frame exceeds 3 MB.")
    frame = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR) if content else None
    if frame is None:
        raise HTTPException(422, "Could not decode camera frame.")
    return result(model_for(model_id).detect(frame), elapsed, 24, config)


app.mount("/media", StaticFiles(directory=MEDIA), name="media")
frontend = ROOT.parent / "frontend" / "dist"
if frontend.is_dir():
    app.mount("/", StaticFiles(directory=frontend, html=True), name="frontend")

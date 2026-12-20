# FreshScope

A local React and TypeScript dashboard with a Python FastAPI backend and OpenVINO CPU inference. It combines video detections with configurable simulated sensor readings.

## Run locally

With Python 3.10 or later, run this from the project folder:

```powershell
python launcher.py
```

The launcher creates `.venv` if needed, installs missing dependencies, builds the React frontend, and starts FastAPI. It opens [FreshScope](http://127.0.0.1:8000) in your browser when the server is ready. Press Ctrl+C in the launcher terminal to stop it.

The launcher uses Node.js 22 or later with npm. On Windows it installs a portable copy in `.node` if needed. On other platforms, install Node.js and npm before launching.

### Manual setup and frontend development

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open [FreshScope](http://localhost:8000). If you already installed the Python dependencies, you can start the built app with `python -m uvicorn backend.main:app`.

For frontend development, run `npm.cmd --prefix frontend run dev` in a second terminal and open [Vite](http://127.0.0.1:5173). The development server proxies API and media requests to port 8000.

## Use the monitor

1. Play the sample video or open **Configure**. Choose a local video or **Live camera**. The camera requires browser permission and localhost or HTTPS.
2. Keep the bundled YOLOv8n model, or upload a compatible detector. OpenVINO runs ONNX and IR XML/BIN on the CPU. The upload adapter expects a single float RGB NCHW input and one raw YOLOv8-style output shaped [1, 4 + classes, candidates] or [1, candidates, 4 + classes]. Export without NMS and supply custom labels in order, one per line. The bundled model tracks COCO apples, bananas, oranges, carrots, broccoli, and a few prepared foods.
3. Choose a simulation profile and set acceptable min/max ranges for SHT31 temperature and humidity, MQ-135 gas (simulated ADC units), and the 5 kg load cell. Manual mode also lets you enter readings directly. The HX711 panel configures the raw count range, tare offset, and counts per kilogram.
4. Select **Apply configuration**. The app analyzes an uploaded clip at two frames per second, then synchronizes the detections and sensor readings with playback. The camera sends locally captured frames for inference continuously until you select **Stop camera**. Select a bounding box or detected item to inspect it.

The score combines a visual condition estimate (55%) and the simulated sensor conditions (45%). Uploaded classes can encode conditions such as "fresh apple" or "rotten apple." The bundled detector identifies produce and estimates visual condition using visible color and darkness as a proxy. The MQ-135 value is simulated and the HX711 count is derived from the simulated load and calibration. Food-safety decisions require independent verification.

## Videos

- [Full dashboard simulation and configuration walkthrough](backend/media/freshscope-simulation.mp4)
- [24-second sample input clip](backend/media/produce-input.mp4). The clip animates four still photographs from Unsplash, showing [apples](https://images.unsplash.com/photo-1560806887-1e4cd0b6cbd6), [bananas](https://images.unsplash.com/photo-1571771894821-ce9b6c11b08e), [carrots](https://images.unsplash.com/photo-1447175008436-054170c2e979), and [oranges](https://images.unsplash.com/photo-1547514701-42782101795e).

The bundled [YOLOv8n ONNX weights](https://huggingface.co/webml/yolov8n/tree/main/onnx) are based on [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/). See the upstream [AGPL-3.0 license](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) for model and tooling terms.
# team_vaishnavi

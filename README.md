# AI-Assisted Rose System for FNAB (Thesis)

Web app for running the YOLOv5m ONNX cluster/cell pipeline with a React UI.

## Quick start (plug and play)

### Windows

1. Install [Python 3.10–3.12](https://www.python.org/downloads/) (check **Add to PATH**), [Node.js 18+](https://nodejs.org/), and [Git](https://git-scm.com/).
2. Clone or copy this entire folder to the new PC.
3. Open PowerShell in the project root and run:

```powershell
.\scripts\setup.ps1
.\scripts\start.ps1
```

4. Open **http://localhost:5173** in your browser.

### Linux / macOS

```bash
chmod +x scripts/setup.sh scripts/start.sh
./scripts/setup.sh
./scripts/start.sh
```

Then open **http://localhost:5173**.

## What setup does

- Ensures YOLOv5 `utils/` and `models/` exist (auto-downloads from Ultralytics if missing)
- Creates `.venv` and installs Python dependencies
- Runs `npm install` in `frontend/`
- Verifies ONNX weights and config are present

## Required files (must be in the repo or copied manually)

| Path | Purpose |
|------|---------|
| `yolov5/finetuned_checkpoints/yolov5m_cluster.onnx` | Cluster segmentation model (~84 MB) |
| `yolov5/finetuned_checkpoints/yolov5m_cell.onnx` | Cell detection model (~84 MB) |
| `yolov5/pipeline_config.json` | Inference settings |
| `yolov5/run_yolov5_pipeline.py` | Batch pipeline entry |
| `yolov5/yolov5_pipeline_onnx.py` | ONNX inference helpers |

If you use Git and models are not in the clone, enable [Git LFS](https://git-lfs.com/) or copy the two `.onnx` files from your thesis storage into `yolov5/finetuned_checkpoints/`.

## Verify installation

```powershell
.\.venv\Scripts\python.exe scripts\check_environment.py
```

```bash
.venv/bin/python scripts/check_environment.py
```

## Manual run (without start scripts)

**Terminal 1 — backend**

```powershell
.\.venv\Scripts\Activate.ps1
python run.py
```

**Terminal 2 — frontend**

```powershell
cd frontend
npm run dev
```

- API: http://127.0.0.1:5000/api/health  
- UI: http://localhost:5173 (proxies `/api` to the backend)

## Project layout

```
Thesis/
├── backend/           # Flask API
├── frontend/          # React + Vite UI
├── yolov5/            # Pipeline + ONNX models + YOLOv5 code
├── scripts/           # setup, start, health check
├── run.py             # Start Flask server
├── requirements.txt   # Python deps for the web app
└── uploads/           # Temporary inference uploads
```

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `Pipeline not loaded` / missing ONNX | Copy both `.onnx` files into `yolov5/finetuned_checkpoints/` |
| `YOLOv5 repo missing` | Run `python scripts/ensure_yolov5.py` or `.\scripts\setup.ps1` |
| `torch` install fails | Use Python 3.10–3.12 instead of 3.13+ |
| Frontend can't reach API | Start backend first; wait for "Thesis ONNX pipeline loaded." |
| PowerShell blocks scripts | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |

More pipeline details: `yolov5/SETUP.txt`.

## Production build (optional)

```bash
cd frontend && npm run build
python run.py
```

Flask serves the built UI from `frontend/dist/` when present.

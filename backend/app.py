from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image

from backend.config import FRONTEND_DIST, PIPELINE_CONFIG
from backend.pipeline_service import pipeline_service, try_load_pipeline

app = Flask(__name__)
CORS(app)

try_load_pipeline()


@app.get("/api/health")
def health():
    status = pipeline_service.status()
    cfg = status.get("config") or {}
    return jsonify({
        "pipeline_loaded": status["pipeline_loaded"],
        "yolo_utils": status["yolo_utils"],
        "yolov5_dir": status["yolov5_dir"],
        "config_path": status["config_path"],
        "cluster_weights": cfg.get("cluster_weights"),
        "cell_weights": cfg.get("cell_weights"),
        "cluster_weights_exists": status["cluster_weights_exists"],
        "cell_weights_exists": status["cell_weights_exists"],
        "default_conf_cluster": cfg.get("conf_cl", 0.2),
        "default_conf_cell": cfg.get("conf_cell", 0.1),
        "default_iou": cfg.get("iou", 0.4),
        "mode": cfg.get("mode", "center"),
        "expand_px": cfg.get("expand_px", 10),
        "error": status.get("error"),
    })


@app.get("/api/config")
def get_config():
    return jsonify(pipeline_service.status())


@app.post("/api/reload")
def reload_pipeline():
    config_path = None
    if request.is_json and request.json:
        config_path = request.json.get("config_path")
    try:
        status = pipeline_service.load(Path(config_path) if config_path else None)
        return jsonify({"ok": True, **status})
    except Exception as exc:
        return jsonify({"ok": False, "detail": str(exc)}), 500


@app.post("/api/predict")
def predict():
    if not pipeline_service.is_ready:
        status = pipeline_service.status()
        return jsonify({
            "detail": status.get("error") or "Pipeline not loaded. See setup instructions.",
        }), 503

    if "file" not in request.files:
        return jsonify({"detail": "No file uploaded."}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"detail": "Empty filename."}), 400

    status = pipeline_service.status()
    cfg = status["config"]
    conf_cluster = float(request.form.get("conf_cluster", cfg.get("conf_cluster", 0.2)))
    conf_cell = float(request.form.get("conf_cell", cfg.get("conf_cell", 0.1)))
    iou = float(request.form.get("iou", cfg.get("iou", 0.4)))
    expand_px = int(request.form.get("expand_px", cfg.get("expand_px", 10)))

    pipeline_service.update_runtime_params(
        conf_cluster=max(0.01, min(0.99, conf_cluster)),
        conf_cell=max(0.01, min(0.99, conf_cell)),
        iou=max(0.01, min(0.99, iou)),
        expand_px=max(0, expand_px),
    )

    try:
        original = Image.open(file.stream).convert("RGB")
    except Exception as exc:
        return jsonify({"detail": f"Invalid image: {exc}"}), 400

    try:
        result = pipeline_service.predict_pil(original, filename=file.filename)
    except Exception as exc:
        return jsonify({"detail": f"Inference failed: {exc}"}), 500

    return jsonify(result)


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path: str):
    if FRONTEND_DIST.is_dir() and (FRONTEND_DIST / "index.html").is_file():
        target = FRONTEND_DIST / path
        if path and target.is_file():
            return send_from_directory(FRONTEND_DIST, path)
        return send_from_directory(FRONTEND_DIST, "index.html")
    return (
        "<p>React build not found. Run <code>cd frontend && npm install && npm run dev</code></p>",
        200,
        {"Content-Type": "text/html"},
    )

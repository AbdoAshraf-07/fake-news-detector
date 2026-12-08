from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from webapp.predictor import Predictor

STATIC = Path(__file__).parent / "static"


def create_app(model_dir):
    app = Flask(__name__, static_folder=str(STATIC), static_url_path="")
    app.config["MAX_CONTENT_LENGTH"] = 1_000_000
    pred = Predictor(model_dir)

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/api/health")
    def health():
        return jsonify(model_loaded=pred.ready, lstm=pred.lstm is not None, baseline=pred.base is not None,
                       birnn=pred.birnn is not None,
                       demo=bool(pred.metrics and pred.metrics.get("demo")), errors=pred.errors)

    @app.get("/api/metrics")
    def metrics():
        return (jsonify(pred.metrics), 200) if pred.metrics else (jsonify(error="No metrics yet."), 404)

    @app.post("/api/predict")
    def predict():
        if not pred.ready:
            return jsonify(error="No trained model found. Run: python app.py"), 503
        d = request.get_json(silent=True)
        if not isinstance(d, dict):
            return jsonify(error="Request body must be a JSON object."), 400
        text = str(d.get("text", "")).strip()
        if not text:
            return jsonify(error="Paste the article text first."), 400
        try:
            return jsonify(pred.predict(str(d.get("title", ""))[:500], text[:50000]))
        except ValueError as e:
            return jsonify(error=str(e)), 400

    return app

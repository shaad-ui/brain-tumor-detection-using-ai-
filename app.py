"""Flask application factory for the research MRI slice classifier."""
import math
import os
import secrets
from pathlib import Path
from threading import BoundedSemaphore

import torch
from flask import Flask, g, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from model.core import CLASSES, LABELS, NOTES, image_transform, load_model, read_image
from model.gradcam import gradcam

MAX_UPLOAD = 8 * 1024 * 1024
DEFAULT_MODEL = Path(__file__).resolve().parent / "artifacts" / "brain_tumor_model.pth"


def create_app():
    app = Flask(__name__)
    app.config.update(
        MAX_CONTENT_LENGTH=MAX_UPLOAD + 64 * 1024,
        MAX_FORM_MEMORY_SIZE=128 * 1024,
        MAX_FORM_PARTS=4,
    )
    model_path = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL)))
    device = torch.device(os.environ.get("INFERENCE_DEVICE", "cpu"))
    classifier, evaluation = None, None
    if model_path.is_file():
        classifier, evaluation = load_model(model_path, device)
    else:
        app.logger.warning("Model checkpoint is missing. /health and /predict return 503.")
    transform = image_transform()
    gate = BoundedSemaphore(value=1)

    @app.before_request
    def attach_nonce():
        g.nonce = secrets.token_urlsafe(18)

    @app.after_request
    def headers(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; "
            f"style-src 'nonce-{g.nonce}'; script-src 'nonce-{g.nonce}'; "
            "img-src 'self' blob: data:; connect-src 'self'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        help_text = "Upload one image up to 8 MiB." if error.code == 413 else error.description
        return jsonify(error=help_text), error.code

    @app.errorhandler(500)
    def unexpected_error(_error):
        return jsonify(error="An internal error occurred. Try again or check the server logs."), 500

    @app.get("/")
    def index():
        return render_template("index.html", model_ready=classifier is not None, evaluation=evaluation)

    @app.get("/health")
    def health():
        ready = classifier is not None
        return jsonify(status="ready" if ready else "model_unavailable"), 200 if ready else 503

    @app.post("/predict")
    def predict():
        if classifier is None:
            return jsonify(error="Model unavailable. Train or place the checkpoint and restart."), 503
        uploads = request.files.getlist("image")
        if len(uploads) != 1 or len(request.files) != 1 or not uploads[0].filename:
            return jsonify(error="Upload exactly one file using the image field."), 400
        upload = uploads[0]
        cam_flag = request.form.get("gradcam", "0")
        if cam_flag not in {"0", "1"}:
            return jsonify(error="gradcam must be 0 or 1."), 400
        upload.stream.seek(0, os.SEEK_END)
        size = upload.stream.tell()
        if size > MAX_UPLOAD:
            return jsonify(error="Upload one image up to 8 MiB."), 413
        upload.stream.seek(0)
        if not gate.acquire(blocking=False):
            response = jsonify(error="The model is processing another image. Try again shortly.")
            response.headers["Retry-After"] = "2"
            return response, 429
        try:
            try:
                image = read_image(upload.stream)
            except ValueError as exc:
                return jsonify(error=str(exc)), 415
            tensor = transform(image).unsqueeze(0).to(device)
            overlay = None
            if cam_flag == "1":
                values, overlay = gradcam(classifier, tensor, image)
            else:
                with torch.inference_mode():
                    values = classifier(tensor).softmax(dim=1)
            scores = values[0].cpu().tolist()
            if not all(math.isfinite(score) for score in scores):
                raise RuntimeError("The model returned non-finite scores.")
            best = max(range(len(scores)), key=scores.__getitem__)
            return jsonify(
                predicted_class=LABELS[best],
                class_id=CLASSES[best],
                confidence_pct=round(scores[best] * 100, 2),
                probabilities=[
                    {"class_id": key, "label": label, "probability_pct": round(score * 100, 2)}
                    for key, label, score in zip(CLASSES, LABELS, scores)
                ],
                interpretation=NOTES[best],
                gradcam_requested=cam_flag == "1",
                gradcam_data_url=overlay,
            )
        finally:
            gate.release()

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=8000)

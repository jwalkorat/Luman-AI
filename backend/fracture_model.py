"""
fracture_model.py — NeuroByte Flux 2.0
Bone Fracture Detection — YOLOv8 Backend Inference Module

Based on frecture.py, refactored for fullstack use:
- Model loads ONCE at server startup
- run_inference() accepts raw image bytes, returns structured dict
- No cv2.imshow(), no hardcoded paths, no module-level execution
- area_percent returned only for single-fracture detections
"""

import os
import base64
import numpy as np
import cv2

# Path to YOLOv8 weights — place best.pt in project root or set env var
MODEL_PATH = os.environ.get(
    "FRACTURE_MODEL_PATH",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "fracture_model.pt"
    )
)

CONF_THRESHOLD = 0.4

_model = None


def load_model():
    """Call ONCE at FastAPI startup."""
    global _model

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Fracture model weights not found at: {MODEL_PATH}\n"
            "Place fracture_model.pt (your best.pt) in the project root, "
            "or set the FRACTURE_MODEL_PATH environment variable."
        )

    # Import here so server starts even if ultralytics is not installed
    from ultralytics import YOLO
    _model = YOLO(MODEL_PATH)
    print(f"[fracture_model] ✅ YOLOv8 Fracture Model loaded from: {MODEL_PATH}")


def run_inference(image_bytes: bytes) -> dict:
    """
    Run YOLOv8 inference on raw image bytes.

    Returns:
    {
        "detection_count": int,
        "result": str,              # "Fracture Detected" | "No Fracture Detected"
        "confidences": list[float], # per-detection score
        "avg_confidence": float,
        "area_percent": float|None, # ONLY if exactly 1 detection
        "annotated_image_base64": str
    }
    """
    if _model is None:
        raise RuntimeError("Fracture model not loaded. Call load_model() first.")

    # ── Decode image ──────────────────────────────────────────────────────────
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image. Ensure it is a valid image file.")

    frame_h, frame_w = image.shape[:2]
    frame_area = frame_h * frame_w

    # ── Inference ─────────────────────────────────────────────────────────────
    results = _model.predict(source=image, conf=CONF_THRESHOLD, verbose=False)

    # ── Process detections ────────────────────────────────────────────────────
    detection_count = 0
    confidences     = []
    last_area       = None
    annotated       = image.copy()

    for r in results:
        if r.boxes is None:
            continue
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf < CONF_THRESHOLD:
                continue

            detection_count += 1
            confidences.append(conf)

            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]

            # Area
            box_area  = (x2 - x1) * (y2 - y1)
            area_pct  = (box_area / frame_area) * 100
            last_area = area_pct

            # Draw
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"Fracture #{detection_count}  {conf:.2f}  {area_pct:.1f}%"
            cv2.putText(
                annotated, label,
                (x1, max(y1 - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA
            )

    # area_percent only meaningful for single detections
    area_percent = last_area if detection_count == 1 else None

    # ── Encode annotated image ────────────────────────────────────────────────
    _, buffer = cv2.imencode(".png", annotated)
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    avg_confidence = float(np.mean(confidences)) if confidences else 0.0
    result_text    = "Fracture Detected" if detection_count > 0 else "No Fracture Detected"

    return {
        "detection_count":        detection_count,
        "result":                 result_text,
        "confidences":            confidences,
        "avg_confidence":         avg_confidence,
        "area_percent":           area_percent,
        "avg_iou":                0.0,   # YOLOv8 doesn't return masks/IoU
        "avg_dice":               0.0,
        "annotated_image_base64": img_b64,
    }

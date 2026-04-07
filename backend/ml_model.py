"""
ml_model.py — NeuroByte Flux 2.0
Brain Tumor Detection — Backend Inference Module

Based on brain.py logic, refactored for fullstack use:
- Model loads ONCE at server startup (not per request)
- run_inference() accepts raw image bytes, returns structured dict
- No plt.show(), no hardcoded paths, no module-level execution
- area_percent returned only for single-tumor detections
"""

import os
import base64
import numpy as np
import cv2
import torch
import torchvision
import torchvision.models.detection.faster_rcnn as faster_rcnn
import torchvision.models.detection.mask_rcnn as mask_rcnn

# ── Path to model weights ──────────────────────────────────────────────────────
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tumor_model.pt.zip"
)

THRESHOLD = 0.7
NUM_CLASSES = 2  # background + tumor

# ── Module-level singletons (loaded once) ─────────────────────────────────────
_model = None
_device = None


def load_model():
    """Call this ONCE at FastAPI startup. Loads and warms up the model."""
    global _model, _device

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ml_model] Using device: {_device}")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Brain tumor weights not found at: {MODEL_PATH}")

    _model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights=None)

    # Swap classification head
    in_features = _model.roi_heads.box_predictor.cls_score.in_features
    _model.roi_heads.box_predictor = faster_rcnn.FastRCNNPredictor(in_features, NUM_CLASSES)

    # Swap mask head
    in_features_mask = _model.roi_heads.mask_predictor.conv5_mask.in_channels
    _model.roi_heads.mask_predictor = mask_rcnn.MaskRCNNPredictor(in_features_mask, 256, NUM_CLASSES)

    # Load trained weights
    state = torch.load(MODEL_PATH, map_location=_device)
    _model.load_state_dict(state)
    _model.to(_device)
    _model.eval()

    print(f"[ml_model] ✅ Brain Tumor Model loaded from: {MODEL_PATH}")


def run_inference(image_bytes: bytes) -> dict:
    """
    Run Mask R-CNN inference on raw image bytes.

    Returns:
    {
        "detection_count": int,
        "result": str,              # "Tumor Detected" | "No Tumor Detected"
        "confidences": list[float], # score per detection (all above threshold)
        "avg_confidence": float,    # mean of confidences
        "area_percent": float|None, # % of frame — ONLY if exactly 1 detection
        "avg_iou": float,
        "avg_dice": float,
        "annotated_image_base64": str  # PNG encoded as base64 string
    }
    """
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    # ── Decode image ──────────────────────────────────────────────────────────
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image. Make sure it is a valid image file.")

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    frame_h, frame_w = image_rgb.shape[:2]
    frame_area = frame_h * frame_w

    # ── Prepare tensor ────────────────────────────────────────────────────────
    img_norm = image_rgb / 255.0
    img_tensor = torch.tensor(img_norm).permute(2, 0, 1).float().to(_device)

    # ── Inference ─────────────────────────────────────────────────────────────
    with torch.no_grad():
        prediction = _model([img_tensor])[0]

    boxes  = prediction["boxes"].cpu().numpy()
    scores = prediction["scores"].cpu().numpy()
    masks  = prediction["masks"].cpu().numpy()

    # ── Pseudo ground-truth (first predicted mask used as GT baseline) ────────
    if len(masks) > 0:
        gt_mask = (masks[0, 0] > 0.5).astype(np.uint8)
    else:
        gt_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
    gt_mask = cv2.resize(gt_mask, (frame_w, frame_h))

    # ── Process detections ────────────────────────────────────────────────────
    annotated = image_rgb.copy()
    detection_count = 0
    confidences = []
    iou_scores  = []
    dice_scores = []
    last_area   = None   # stores area only for the last (single) detection

    for i in range(len(boxes)):
        if scores[i] <= THRESHOLD:
            continue

        detection_count += 1
        conf = float(scores[i])
        confidences.append(conf)

        x1, y1, x2, y2 = boxes[i].astype(int)

        # Area of bounding box as % of full frame
        box_area     = (x2 - x1) * (y2 - y1)
        area_pct     = (box_area / frame_area) * 100
        last_area    = area_pct  # overwritten each loop; valid only if count==1 after loop

        # Mask
        pred_mask = (masks[i, 0] > 0.5).astype(np.uint8)
        pred_mask = cv2.resize(pred_mask, (frame_w, frame_h))

        # IoU
        intersection = np.logical_and(pred_mask, gt_mask).sum()
        union        = np.logical_or(pred_mask, gt_mask).sum()
        iou          = float(intersection / union) if union != 0 else 0.0
        iou_scores.append(iou)

        # Dice
        denom = pred_mask.sum() + gt_mask.sum()
        dice  = float(2 * intersection / denom) if denom != 0 else 0.0
        dice_scores.append(dice)

        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Overlay mask in red
        annotated[pred_mask == 1] = [255, 0, 0]

        # Label on image
        label = f"Tumor #{detection_count}  {conf:.2f}  {area_pct:.1f}%"
        cv2.putText(
            annotated, label,
            (x1, max(y1 - 10, 15)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )

    # ── area_percent logic ────────────────────────────────────────────────────
    # Only meaningful when there is exactly 1 tumor detected
    area_percent = last_area if detection_count == 1 else None

    # ── Encode annotated image to base64 ─────────────────────────────────────
    _, buffer = cv2.imencode(".png", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    # ── Build result ──────────────────────────────────────────────────────────
    avg_confidence = float(np.mean(confidences)) if confidences else 0.0
    result_text    = "Tumor Detected" if detection_count > 0 else "No Tumor Detected"

    return {
        "detection_count":        detection_count,
        "result":                 result_text,
        "confidences":            confidences,          # list — one per tumor
        "avg_confidence":         avg_confidence,       # stored in DB
        "area_percent":           area_percent,         # float if 1 tumor, None if 0 or >1
        "avg_iou":                float(np.mean(iou_scores))  if iou_scores  else 0.0,
        "avg_dice":               float(np.mean(dice_scores)) if dice_scores else 0.0,
        "annotated_image_base64": img_b64,
    }

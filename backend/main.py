import os
from fastapi import FastAPI, Depends, HTTPException, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from supabase import create_client, Client

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import ml_model        # Brain Tumor — Mask R-CNN
import fracture_model  # Fracture   — YOLOv8
import lungs_model     # Lung Tumor  — YOLOv8

os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)

app = FastAPI(title="NeuroByte Flux 2.0 — Medical AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

SUPABASE_URL         = os.getenv("SUPABASE_URL",         "").strip()
SUPABASE_ANON_KEY    = os.getenv("SUPABASE_ANON_KEY",    "").strip()
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "").strip()  # service-role key (for storage)


# ── Load ML models once at startup ────────────────────────────────────────────
@app.on_event("startup")
def startup_event():
    # Brain Tumor Model
    try:
        ml_model.load_model()
    except Exception as e:
        print(f"[startup] ⚠️  Brain tumor model failed to load: {e}")

    # Fracture Model
    try:
        fracture_model.load_model()
    except Exception as e:
        print(f"[startup] ⚠️  Fracture model failed to load: {e}")
        print("[startup]    Place fracture_model.pt in the project root folder.")

    # Lungs Model
    try:
        lungs_model.load_model()
    except Exception as e:
        print(f"[startup] ⚠️  Lungs model failed to load: {e}")
        print("[startup]    Place lungs_model.pt in the project root folder.")


# ── Pydantic Models ───────────────────────────────────────────────────────────
class DoctorCreate(BaseModel):
    name: str
    hospital: str
    phone: str


# ── Auth helpers ──────────────────────────────────────────────────────────────
def get_token(request: Request) -> str:
    auth_header = request.headers.get("Authorization")
    if not auth_header or not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid or missing token")
    return auth_header.split(" ")[1]


def get_supabase_client(token: str) -> Client:
    """Authenticated client for DB queries (uses user JWT)."""
    if not SUPABASE_URL or not SUPABASE_ANON_KEY:
        raise HTTPException(
            status_code=500,
            detail="Server missing SUPABASE_URL or SUPABASE_ANON_KEY",
        )
    client = create_client(SUPABASE_URL, SUPABASE_ANON_KEY)
    # Inject user token for RLS — avoid set_session which needs a refresh token
    client.postgrest.auth(token)
    return client


def get_storage_client():
    """Storage client using service-role key (bypasses RLS — safe on backend).
    Falls back to anon key if service key is not configured."""
    if not SUPABASE_URL:
        return None
    key = SUPABASE_SERVICE_KEY if SUPABASE_SERVICE_KEY else SUPABASE_ANON_KEY
    if not key:
        return None
    return create_client(SUPABASE_URL, key)


@app.get("/{filename}.css")
async def serve_css(filename: str):
    css_path = os.path.join("static", f"{filename}.css")
    if os.path.exists(css_path):
        return FileResponse(css_path)
    raise HTTPException(status_code=404, detail="CSS not found")

@app.get("/{filename}.js")
async def serve_js(filename: str):
    js_path = os.path.join("static", f"{filename}.js")
    if os.path.exists(js_path):
        return FileResponse(js_path)
    raise HTTPException(status_code=404, detail="JS not found")

# ── Page Routes ───────────────────────────────────────────────────────────────
def _ctx(request: Request) -> dict:
    return {
        "request":           request,
        "supabase_url":      SUPABASE_URL,
        "supabase_anon_key": SUPABASE_ANON_KEY,
    }

@app.get("/", response_class=HTMLResponse)
async def read_slash(request: Request):
    return templates.TemplateResponse(request=request, name="index.html", context=_ctx(request))

@app.get("/auth", response_class=HTMLResponse)
async def read_auth(request: Request):
    return templates.TemplateResponse(request=request, name="auth.html", context=_ctx(request))

@app.get("/dashboard", response_class=HTMLResponse)
async def read_dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="dashboard.html", context=_ctx(request))

@app.get("/scanner", response_class=HTMLResponse)
async def read_main(request: Request):
    # This is the new "Upload Scan" page
    return templates.TemplateResponse(request=request, name="main.html", context=_ctx(request))

@app.get("/ai-chatbot", response_class=HTMLResponse)
async def read_chatbot(request: Request):
    # The new AI Chatbot page
    return templates.TemplateResponse(request=request, name="ai-chatbot.html", context=_ctx(request))


# ── Doctor Profile ────────────────────────────────────────────────────────────
@app.post("/create-doctor")
def create_doctor(payload: DoctorCreate, token: str = Depends(get_token)):
    try:
        supabase  = get_supabase_client(token)
        user_res  = supabase.auth.get_user(token)
        if not user_res or not user_res.user:
            raise HTTPException(status_code=401, detail="Unauthorized")
        doctor_id = user_res.user.id

        existing = (
            supabase.table("doctors")
            .select("id").eq("id", doctor_id).limit(1).execute()
        )
        if existing.data:
            return {"status": "exists", "doctor_id": doctor_id}

        supabase.table("doctors").insert({
            "id":       doctor_id,
            "name":     payload.name,
            "hospital": payload.hospital,
            "phone":    payload.phone,
        }).execute()
        return {"status": "created", "doctor_id": doctor_id}

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ── Unified AI Scan Endpoint ──────────────────────────────────────────────────
@app.post("/scan")
async def run_scan(
    image:          UploadFile = File(...),
    patient_name:   str        = Form(...),
    model_type:     str        = Form("brain"),
    notes:          str        = Form(""),
    patient_age:    str        = Form(""),   # optional — "" if not provided
    patient_gender: str        = Form(""),   # optional — "" if not provided
    token:          str        = Depends(get_token),
):
    """
    Upload a medical image → run AI model → save to Supabase → return results.

    model_type: "brain"    → Mask R-CNN Brain Tumor Detector
                "fracture" → YOLOv8 Fracture Detector

    Returns JSON:
    {
        "model_type": str,
        "detection_count": int,
        "result": str,
        "confidences": [float, ...],
        "avg_confidence": float,
        "area_percent": float | null,
        "avg_iou": float,
        "avg_dice": float,
        "annotated_image_base64": str,
        "scan_id": str | null
    }
    """
    # ── Select model ──────────────────────────────────────────────────────────
    if model_type == "fracture":
        if fracture_model._model is None:
            raise HTTPException(
                status_code=503,
                detail="Fracture model not loaded. Place fracture_model.pt in the project root."
            )
        infer_fn = fracture_model.run_inference
    elif model_type == "lungs":
        if lungs_model._model is None:
            raise HTTPException(
                status_code=503,
                detail="Lungs model not loaded. Place lungs_model.pt in the project root."
            )
        infer_fn = lungs_model.run_inference
    else:
        if ml_model._model is None:
            raise HTTPException(
                status_code=503,
                detail="Brain tumor model not loaded. Check tumor_model.pt.zip in project root."
            )
        infer_fn = ml_model.run_inference

    # ── Authenticate ──────────────────────────────────────────────────────────
    supabase  = get_supabase_client(token)
    user_res  = supabase.auth.get_user(token)
    if not user_res or not user_res.user:
        raise HTTPException(status_code=401, detail="Unauthorized")
    doctor_id = user_res.user.id

    # ── Read image bytes ──────────────────────────────────────────────────────
    image_bytes = await image.read()

    # ── Run inference ─────────────────────────────────────────────────────────
    try:
        result = infer_fn(image_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")

    # ── Upsert patient record ─────────────────────────────────────────────────
    patient_id = None
    try:
        existing_patient = (
            supabase.table("patients")
            .select("id")
            .eq("doctor_id", doctor_id)
            .eq("name", patient_name)
            .limit(1)
            .execute()
        )
        if existing_patient.data:
            patient_id = existing_patient.data[0]["id"]
        else:
            new_patient_row = {"doctor_id": doctor_id, "name": patient_name}
            if patient_age.strip():
                try:
                    new_patient_row["age"] = int(patient_age.strip())
                except ValueError:
                    pass
            if patient_gender.strip():
                new_patient_row["gender"] = patient_gender.strip()
            new_patient = (
                supabase.table("patients")
                .insert(new_patient_row)
                .execute()
            )
            patient_id = new_patient.data[0]["id"]
    except Exception as e:
        print(f"[scan] Patient upsert failed: {e}")

    # ── Upload images to Supabase Storage ────────────────────────────────────
    import base64 as _b64, uuid as _uuid
    BUCKET   = os.getenv("SUPABASE_STORAGE_BUCKET", "scans")
    file_uid = _uuid.uuid4().hex
    ext      = (image.filename or "scan.jpg").rsplit(".", 1)[-1].lower()
    if ext not in ("jpg", "jpeg", "png", "bmp", "tiff", "webp"):
        ext = "jpg"

    image_url           = f"no-storage/{file_uid}.{ext}"  # fallback
    processed_image_url = ""
    storage_client = get_storage_client()
    if storage_client is None:
        print("[scan] Storage skipped — no Supabase URL/key configured")
    else:
        try:
            bucket    = storage_client.storage.from_(BUCKET)
            orig_path = f"{doctor_id}/{file_uid}_original.{ext}"
            ct        = image.content_type or f"image/{ext}"
            bucket.upload(
                path=orig_path,
                file=image_bytes,
                file_options={"content-type": ct, "upsert": "true"},
            )
            image_url = storage_client.storage.from_(BUCKET).get_public_url(orig_path)

            ann_bytes = _b64.b64decode(result["annotated_image_base64"])
            ann_path  = f"{doctor_id}/{file_uid}_annotated.png"
            bucket.upload(
                path=ann_path,
                file=ann_bytes,
                file_options={"content-type": "image/png", "upsert": "true"},
            )
            processed_image_url = storage_client.storage.from_(BUCKET).get_public_url(ann_path)
            print(f"[scan] ✅ Storage upload OK — {orig_path}")
        except Exception as e:
            print(f"[scan] ❌ Storage upload failed: {type(e).__name__}: {e}")

    # ── Save scan to DB (matches actual schema) ───────────────────────────────
    scan_id = None
    if patient_id:
        try:
            scan_row = {
                "doctor_id":           doctor_id,
                "patient_id":          patient_id,
                "image_url":           image_url,
                "processed_image_url": processed_image_url or None,
                "scan_type":           model_type,
                "result":              result["result"],
                "confidence":          round(float(result["avg_confidence"]), 6),
                "notes":               notes.strip() or None,
            }
            scan_res = supabase.table("scans").insert(scan_row).execute()
            if scan_res.data:
                scan_id = scan_res.data[0].get("id")
        except Exception as e:
            print(f"[scan] DB insert failed: {e}")
    else:
        print("[scan] Skipping DB insert — patient_id is None")

    return JSONResponse({
        **result,
        "model_type":           model_type,
        "image_url":            image_url,
        "processed_image_url":  processed_image_url,
        "scan_id":              scan_id,
    })


# ── Model Status Endpoint (for dashboard) ─────────────────────────────────────
@app.get("/model-status")
def model_status():
    return {
        "brain_tumor":  ml_model._model is not None,
        "fracture":     fracture_model._model is not None,
        "lungs":        lungs_model._model is not None,
    }



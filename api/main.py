"""
CropAI - Production-Ready FastAPI Backend with MongoDB
=====================================================
This is a COMPLETE main.py with MongoDB integration.
Replace your existing D:\\crop-disease-mlops\\api\\main.py with this file.

REQUIREMENTS:
1. Install pymongo: pip install pymongo --break-system-packages
2. Place database.py in same folder as main.py
3. Run: uvicorn api.main:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel
from typing import Literal, Optional
from datetime import datetime
from PIL import Image
import numpy as np
import io
import json
import os
import time
import sys
import os

# Add current directory to Python path (so database.py can be imported)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# MongoDB imports
from database import (
    init_mongodb, create_user, get_user, update_user, verify_password,
    save_prediction, get_user_history, get_all_predictions, get_statistics
)
from security import get_setting
import v1_model

# Model used when a request does not choose one: MODEL_VERSION=v0 (default) or v1.
MODEL_VERSION = get_setting("MODEL_VERSION", "v0").lower()
if MODEL_VERSION not in ("v0", "v1"):
    raise ValueError(f"MODEL_VERSION must be v0 or v1, not {MODEL_VERSION!r}")

# ═══════════════ APP INITIALIZATION ═══════════════
app = FastAPI(title="CropAI API", version="2.0", description="Disease Detection with MongoDB")

# CORS - allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Thumbnails of the v1 similar cases
if os.path.isdir(v1_model.THUMBS_DIR):
    app.mount(v1_model.THUMBS_URL, StaticFiles(directory=v1_model.THUMBS_DIR), name="v1_thumbs")

# ═══════════════ GLOBAL VARIABLES ═══════════════
model = None
model_load_attempted = False
class_names = []
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "crop_disease_model.h5")
CLASSES_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "class_names.json")


# ═══════════════ STARTUP EVENT ═══════════════
@app.on_event("startup")
async def startup_event():
    print("🚀 Starting CropAI API...")
    
    # Initialize MongoDB
    print("📊 Initializing MongoDB...")
    init_mongodb()
    
    # Only the default model is loaded here; the other one loads if a request asks for it
    if MODEL_VERSION == "v0":
        load_v0_model()
    else:
        print("🧠 Loading AI model v1...")
        try:
            v1_model.load()
            print("✅ Model v1 and similar-cases index loaded successfully!")
        except Exception as e:
            print(f"❌ Model loading error: {e}")
            import traceback
            traceback.print_exc()


def read_v0_class_names():
    """Read class_names.json: a list, {"Class1": 0, ...} or {"0": "Class1", ...}."""
    with open(CLASSES_PATH, 'r') as f:
        class_data = json.load(f)
    if isinstance(class_data, list):
        return class_data
    names = [None] * len(class_data)
    for key, value in class_data.items():
        if isinstance(value, int):
            names[value] = key
        else:
            names[int(key)] = value
    return names


def load_v0_model():
    """Load the v0 Keras model. TensorFlow is imported here so that v1 never needs it."""
    global model, class_names, model_load_attempted
    model_load_attempted = True
    import tensorflow as tf
    
    # Load model
    print("🧠 Loading AI model...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Model loaded successfully!")
        
        # Load class names from class_names.json
        class_names = read_v0_class_names()
        
        print(f"✅ Total classes loaded: {len(class_names)}")
        print(f"First 5 classes: {class_names[:5]}")
    except Exception as e:
        print(f"❌ Model loading error: {e}")
        import traceback
        traceback.print_exc()


# ═══════════════ PYDANTIC MODELS ═══════════════
class UserCreate(BaseModel):
    name: str
    email: str
    password: str
    phone: Optional[str] = ""
    authMethod: Optional[str] = "email"
    avatar: Optional[str] = ""
    isPro: Optional[bool] = True
    proPlan: Optional[str] = "trial"
    proTrialEnd: Optional[str] = None


class UserLogin(BaseModel):
    email: str
    password: str


class UserUpdate(BaseModel):
    name: Optional[str] = None
    phone: Optional[str] = None
    isPro: Optional[bool] = None
    proPlan: Optional[str] = None
    proTrialEnd: Optional[str] = None
    proEndDate: Optional[str] = None
    proStartDate: Optional[str] = None
    settings: Optional[dict] = None
    avatar: Optional[str] = None
    paymentMethod: Optional[str] = None
    lastPayment: Optional[dict] = None


class PredictionSave(BaseModel):
    user_email: str
    plant: str
    disease: str
    confidence: str
    status: str  # 'healthy' or 'diseased'
    image_name: Optional[str] = ""
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    location: Optional[str] = ""
    response_time: Optional[float] = None


# ═══════════════ ROOT ENDPOINTS ═══════════════
@app.get("/")
async def root():
    return {
        "message": "🌿 CropAI API v2.0",
        "status": "running",
        "endpoints": {
            "predict": "/predict",
            "users": "/api/users/*",
            "predictions": "/api/predictions/*",
            "stats": "/api/statistics",
            "docs": "/docs"
        }
    }


@app.get("/health")
async def health():
    loaded = v1_model.is_loaded() if MODEL_VERSION == "v1" else model is not None
    return {"status": "ok", "model_loaded": loaded}


@app.get("/classes")
async def get_classes(model_version: Optional[Literal["v0", "v1"]] = Query(None, alias="model")):
    """Supported classes: 38 for v0, 71 for v1."""
    if (model_version or MODEL_VERSION) == "v1":
        names = v1_model.class_names()
    else:
        names = class_names if MODEL_VERSION == "v0" else read_v0_class_names()
    return {"classes": names, "total": len(names)}


@app.get("/stats")
async def get_stats_old(model_version: Optional[Literal["v0", "v1"]] = Query(None, alias="model")):
    """Model figures. The v0 reply is the original one, kept for compatibility."""
    if (model_version or MODEL_VERSION) == "v1":
        return v1_model.stats()
    return {
        "total_classes": len(class_names if MODEL_VERSION == "v0" else read_v0_class_names()),
        "accuracy": "97.76%",
        "model": "EfficientNetB0",
        "response_time": "0.098s"
    }


# ═══════════════ PREDICTION ENDPOINT ═══════════════
@app.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...),
    model_version: Optional[Literal["v0", "v1"]] = Query(None, alias="model"),
):
    """Disease detection endpoint. ?model=v0 or ?model=v1 overrides MODEL_VERSION for one request."""
    if (model_version or MODEL_VERSION) == "v1":
        return await run_in_threadpool(predict_v1, await file.read(), str(request.base_url))
    
    try:
        if not model_load_attempted:
            load_v0_model()
        start_time = time.time()
        
        # Read and process image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image = image.resize((224, 224))
        img_array = np.array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # Predict
        predictions = model.predict(img_array, verbose=0)
        predicted_class_idx = int(np.argmax(predictions[0]))
        confidence = float(predictions[0][predicted_class_idx]) * 100
        
        # Safety check
        if predicted_class_idx >= len(class_names):
            return {"status": "error", "message": f"Index {predicted_class_idx} out of range (max: {len(class_names)})"}
        
        # Parse class name
        class_name = class_names[predicted_class_idx]
        if class_name is None:
            return {"status": "error", "message": f"Class name not found for index {predicted_class_idx}"}
        
        # Split plant___disease
        parts = class_name.split('___')
        plant = parts[0].replace('_', ' ') if len(parts) > 0 else "Unknown"
        disease_raw = parts[1].replace('_', ' ') if len(parts) > 1 else class_name
        
        # Determine if healthy
        is_healthy = "healthy" in disease_raw.lower()
        health_status = "Healthy" if is_healthy else "Diseased"
        disease_clean = "Healthy" if is_healthy else disease_raw
        
        response_time = time.time() - start_time
        
        # Build response (matching original format)
        result = {
            "status": "success",
            "plant": plant,
            "disease": disease_clean,
            "health_status": health_status,
            "confidence": f"{confidence:.2f}%",
            "raw_class": class_name,
            "response_time": f"{response_time:.3f}s"
        }
        
        # Add recommendation if diseased
        if not is_healthy:
            result["recommendation"] = get_recommendation(plant, disease_raw)
        
        # Save to MongoDB
        try:
            save_prediction({
                "user_email": "anonymous",
                "plant": plant,
                "disease": disease_clean,
                "confidence": result["confidence"],
                "status": "healthy" if is_healthy else "diseased",
                "response_time": response_time
            })
        except Exception as e:
            print(f"MongoDB save error (non-critical): {e}")
        
        return result
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}


def predict_v1(contents, base_url):
    """v1 prediction. Runs in a worker thread because it blocks."""
    try:
        start_time = time.time()
        result = v1_model.predict(Image.open(io.BytesIO(contents)), base_url)
        response_time = time.time() - start_time
        result["response_time"] = f"{response_time:.3f}s"
        
        # Save to MongoDB, as v0 does, but only a confident diagnosis
        if result["diagnosis_status"] == "ok":
            try:
                save_prediction({
                    "user_email": "anonymous",
                    "plant": result["plant"],
                    "disease": result["disease"],
                    "confidence": result["confidence"],
                    "status": result["health_status"].lower(),
                    "response_time": response_time
                })
            except Exception as e:
                print(f"MongoDB save error (non-critical): {e}")
        
        return result
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e), "model_version": "v1"}


def get_recommendation(plant, disease):
    """Get treatment recommendation based on disease"""
    # Default recommendations
    recommendations = {
        "apple": {"medicine": "Captan 50 WP", "dosage": "2g per litre", "frequency": "Every 10-14 days"},
        "tomato": {"medicine": "Mancozeb 75% WP", "dosage": "2g per litre", "frequency": "Every 7-10 days"},
        "potato": {"medicine": "Chlorothalonil 75% WP", "dosage": "2g per litre", "frequency": "Every 7 days"},
        "corn": {"medicine": "Propiconazole 25% EC", "dosage": "1ml per litre", "frequency": "Every 14 days"},
        "grape": {"medicine": "Copper Sulfate 25% WP", "dosage": "3g per litre", "frequency": "Every 10 days"},
        "default": {"medicine": "Mancozeb 75% WP", "dosage": "2g per litre", "frequency": "Every 7-10 days"}
    }
    
    plant_lower = plant.lower()
    for key in recommendations:
        if key in plant_lower:
            return recommendations[key]
    return recommendations["default"]


# ═══════════════ USER ENDPOINTS (MongoDB) ═══════════════

@app.post("/api/users/signup")
async def signup(user: UserCreate):
    """Create a new user account"""
    try:
        result = create_user(user.dict())
        if result and "error" not in result:
            return {"status": "success", "user": result}
        # [DB FIX] Only "email already registered" keeps the old reply. Any other failure
        # (database down, write error) is a real server problem: answer HTTP 503, not a fake 200.
        error_text = str(result.get("error", "")) if result else ""
        if result and ("exists" in error_text or "E11000" in error_text):
            return {"status": "error", "message": error_text}
        return JSONResponse(status_code=503, content={"status": "error", "message": "Database unavailable, please try again later"})
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/api/users/login")
async def login(credentials: UserLogin):
    """Login user"""
    try:
        if verify_password(credentials.email, credentials.password):
            user = get_user(credentials.email)
            update_user(credentials.email, {"lastLogin": datetime.utcnow().isoformat()})
            return {"status": "success", "user": user}
        return {"status": "error", "message": "Invalid email or password"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/users/{email}")
async def get_user_endpoint(email: str):
    """Get user details"""
    try:
        user = get_user(email)
        if user:
            return {"status": "success", "user": user}
        return {"status": "error", "message": "User not found"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.put("/api/users/{email}")
async def update_user_endpoint(email: str, updates: UserUpdate):
    """Update user details"""
    try:
        update_data = {k: v for k, v in updates.dict().items() if v is not None}
        result = update_user(email, update_data)
        return {"status": "success", "result": result}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/api/users/google-signin")
async def google_signin(user: UserCreate):
    """Google OAuth signin/signup"""
    try:
        existing = get_user(user.email)
        if existing:
            update_user(user.email, {"lastLogin": datetime.utcnow().isoformat()})
            return {"status": "success", "user": existing, "isNew": False}
        else:
            user_data = user.dict()
            user_data["authMethod"] = "google"
            result = create_user(user_data)
            return {"status": "success", "user": result, "isNew": True}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ═══════════════ PREDICTION HISTORY ENDPOINTS ═══════════════

@app.post("/api/predictions/save")
async def save_prediction_endpoint(prediction: PredictionSave):
    """Save a disease prediction to history"""
    try:
        result = save_prediction(prediction.dict())
        return {"status": "success", "result": result}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/predictions/history/{email}")
async def get_history_endpoint(email: str, limit: int = 50):
    """Get user prediction history"""
    try:
        history = get_user_history(email, limit)
        return {"status": "success", "history": history, "count": len(history)}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/predictions/outbreak")
async def get_outbreak_endpoint(limit: int = 200):
    """Get all predictions for outbreak map"""
    try:
        predictions = get_all_predictions(limit)
        return {"status": "success", "predictions": predictions, "count": len(predictions)}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.get("/api/statistics")
async def get_stats_mongodb():
    """Get MongoDB usage statistics"""
    try:
        stats = get_statistics()
        return {"status": "success", "stats": stats}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ═══════════════ CHAT (Gemini proxy) ═══════════════
# [GEMINI FIX] The browser no longer holds the Gemini key. It posts the same body it used to send
# to Gemini; the server adds the key (in a header, never in the URL), picks the model and forwards it.
import socket
import urllib.error
import urllib.request
from fastapi import Response

CHAT_MODELS = ["gemini-2.5-flash-lite", "gemini-flash-latest"]  # tried in this order
CHAT_TIMEOUT_SECONDS = 20
CHAT_MAX_BODY_BYTES = 100 * 1024
_chat_key_missing_logged = False


def _chat_error(status_code, message):
    return JSONResponse(status_code=status_code, content={"status": "error", "message": message})


def _call_gemini(body_bytes, api_key):
    """Blocking call, run in a worker thread. Moves to the next model on 404, 429, 5xx, timeout or network error."""
    for model in CHAT_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        req = urllib.request.Request(
            url, data=body_bytes, method="POST",
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        )
        try:
            with urllib.request.urlopen(req, timeout=CHAT_TIMEOUT_SECONDS) as resp:
                return Response(content=resp.read(), status_code=200, media_type="application/json")
        except urllib.error.HTTPError as e:
            code = e.code
            try:
                reason = e.read().decode("utf-8", "replace")
            except Exception:
                reason = ""
            print(f"⚠️ chat: model {model} failed with HTTP {code}")  # no key, no request text
            # 404: Google does not offer every model to every key (new projects lose the older ones)
            if code in (404, 429) or code >= 500:
                continue
            if code in (401, 403) or "API_KEY_INVALID" in reason:
                return _chat_error(502, "The server's chat key was rejected. Please tell the site owner.")
            if code == 400:
                return _chat_error(400, "The chat request was rejected by the AI service.")
            return _chat_error(502, f"The AI service returned an error (HTTP {code}).")
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as e:
            print(f"⚠️ chat: model {model} failed: {type(e).__name__} ({getattr(e, 'reason', e)})")
            continue
    return _chat_error(502, "The AI service is not responding right now. Please try again in a moment.")


@app.post("/api/chat")
async def chat(request: Request):
    """Forward a Gemini generateContent body to Gemini using the server's own key."""
    global _chat_key_missing_logged
    try:
        declared = int(request.headers.get("content-length", "0"))
    except ValueError:
        declared = 0
    if declared > CHAT_MAX_BODY_BYTES:
        return _chat_error(413, "Request too large")
    body_bytes = await request.body()
    if len(body_bytes) > CHAT_MAX_BODY_BYTES:
        return _chat_error(413, "Request too large")
    try:
        parsed = json.loads(body_bytes)
    except ValueError:
        return _chat_error(400, "Request body must be a JSON object")
    if not isinstance(parsed, dict):
        return _chat_error(400, "Request body must be a JSON object")

    api_key = get_setting("GEMINI_API_KEY")
    if not api_key:
        if not _chat_key_missing_logged:
            print("❌ chat: GEMINI_API_KEY is not set (add it to .env or the environment) - /api/chat is disabled")
            _chat_key_missing_logged = True
        return _chat_error(503, "Chat is not configured on the server")

    return await run_in_threadpool(_call_gemini, body_bytes, api_key)


# ═══════════════ RUN SERVER ═══════════════
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

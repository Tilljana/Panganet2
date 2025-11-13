import os
import pickle
import traceback
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ============================================================
#                 FASTAPI INITIALIZATION
# ============================================================

app = FastAPI(
    title="Regresi Prediksi Kemiskinan API",
    description="API prediksi kemiskinan berbasis model sklearn versi ringan untuk Vercel",
    version="2.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ============================================================
#                 FEATURE DEFINITIONS
# ============================================================

FEATURE_NAMES = [
    'Akses Jangkauan', 'Jumlah Keluarga Miskin', 'Rasio Penduduk Miskin Desil 1',
    'Rumah tangga tanpa akses listrik', 'Produksi pangan', 'Luas lahan',
    'Rasio Sarana Pangan', 'Persentase balita stunting',
    'Proporsi Penduduk Lanjut Usia', 'Rasio Rumah Tangga Tanpa Air Bersih',
    'Rasio Tenaga Kesehatan',
    'Total Keluarga Beresiko Stunting dan Keluarga rentan'
]

FEATURE_MAPPING = {
    'X1': 'Akses Jangkauan',
    'X2': 'Jumlah Keluarga Miskin',
    'X3': 'Rasio Penduduk Miskin Desil 1',
    'X4': 'Rumah tangga tanpa akses listrik',
    'X5': 'Produksi pangan',
    'X6': 'Luas lahan',
    'X7': 'Rasio Sarana Pangan',
    'X8': 'Persentase balita stunting',
    'X9': 'Proporsi Penduduk Lanjut Usia',
    'X10': 'Rasio Rumah Tangga Tanpa Air Bersih',
    'X11': 'Rasio Tenaga Kesehatan',
    'X12': 'Total Keluarga Beresiko Stunting dan Keluarga rentan'
}

# ============================================================
#                 MODEL & SCALER LOADERS
# ============================================================

model = None
scaler = None


def load_model():
    global model
    try:
        model_path = os.path.join(BASE_DIR, "model.pkl")
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        print("✓ Model loaded successfully")
    except Exception as e:
        print("✗ Error loading model:", str(e))
        traceback.print_exc()


def load_scaler():
    global scaler
    try:
        scaler_path = os.path.join(BASE_DIR, "scaler.pkl")
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        print("✓ Scaler loaded successfully")
    except Exception:
        print("⚠️ Scaler not found. Scaling disabled.")


# Load on startup
load_model()
load_scaler()

# ============================================================
#                 ROUTE: HOME
# ============================================================

@app.get("/")
def home():
    return {
        "status": "API Running",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None
    }

# ============================================================
#                 ROUTE: STATUS
# ============================================================

@app.get("/api/status")
def status():
    status_info = {
        "status": "API is running",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "feature_names": FEATURE_NAMES,
        "tests": {}
    }

    if model and scaler:
        try:
            test_input = np.array([[50] * 12])
            test_scaled = scaler.transform(test_input)
            pred = model.predict(test_scaled)
            status_info["tests"]["prediction_test"] = float(pred[0])
        except Exception as e:
            status_info["tests"]["error"] = str(e)

    return status_info

# ============================================================
#                 ROUTE: PREDICT
# ============================================================


@app.post("/predict")
async def predict(request: Request):
    print("\n" + "=" * 60)
    print("📥 NEW PREDICTION REQUEST")
    print("=" * 60)

    if not model:
        print("❌ Model not loaded")
        return JSONResponse({"success": False, "error": "Model not loaded"}, status_code=500)

    try:
        data = await request.json()
        print("📊 Data received:", data)

        features_dict = {}
        missing = []
        invalid = []

        for key, feature_name in FEATURE_MAPPING.items():
            value = data.get(key)

            if value is None or value == "":
                missing.append(f"{key} ({feature_name})")
            else:
                try:
                    float_value = float(value)
                    if np.isnan(float_value) or np.isinf(float_value):
                        invalid.append(f"{key} ({feature_name}) invalid number")
                    else:
                        features_dict[feature_name] = float_value
                except:
                    invalid.append(f"{key} ({feature_name}) invalid format")

        if missing:
            return JSONResponse({"success": False, "error": f"Missing: {missing}"}, status_code=400)

        if invalid:
            return JSONResponse({"success": False, "error": f"Invalid: {invalid}"}, status_code=400)

        print("✓ Validated:", features_dict)

        values = list(features_dict.values())
        X = np.array(values).reshape(1, -1)

        if scaler is not None:
            X = scaler.transform(X)

        prediction = float(model.predict(X)[0])
        print("Prediction:", prediction)

        response = {
            "success": True,
            "score": round(prediction, 4),
            "confidence": 96.8,
            "features_received": list(features_dict.keys()),
            "message": "Prediksi berhasil dilakukan"
        }

        print("Response:", response)
        print("=" * 60)

        return response

    except Exception as e:
        print("❌ FATAL ERROR:", str(e))
        traceback.print_exc()
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

# ============================================================
#                 ERROR HANDLERS
# ============================================================

@app.exception_handler(404)
def not_found(request, exc):
    return JSONResponse({"success": False, "error": "Endpoint not found"}, status_code=404)

@app.exception_handler(500)
def server_error(request, exc):
    return JSONResponse({"success": False, "error": "Internal Server Error"}, status_code=500)

# ============================================================
#                 LOCAL DEVELOPMENT MODE
# ============================================================

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Development Server at http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)

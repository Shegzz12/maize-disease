import os
import io
import ast
import json
import sqlite3
import urllib.request
import uuid
import time
import logging
import traceback
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template, g
from flask_cors import CORS
import onnxruntime as ort

# =====================================================================
# LOGGING SETUP
# =====================================================================
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("maize-app")
logging.getLogger("PIL").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)


@app.before_request
def _log_request_start():
    g._start_time = time.time()
    logger.info(
        "--> %s %s | remote=%s | content-type=%s | content-length=%s",
        request.method, request.path, request.remote_addr,
        request.content_type, request.content_length or 0,
    )


@app.after_request
def _log_request_end(response):
    duration_ms = (time.time() - getattr(g, "_start_time", time.time())) * 1000
    logger.info("<-- %s %s | status=%s | %.1fms",
                request.method, request.path, response.status_code, duration_ms)
    return response


@app.errorhandler(Exception)
def _log_unhandled_exception(e):
    logger.error("UNHANDLED EXCEPTION on %s %s", request.method, request.path)
    logger.error(traceback.format_exc())
    return jsonify({"success": False, "error": f"Internal server error: {e}"}), 500


# =====================================================================
# CONFIGURATION
# =====================================================================
HF_BASE = "https://huggingface.co/Samson123Ade/maize-infection-detection/resolve/main/"

MODEL_LOCAL_PATHS = {
    "gate": "gate_model.onnx",
    "disease": "disease_v2_best.onnx",
    "pest": "pest_best.onnx",
}
MODEL_URLS = {key: HF_BASE + name for key, name in MODEL_LOCAL_PATHS.items()}

DB_PATH = "database.db"
IMAGE_SIZE = 224
UPLOAD_FOLDER = "static/images"

# Model class names that mean "nothing wrong" (compared in lower case)
HEALTHY_LABELS = {"healthy", "no_disease", "no_pest"}

# Gate model: class 0 = maize, class 1 = out_of_bounds
GATE_MAIZE_INDEX = 0
GATE_CONFIDENCE_THRESHOLD = 50.0

sessions = {"gate": None, "disease": None, "pest": None}
PEST_CATEGORY_MAP = {}
DISEASE_CATEGORY_MAP = {}


# =====================================================================
# 1. DATABASE INITIALIZATION
# =====================================================================
def init_db():
    logger.info("Initializing database at '%s' (exists=%s)", DB_PATH, os.path.exists(DB_PATH))
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            source TEXT,
            detection_type TEXT,
            problem TEXT,
            confidence REAL,
            cultural_biological TEXT,
            chemical_direct TEXT,
            image_path TEXT
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            source TEXT,
            image_path TEXT,
            disease_problem TEXT,
            disease_confidence REAL,
            disease_is_healthy INTEGER,
            disease_cultural_biological TEXT,
            disease_chemical_direct TEXT,
            pest_problem TEXT,
            pest_confidence REAL,
            pest_is_healthy INTEGER,
            pest_cultural_biological TEXT,
            pest_chemical_direct TEXT,
            gate_confidence REAL
        )
    ''')

    # One-time migration of legacy disease/pest rows into assessments
    cursor.execute("SELECT COUNT(*) FROM assessments")
    if cursor.fetchone()[0] == 0:
        cursor.execute('''
            SELECT timestamp, source, image_path,
                   MAX(CASE WHEN detection_type = 'disease' THEN problem END),
                   MAX(CASE WHEN detection_type = 'disease' THEN confidence END),
                   MAX(CASE WHEN detection_type = 'disease' THEN cultural_biological END),
                   MAX(CASE WHEN detection_type = 'disease' THEN chemical_direct END),
                   MAX(CASE WHEN detection_type = 'pest' THEN problem END),
                   MAX(CASE WHEN detection_type = 'pest' THEN confidence END),
                   MAX(CASE WHEN detection_type = 'pest' THEN cultural_biological END),
                   MAX(CASE WHEN detection_type = 'pest' THEN chemical_direct END)
            FROM predictions
            WHERE image_path IS NOT NULL AND image_path != ''
              AND detection_type IN ('disease', 'pest')
            GROUP BY image_path, timestamp, source
        ''')
        old_data = cursor.fetchall()
        for row in old_data:
            cursor.execute('''
                INSERT INTO assessments (timestamp, source, image_path,
                    disease_problem, disease_confidence, disease_cultural_biological, disease_chemical_direct,
                    pest_problem, pest_confidence, pest_cultural_biological, pest_chemical_direct)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', row)
        if old_data:
            logger.info("Migrated %d record(s) to assessments table", len(old_data))

    conn.commit()
    conn.close()
    logger.info("Database initialization complete")


# =====================================================================
# 2. CATEGORY MAPPINGS
# =====================================================================
def _load_json_map(filename):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info("Loaded %d entries from %s", len(data), filename)
        return data
    except Exception as e:
        logger.error("Failed to load %s: %s", path, e)
        return {}


def load_categories():
    global PEST_CATEGORY_MAP, DISEASE_CATEGORY_MAP
    PEST_CATEGORY_MAP = _load_json_map("categories.json")
    DISEASE_CATEGORY_MAP = _load_json_map("disease_categories.json")


def get_class_names(sess):
    """Class names that Ultralytics stores inside the ONNX file."""
    raw = sess.get_modelmeta().custom_metadata_map["names"]
    return ast.literal_eval(raw)  # {0: 'grasshopper', ...}


def find_category(category_map, label):
    """Match by class name, not index, so a retrain cannot silently shift advice."""
    wanted = label.strip().lower()
    for entry in category_map.values():
        if entry.get("label", entry.get("problem", "")).strip().lower() == wanted:
            return entry
    return None


def check_categories():
    """Logs loudly at startup if a model class has no JSON entry."""
    for key, category_map in (("disease", DISEASE_CATEGORY_MAP), ("pest", PEST_CATEGORY_MAP)):
        if sessions[key] is None:
            continue
        for label in get_class_names(sessions[key]).values():
            if find_category(category_map, label) is None:
                logger.error("'%s' model class '%s' has NO entry in its JSON file", key, label)


# =====================================================================
# 3. ONNX MODEL LOADER
# =====================================================================
def _get_remote_content_length(url):
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=10) as resp:
            size = resp.headers.get("Content-Length")
            return int(size) if size is not None else None
    except Exception as e:
        logger.warning("Could not check remote size for %s: %s", url, e)
        return None


def load_onnx_model(model_key):
    """Downloads if needed, then caches an ONNX session."""
    if sessions.get(model_key) is not None:
        return sessions[model_key]

    url = MODEL_URLS[model_key]
    local_path = MODEL_LOCAL_PATHS[model_key]
    local_size = os.path.getsize(local_path) if os.path.exists(local_path) else None
    remote_size = _get_remote_content_length(url)

    if local_size is None or (remote_size is not None and remote_size != local_size):
        logger.info("Downloading '%s' model from %s ...", model_key, url)
        try:
            urllib.request.urlretrieve(url, local_path)
        except Exception as e:
            logger.error("Download FAILED for '%s' model: %s", model_key, e)
            raise

    session = ort.InferenceSession(local_path, providers=["CPUExecutionProvider"])
    logger.info("'%s' model ready | input=%s output=%s", model_key,
                session.get_inputs()[0].shape, session.get_outputs()[0].shape)
    sessions[model_key] = session
    return session


def load_all_models():
    for key in ("gate", "disease", "pest"):
        try:
            load_onnx_model(key)
        except Exception as e:
            logger.error("Failed to preload '%s' model: %s", key, e)


# =====================================================================
# 4. PREPROCESSING + INFERENCE
# =====================================================================
def preprocess(image_bytes):
    """Ultralytics classify preprocessing, used by all three models:
    resize the short side to 224, centre crop, scale to [0, 1], NCHW."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    if w <= h:
        new_w, new_h = IMAGE_SIZE, int(IMAGE_SIZE * h / w)
    else:
        new_w, new_h = int(IMAGE_SIZE * w / h), IMAGE_SIZE
    img = img.resize((new_w, new_h), Image.BILINEAR)
    left = int(round((new_w - IMAGE_SIZE) / 2))
    top = int(round((new_h - IMAGE_SIZE) / 2))
    img = img.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr.transpose(2, 0, 1), axis=0)


def predict_probs(model_key, tensor):
    """All three graphs end in Softmax, so the output is already probabilities."""
    sess = load_onnx_model(model_key)
    return sess.run(None, {sess.get_inputs()[0].name: tensor})[0][0]


def run_gate_model(tensor):
    maize_prob = float(predict_probs("gate", tensor)[GATE_MAIZE_INDEX]) * 100
    is_maize = maize_prob >= GATE_CONFIDENCE_THRESHOLD
    logger.info("Gate: is_maize=%s maize_probability=%.2f%%", is_maize, maize_prob)
    return is_maize, round(maize_prob, 2)


def run_classifier(model_key, tensor, category_map):
    probs = predict_probs(model_key, tensor)
    idx = int(np.argmax(probs))
    label = get_class_names(sessions[model_key])[idx]
    entry = find_category(category_map, label) or {}
    result = {
        "class_id": idx,
        "problem": entry.get("problem", label),
        "confidence": round(float(probs[idx]) * 100, 2),
        "is_healthy": label.strip().lower() in HEALTHY_LABELS,
        "cultural_biological": entry.get(
            "cultural_biological", "No advice available. Contact an agricultural extension officer."),
        "chemical_direct": entry.get(
            "chemical_direct", "Do not apply chemicals until the problem is confirmed."),
    }
    logger.info("'%s': class=%d label='%s' confidence=%.2f%%",
                model_key, idx, label, result["confidence"])
    return result


# =====================================================================
# 5. IMAGE SAVING + DB LOGGING
# =====================================================================
def save_image(image_bytes, source="ESP32"):
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    filename = f"{source}_{uuid.uuid4().hex[:8]}_{int(time.time())}.jpg"
    with open(os.path.join(UPLOAD_FOLDER, filename), "wb") as f:
        f.write(image_bytes)
    logger.info("Saved image %s (%d bytes)", filename, len(image_bytes))
    return f"/static/images/{filename}"


def log_assessment(source, disease, pest, image_path=None, gate_confidence=None):
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''
        INSERT INTO assessments (source, image_path,
            disease_problem, disease_confidence, disease_is_healthy, disease_cultural_biological, disease_chemical_direct,
            pest_problem, pest_confidence, pest_is_healthy, pest_cultural_biological, pest_chemical_direct,
            gate_confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (source, image_path,
          disease["problem"], disease["confidence"], int(disease["is_healthy"]),
          disease["cultural_biological"], disease["chemical_direct"],
          pest["problem"], pest["confidence"], int(pest["is_healthy"]),
          pest["cultural_biological"], pest["chemical_direct"],
          gate_confidence))
    conn.commit()
    conn.close()


def log_prediction(source, detection_type, result, image_path=None):
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''
        INSERT INTO predictions (source, detection_type, problem, confidence,
            cultural_biological, chemical_direct, image_path)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (source, detection_type, result["problem"], result["confidence"],
          result["cultural_biological"], result["chemical_direct"], image_path))
    conn.commit()
    conn.close()


# =====================================================================
# STARTUP
# =====================================================================
logger.info("Starting maize detection app | PID=%s", os.getpid())
try:
    init_db()
    load_categories()
    load_all_models()
    check_categories()
except Exception:
    logger.error("STARTUP FAILED")
    logger.error(traceback.format_exc())
    raise


# =====================================================================
# ROUTES
# =====================================================================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "online",
        "gate_model_loaded": sessions["gate"] is not None,
        "disease_model_loaded": sessions["disease"] is not None,
        "pest_model_loaded": sessions["pest"] is not None,
        "database": os.path.exists(DB_PATH),
        "pest_categories_count": len(PEST_CATEGORY_MAP),
        "disease_categories_count": len(DISEASE_CATEGORY_MAP),
    })


@app.route("/api/categories", methods=["GET"])
def get_categories():
    return jsonify({
        "success": True,
        "pest": {"count": len(PEST_CATEGORY_MAP), "categories": PEST_CATEGORY_MAP},
        "disease": {"count": len(DISEASE_CATEGORY_MAP), "categories": DISEASE_CATEGORY_MAP},
    })


def _result_payload(result):
    return {
        "problem": result["problem"],
        "confidence": result["confidence"],
        "is_healthy": result["is_healthy"],
        "solutions": {
            "cultural_biological": result["cultural_biological"],
            "chemical_direct": result["chemical_direct"],
        },
    }


@app.route("/predict", methods=["POST"])
def predict():
    request_id = uuid.uuid4().hex[:8]
    try:
        if "file" in request.files:
            file_bytes = request.files["file"].read()
            source = request.form.get("source", "Web Client")
            prefix = "WebClient"
        else:
            file_bytes = request.data
            source = prefix = "ESP32"

        if not file_bytes:
            return jsonify({"success": False, "error": "No image data received"}), 400

        image_path = save_image(file_bytes, prefix)
        tensor = preprocess(file_bytes)
        is_maize, gate_confidence = run_gate_model(tensor)

        if not is_maize:
            log_prediction(source, "gate_reject", {
                "problem": "No maize detected",
                "confidence": gate_confidence,
                "cultural_biological": "No action needed — no maize plant detected in image.",
                "chemical_direct": "No action needed — no maize plant detected in image.",
            }, image_path)
            return jsonify({
                "success": True,
                "source": source,
                "maize_detected": False,
                "gate_confidence": gate_confidence,
                "message": "No maize detected in the image.",
                "image_path": image_path,
            })

        disease = run_classifier("disease", tensor, DISEASE_CATEGORY_MAP)
        pest = run_classifier("pest", tensor, PEST_CATEGORY_MAP)
        log_assessment(source, disease, pest, image_path, gate_confidence)

        detected_faults = [
            {"type": kind, **{k: r[k] for k in (
                "class_id", "problem", "confidence", "is_healthy",
                "cultural_biological", "chemical_direct")}}
            for kind, r in (("disease", disease), ("pest", pest))
        ]

        return jsonify({
            "success": True,
            "source": source,
            "maize_detected": True,
            "gate_confidence": gate_confidence,
            "image_path": image_path,
            "disease": _result_payload(disease),
            "pest": _result_payload(pest),
            "detected_faults": detected_faults,
        })
    except Exception as e:
        logger.error("[%s] /predict FAILED: %s", request_id, e)
        logger.error(traceback.format_exc())
        return jsonify({"success": False, "error": str(e), "request_id": request_id}), 500


@app.route("/api/latest", methods=["GET"])
def get_latest():
    try:
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute(
            "SELECT id, timestamp, source, detection_type, problem, confidence, "
            "cultural_biological, chemical_direct, image_path FROM predictions ORDER BY id DESC LIMIT 1"
        ).fetchone()
        conn.close()
    except Exception as e:
        logger.error(traceback.format_exc())
        return jsonify({"success": False, "error": str(e)}), 500

    if not row:
        return jsonify({"success": False, "message": "No database records found"}), 404

    return jsonify({
        "success": True,
        "id": row[0],
        "timestamp": row[1],
        "source": row[2],
        "detection_type": row[3],
        "problem": row[4],
        "confidence": row[5],
        "solutions": {"cultural_biological": row[6], "chemical_direct": row[7]},
        "image_path": row[8],
    })


@app.route("/api/history", methods=["GET"])
def get_history():
    try:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute('''
            SELECT id, timestamp, source, image_path,
                   disease_problem, disease_confidence, disease_is_healthy,
                   disease_cultural_biological, disease_chemical_direct,
                   pest_problem, pest_confidence, pest_is_healthy,
                   pest_cultural_biological, pest_chemical_direct,
                   gate_confidence
            FROM assessments
            ORDER BY id DESC LIMIT 20
        ''').fetchall()
        conn.close()
    except Exception as e:
        logger.error(traceback.format_exc())
        return jsonify({"success": False, "error": str(e)}), 500

    keys = ("problem", "confidence", "is_healthy", "cultural_biological", "chemical_direct")
    history = []
    for r in rows:
        disease = dict(zip(keys, r[4:9]))
        pest = dict(zip(keys, r[9:14]))
        disease["is_healthy"] = bool(disease["is_healthy"])
        pest["is_healthy"] = bool(pest["is_healthy"])
        history.append({
            "id": r[0], "timestamp": r[1], "source": r[2], "image_path": r[3],
            "disease": disease, "pest": pest, "gate_confidence": r[14],
        })

    return jsonify({"success": True, "history": history})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

import os
import json
import cv2
import numpy as np
import insightface
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Enable CORS so the github.io frontend can call this backend securely
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Environment variables to be set in Cloud Run
API_KEY = os.environ.get("API_KEY")
if not API_KEY:
    raise RuntimeError("CRITICAL ERROR: API_KEY is missing from environment. Halting to prevent unauthorized access.")

# Initialize InsightFace
face_app = insightface.app.FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(640, 640))

def load_embeddings():
    filepath = "embeddings.json"
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found locally. Returning empty embeddings.")
        return {}
    try:
        with open(filepath, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading local embeddings: {e}")
        return {}

# Load embeddings into memory at startup
enrolled = load_embeddings()

@app.post("/refresh")
async def refresh(x_api_key: str = Header(...)):
    """Hit this endpoint after uploading a new embeddings.json to GCS"""
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
        
    global enrolled
    enrolled = load_embeddings()
    return {"enrolled_count": len(enrolled)}

@app.post("/process")
async def process(file: UploadFile = File(...), x_api_key: str = Header(...)):
    """Upload a group photo here to get attendance matches"""
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

    # Read image buffer directly into OpenCV
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    faces = face_app.get(img)

    # Convert enrolled JSON lists back to numpy arrays for fast math
    ref = {k: np.array(v) for k, v in enrolled.items()}
    
    identified = []
    unidentified = []

    for face in faces:
        bbox = face.bbox.astype(int).tolist()
        best_match = None
        best_score = 0.0

        for name, emb in ref.items():
            # Calculate Cosine Similarity
            score = float(np.dot(face.embedding, emb) / (np.linalg.norm(face.embedding) * np.linalg.norm(emb)))
            if score > best_score:
                best_match = name
                best_score = score

        entry = {"bbox": bbox, "confidence": round(best_score, 3)}

        # 0.5 is a standard threshold, but test this against your group photos
        if best_score > 0.5:
            entry["name"] = best_match
            identified.append(entry)
        else:
            entry["best_guess"] = best_match
            unidentified.append(entry)

    return {
        "total_detected": len(faces),
        "identified_count": len(identified),
        "unidentified_count": len(unidentified),
        "identified": identified,
        "unidentified": unidentified
    }
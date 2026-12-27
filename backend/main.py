import io, uuid, base64
from datetime import datetime, timezone
from typing import List
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sklearn.ensemble import IsolationForest
from skimage.feature import hog
from PIL import Image

app = FastAPI(title="DefectIQ AI API", version="1.0.0", description="Reference-based industrial surface anomaly detection.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
history = []

def decode_image(data: bytes):
    try:
        rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        if min(rgb.shape[:2]) < 64:
            raise ValueError("Image must be at least 64 x 64 pixels.")
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")

def extract_patch_features(image, patch_size=64, stride=32):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    vectors, boxes = [], []
    for y in range(0, max(1, height - patch_size + 1), stride):
        for x in range(0, max(1, width - patch_size + 1), stride):
            patch = gray[y:min(y+patch_size,height), x:min(x+patch_size,width)]
            if min(patch.shape) < 32:
                continue
            patch = cv2.resize(patch, (64, 64))
            vector = hog(patch, orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), feature_vector=True)
            vectors.append(vector)
            boxes.append((x, y, min(x+patch_size,width), min(y+patch_size,height)))
    if not vectors:
        raise HTTPException(status_code=400, detail="Image is too small for patch analysis.")
    return np.asarray(vectors), boxes

@app.get("/")
def root():
    return {"name":"DefectIQ AI API","status":"online","docs":"/docs"}

@app.get("/health")
def health():
    return {"status":"healthy","model":"HOG + IsolationForest","version":"1.0.0"}

@app.get("/history")
def get_history():
    return {"items": history[-20:][::-1]}

@app.post("/analyze")
async def analyze(reference_images: List[UploadFile] = File(...), inspection_image: UploadFile = File(...)):
    if len(reference_images) < 2:
        raise HTTPException(status_code=400, detail="Upload at least two normal reference images.")
    baseline = []
    for upload in reference_images[:12]:
        image = decode_image(await upload.read())
        vectors, _ = extract_patch_features(image)
        baseline.extend(vectors)
    if len(baseline) < 10:
        raise HTTPException(status_code=400, detail="Not enough reference patches. Upload larger images.")
    model = IsolationForest(n_estimators=120, contamination=0.08, random_state=42)
    model.fit(np.asarray(baseline))
    test_image = decode_image(await inspection_image.read())
    vectors, boxes = extract_patch_features(test_image)
    scores = -model.score_samples(vectors)
    anomalous = model.predict(vectors) == -1
    height, width = test_image.shape[:2]
    heat = np.zeros((height, width), dtype=np.float32)
    for score, (x1,y1,x2,y2) in zip(scores, boxes):
        heat[y1:y2, x1:x2] = np.maximum(heat[y1:y2, x1:x2], score)
    heat_u8 = cv2.normalize(heat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    overlay = cv2.addWeighted(test_image, 0.58, cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO), 0.42, 0)
    ok, encoded = cv2.imencode(".jpg", overlay)
    percentage = float(anomalous.mean() * 100)
    severity = "Critical" if percentage >= 25 else "Moderate" if percentage >= 10 else "Low" if percentage > 2 else "Normal"
    result = {
        "id": str(uuid.uuid4())[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": inspection_image.filename,
        "status": "Potential anomaly" if percentage > 2 else "No significant anomaly detected",
        "severity": severity,
        "anomaly_percentage": round(percentage, 2),
        "patches_analyzed": len(vectors),
        "anomalous_patches": int(anomalous.sum()),
        "mean_anomaly_score": round(float(scores.mean()), 4),
        "heatmap": "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode(),
        "method": "HOG patch descriptors + Isolation Forest",
        "note": "Unsupervised reference-based screening prototype. Not a certified industrial inspection system."
    }
    history.append({key:value for key,value in result.items() if key != "heatmap"})
    return result

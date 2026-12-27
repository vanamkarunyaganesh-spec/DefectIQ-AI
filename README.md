# DefectIQ AI

**Reference-based industrial surface anomaly detection using computer vision and unsupervised machine learning.**

DefectIQ is an educational prototype that compares an inspection image against a set of known-good reference images. It extracts local Histogram of Oriented Gradients (HOG) descriptors, fits an Isolation Forest model on reference patches, and visualises unusual regions in an overlay heatmap.

> **Research prototype:** this project is not a certified industrial quality-control system. Its anomaly score is not a calibrated probability of a defect. Use consistent image framing and lighting, and have a qualified person review flagged results.

## Project structure

- `frontend/`: React + Vite inspection dashboard, intended for Vercel.
- `backend/`: FastAPI inference service, intended for Render.
- `backend/render.yaml`: Render Blueprint configuration.

## How it works

1. Upload at least two images of known-good surfaces.
2. Upload the inspection image using similar lighting, scale and framing.
3. The API converts each image into overlapping 64 x 64 grayscale patches.
4. HOG descriptors represent local edge and texture structure.
5. Isolation Forest is fitted to descriptors from normal reference patches.
6. Inspection patches are scored. Unusual patches contribute to the anomaly overlay.
7. The dashboard shows the heatmap, flagged patch count, anomaly area estimate and severity band.

## Technology

- Python, FastAPI and Uvicorn
- OpenCV, scikit-image and Pillow
- NumPy and scikit-learn
- Isolation Forest and HOG descriptors
- React, Vite and Lucide icons
- Render (API) and Vercel (web UI)

## Run locally

### Backend

```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

API docs: http://127.0.0.1:8000/docs

### Frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The frontend defaults to the deployed API at `https://defectiq-ai-api.onrender.com`. Use the **Configure API** control in the dashboard to change the API base URL, or set `VITE_API_URL` before building.

## API

- `GET /`: service information
- `GET /health`: health check
- `GET /history`: recent in-memory summaries
- `POST /analyze`: multipart form with `reference_images` (2 to 12 files) and `inspection_image` (one file)

## Deployment

### Render

Create a Python web service from this repository with:

- Root directory: `backend`
- Build command: `pip install -r requirements.txt`
- Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- Health check path: `/health`

The included `backend/render.yaml` can also be used as a Blueprint.

### Vercel

Import this repository and set:

- Framework: Vite
- Root directory: `frontend`
- Build command: `npm run build`
- Output directory: `dist`
- Install command: `npm install`

Set `VITE_API_URL` to the Render API URL if you want to override the default.

## Evaluation and limitations

This first version is a reference-based anomaly-screening baseline, not a supervised defect classifier. It does not claim a measured accuracy, precision, recall or F1 score because no labelled evaluation dataset has been bundled. The contamination parameter is a modelling assumption, not a measured defect rate. Heatmap values are relative patch anomaly scores, not physical defect segmentation.

For a credible research evaluation, use a documented dataset such as MVTec AD, keep train/test splits separate by object or production batch, and report image-level and pixel-level AUROC plus precision/recall at a stated threshold. Compare against a simple baseline and document failure cases.

## Responsible use

- Do not use the output as the sole basis for safety-critical manufacturing decisions.
- Avoid uploading confidential or personally identifiable images.
- Use reference images captured under comparable conditions.
- Validate on representative labelled data before making performance claims.

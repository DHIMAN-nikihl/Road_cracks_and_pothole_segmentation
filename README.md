# Road Crack and Pothole Segmentation

Web application that detects cracks and potholes in road images using classical
image processing (OpenCV, no machine learning). Users upload a photo and get an
overlay image (red = cracks, yellow = potholes) plus the percentage of the image
covered by each type of damage.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React (Vite), Axios |
| Backend | Python, FastAPI, Uvicorn |
| Image processing | OpenCV, NumPy |
| Testing | pytest, FastAPI TestClient |
| Code quality | Ruff (backend), ESLint (frontend) |

## Project structure

```
backend/
  app/
    main.py                  FastAPI app, CORS, health check
    api/routes.py            POST /api/segment (validation, errors, response)
    services/segmentation.py Image-processing pipeline (no web code)
  scripts/                   Command-line tools for experiments
  tests/                     Unit, integration, edge-case and security tests
frontend/
  src/api/segmentApi.js      All calls to the backend
  src/App.jsx                Upload page and result display
sample_images/               Test photos (not committed results)
docs/                        Design documentation
```

## Setup

Requirements: Python 3.10+, Node.js 18+.

Backend (from `backend/`):

```
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Frontend (from `frontend/`):

```
npm install
npm run dev
```

Open http://localhost:5173/. API docs are at http://localhost:8000/docs.

## How the detection works

1. Resize so the longest side is at most 800 px, convert to grayscale and
   apply a Gaussian blur.
2. **Potholes** are found by two methods whose results are combined:
   - Regions much darker than the median road brightness.
   - The area inside a thick, very dark outline (the rim of a pothole). Thin
     dark lines are removed first, and an outline enclosing many separate cells
     is treated as a crack network and ignored.
3. Candidate regions are kept only if they are large, compact and mostly solid
   (not a network of lines that merely encloses empty space).
4. **Shadow rejection:** each remaining region is kept only if its edge is
   sharp. A pothole has a crisp rim, while a shadow fades out softly.
5. **Cracks** are found with a black-hat transform (thin dark lines),
   thresholded with Otsu's method with a minimum contrast floor, cleaned
   with morphological opening and closing, and filtered by minimum area.
6. Pixels counted as potholes are removed from the crack mask.
7. Red (cracks) and yellow (potholes) are blended over the original image.

All tunable values live in `SegmentationParams` in `segmentation.py`.

## API

`GET /health` returns `{"status": "ok"}`.

`POST /api/segment` accepts `multipart/form-data` with a `file` field
(JPEG or PNG, up to 10 MB). Response:

```json
{
  "crack_percent": 1.5,
  "pothole_percent": 3.2,
  "overlay_png_base64": "..."
}
```

| Status | Meaning |
|---|---|
| 400 | Empty file, or file is not a valid image |
| 413 | File larger than 10 MB |
| 415 | Content type is not JPEG or PNG |
| 422 | The `file` field is missing |

## Tests

From `backend/`:

```
python -m pytest -v
ruff check .
```

Tests use synthetic images generated in code, so no photo files are required.

## Known limitations

- The detector was tuned on a small set of sample photos (one close-up pothole,
  one cracked road, one road with paint markings and shadows, one clean road).
  The shadow-rejection threshold in particular may need adjusting for other
  photos.
- A pothole with a worn or blurry edge may be rejected as a shadow, and a
  hard-edged shadow may be accepted as a pothole.
- A pothole without a dark rim is detected only if it is much darker than the
  surrounding road.
- Rough gravel texture, tree shadows and non-road objects (for example tree
  branches) can produce false crack detections. The method has no concept of
  which part of the image is road.
- Small gaps in a pothole's outline can leave part of it unfilled.
- Results are percentages of image area, not physical measurements.
- Accuracy has not been measured against labelled ground truth, so evaluation
  was visual.

## Possible future work

- Store upload history (for example MongoDB).
- Evaluate against a labelled dataset (precision, recall, IoU).
- Compare with a machine-learning model.


# Road_cracks_and_pothole_segmentation
Digital Image Processing project using React, FastAPI, and OpenCV

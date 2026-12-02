# Architecture and Design Notes

## System overview

```mermaid
flowchart LR
    U[User / Browser] --> F[React frontend]
    F -- "POST /api/segment (image)" --> R[api/routes.py]
    R -- "validated image array" --> S[services/segmentation.py]
    S -- "masks, overlay, percentages" --> R
    R -- "JSON response" --> F
    F --> U
```

## Components and responsibilities

| Component | Responsibility | Does not do |
|---|---|---|
| `App.jsx` | Collect the file, show preview, loading, errors and results | Talk to the server directly |
| `segmentApi.js` | The only place that calls the backend | Any display logic |
| `routes.py` | Validate upload (type, size, decodable), map errors to HTTP codes, encode response | Image processing |
| `segmentation.py` | Detect cracks and potholes on an image array | Know about HTTP, files or the web |
| `SegmentationParams` | Hold and validate every tunable setting | Perform processing |
| `main.py` | Create the app, configure CORS, register routes | Business logic |

## Data flow

1. The user selects a JPEG or PNG in the browser.
2. React sends it as `multipart/form-data` to `POST /api/segment`.
3. The route checks content type, emptiness and size, then decodes the bytes.
4. `segment_road_damage` resizes, detects, and returns a `SegmentationResult`.
5. The route returns the percentages and a base64 PNG overlay.
6. React displays the original and the overlay side by side.

## Design principles applied

| Principle | How it is applied |
|---|---|
| Single responsibility | Each module and helper has one job (route handling, detection, parameters) |
| Separation of concerns | Web layer and image-processing layer are independent |
| Open/closed | New tuning needs only a parameter change, not edits to the logic |
| Dependency direction | `routes.py` depends on `segmentation.py`, never the reverse |
| Immutability | Params and results are frozen dataclasses; input images are never modified |
| Fail fast | Invalid parameters and images are rejected with clear messages |

## Security measures

- Content type is checked, and the bytes must also decode as a real image.
- Uploads are capped at 10 MB, and reading stops at the limit.
- The uploaded filename is never used to build a file path.
- CORS allows only the frontend origins.
- Error messages contain no paths or stack traces.

## Design flaws found and improvements made

| Finding | Improvement |
|---|---|
| Black-hat cannot detect large dark regions, so a synthetic pothole scored 0% (found by testing) | Potholes are now detected as regions much darker than the median road level |
| Clean roads were flagged because Otsu always picks a cutoff | A minimum contrast floor was added |
| Median computed by sorting every pixel | Exact histogram-based median (about 15-20% faster overall) |
| Tunable values scattered in the code | Centralised and validated in `SegmentationParams` |

## Remaining weaknesses and suggested improvements

- The detector is global: a shadow is indistinguishable from a pothole.
  Suggestion: add texture or colour cues, or a trained model.
- No labelled ground truth, so accuracy is not measured.
  Suggestion: annotate a small dataset and report precision, recall and IoU.
- Processing runs synchronously inside the request.
  Suggestion: a job queue if images or traffic grow.
- Parameters are fixed per request.
  Suggestion: expose a few settings (such as `pothole_min_drop`) in the UI.
- Results are not stored.
  Suggestion: add a repository layer (for example MongoDB) behind an interface.
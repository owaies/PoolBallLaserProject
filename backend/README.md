# Pool Ball Identification & Laser Positioning REST API Backend

This is the FastAPI backend for the AI-Based Pool Ball Identification and Laser Positioning System. It loads the YOLOv8 model, correct radial lens distortion, applies homography mapping, and exposes REST endpoints.

---

## Folder Structure

```
backend/
├── app/
│   ├── api/             # API Router endpoints (health, model, detect, mapping, stats, logs)
│   ├── core/            # Configuration setting (config.py)
│   ├── middleware/      # Middleware definitions
│   ├── models/          # Database models (if needed in future)
│   ├── schemas/         # Pydantic schemas (schemas.py)
│   ├── services/        # Service singletons (yolo_service, mapping_service)
│   ├── static/          # Static files served by FastAPI
│   ├── uploads/         # Destination folder for uploaded/annotated images
│   └── main.py          # FastAPI application entry point
├── logs/                # API log files (backend.log)
├── tests/               # Pytest unit tests (test_main.py)
├── .env                 # Local environment configuration file (not committed)
├── .env.example         # Template for environment configuration
├── requirements.txt     # Python backend dependencies
└── README.md
```

---

## Installation & Setup

1. Navigate to the `backend/` directory:
   ```bash
   cd backend
   ```
2. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   # On Windows (PowerShell)
   .\\venv\\Scripts\\Activate.ps1
   # On macOS/Linux
   source venv/bin/activate
   ```
3. Install backend dependencies:
   ```bash
   pip install -r requirements.txt
   ```

   For the optional Roboflow-hosted inference integration, install its additional dependencies:
   ```bash
   pip install -r requirements-roboflow.txt
   ```
4. Copy the environment file template and configure it:
   ```bash
   copy .env.example .env
   ```

### Environment and credentials

- Keep `backend/.env` local. Environment files are ignored by Git; commit only the example template.
- Set `ROBOFLOW_API_KEY` in your local environment only when using the optional Roboflow inference integration. The service does not contain a built-in API key fallback.
- Set `CORS_ORIGINS` to a comma-separated list of exact browser origins, including the deployed frontend origin. The default list is for local development.
- Admin password and JWT signing-key settings are unset by default. If admin authentication is added or enabled, provide strong values through environment variables; do not add credentials to source files.
- If a Roboflow key was previously committed, revoke it in the Roboflow dashboard and create a replacement. Removing a file from the current branch does not erase it from earlier Git history.

## Image upload limits

The image detection and Snooker detection endpoints apply two independent resource limits:

- `MAX_UPLOAD_SIZE` limits the uploaded file size in bytes (10 MB by default). The API reads at most one byte beyond this limit before rejecting the upload.
- `MAX_IMAGE_PIXELS` limits decoded image dimensions (40 megapixels by default). The image header is inspected and verified before its bytes are passed to OpenCV and YOLO.

Both values can be overridden in the local backend environment. Oversized files or images return HTTP 413; malformed or unsupported image content returns HTTP 422. Keep the pixel limit positive and choose a value appropriate for the memory available to the inference worker.

---

## Running the API

Start the development server using Uvicorn:
```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Once running:
* **Interactive API Documentation (Swagger UI):** [http://127.0.0.1:8000/api/docs](http://127.0.0.1:8000/api/docs)
* **ReDoc Documentation:** [http://127.0.0.1:8000/api/redoc](http://127.0.0.1:8000/api/redoc)

---

## Endpoint Details

### 1. Health Status
* **GET `/api/health`**
* **Response Example:**
  ```json
  {
    "status": "healthy",
    "version": "1.0.0",
    "uptime": 234.56,
    "gpu_available": true,
    "current_model": "models/best.pt"
  }
  ```

### 2. Bounding Box & Class Detection
* **POST `/api/detect/image`**
* **Accepts:** `multipart/form-data` with an image file under the `file` field.
* **Response Example:**
  ```json
  {
    "detections": [
      {
        "detection_id": "DET_0001",
        "class_name": "9_ball",
        "confidence": 0.895,
        "xmin": 120.5,
        "ymin": 230.2,
        "xmax": 160.0,
        "ymax": 270.0,
        "center_x": 140.25,
        "center_y": 250.1,
        "width": 39.5,
        "height": 39.8
      }
    ],
    "annotated_image_url": "/api/static/uploads/annotated_my_table.jpg",
    "processing_time": 0.085
  }
  ```

### 3. Coordinate Mapping
* **POST `/api/mapping`**
* **Accepts JSON:**
  ```json
  {
    "pixel_x": 400.0,
    "pixel_y": 300.0
  }
  ```
* **Response Example:**
  ```json
  {
    "world_x": 990.5,
    "world_y": 495.0
  }
  ```

Mapping input coordinates must be finite, non-negative pixel values. Invalid coordinates are rejected with HTTP 422 before the homography calculation runs.

---

## API error responses

Inference, folder-processing, Snooker comparison, coordinate mapping, and model-upload failures return stable client-facing messages. Internal exception text and server filesystem paths are written to backend logs rather than included in API responses. A missing or inaccessible detection folder returns a generic not-found message, and an invalid YOLO model upload returns a validation message without exposing loader internals.

The regression cases for these responses are in `tests/test_api_error_sanitization.py`. Mapping-specific error and input-boundary tests are in `tests/test_mapping_api_validation.py`. Run the focused mapping tests with:

```bash
pytest tests/test_mapping_api_validation.py
```

---

## Running Unit Tests

To execute the Pytest unit testing suite:
```bash
cd backend
pytest tests/
```

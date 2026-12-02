# Hotel Booking Cancellation Predictor

Predicts whether a hotel booking will be cancelled. FastAPI model API + a small web UI.

> Educational demo. The model is trained on an oversampled (balanced) training set,
> so the probabilities are higher than the real cancellation rate.

## Structure
- `notebooks/` – EDA, cleaning, model comparison
- `src/` – `preprocessing.py` and `train.py` (training pipeline)
- `app/` – `main.py` (API, port 8000) and `ui_app.py` + `static/` (UI, port 8001)
- `configs/config.yaml` – data paths, model choice, hyperparameters
- `models/` – the trained pipeline (`hotel_cancellation_pipeline.joblib`)

## Run locally
```bash
pip install -r requirements-full.txt
python src/train.py                      # creates models/hotel_cancellation_pipeline.joblib
uvicorn app.main:app --port 8000         # API  -> http://127.0.0.1:8000/docs
python app/ui_app.py                     # UI   -> http://127.0.0.1:8001
```

## Run with Docker
```bash
docker compose up --build
```
API: http://localhost:8000/docs  |  UI: http://localhost:8001

## Tests
```bash
python check_setup.py
pytest
```

## API
`POST /predict` with `{"features": {...25 features...}}` – see the UI's payload preview for an example.

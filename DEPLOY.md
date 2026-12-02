# Deployment

The project is two services: **api** (FastAPI, port 8000) and **ui** (port 8001, proxies to the API).

## Render (two Web Services, from the GitHub repo)
1. **API**: New → Web Service → Runtime *Docker*, Dockerfile path `./Dockerfile`.
2. **UI**: New → Web Service → Runtime *Docker*, Dockerfile path `./Dockerfile.ui`.
   Add env var `API_TARGET_URL=https://<your-api>.onrender.com/predict`.
Render sets `PORT` automatically; both Dockerfiles read it.

## Single VPS
```bash
git clone <repo> && cd hotel-booking-cancellation
docker compose up -d --build
```

## Notes
- Commit `models/hotel_cancellation_pipeline.joblib` (run `python src/train.py` first, model = XGBoost) – the API image copies it.
- The free tier sleeps after inactivity; the first request can take ~30–60 s.
- If you retrain with a different scikit-learn version, keep `requirements.txt` consistent with it.

"""Quick sanity check before running / deploying:  python check_setup.py"""
import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
required = [
    "app/main.py", "app/ui_app.py", "app/ui_opts_tmp.json", "app/static/index.html",
    "configs/config.yaml", "data/hotel_bookings_sample_20000.csv",
    "src/train.py", "src/preprocessing.py", "Dockerfile", "docker-compose.yml",
    "models/hotel_cancellation_pipeline.joblib",
]
ok = True
for f in required:
    exists = (ROOT / f).exists()
    ok &= exists
    print(("OK      " if exists else "MISSING ") + f)

for pkg in ["fastapi", "uvicorn", "sklearn", "pandas", "joblib", "yaml"]:
    try:
        importlib.import_module(pkg)
        print(f"OK      import {pkg}")
    except ImportError:
        ok = False
        print(f"MISSING package: {pkg}")

print("\nAll good." if ok else "\nFix the items marked MISSING (model: run `python src/train.py`).")

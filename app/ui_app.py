import json
import os
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
OPTIONS_FILE = BASE_DIR / "ui_opts_tmp.json"
API_TARGET_URL = os.getenv("API_TARGET_URL", "http://127.0.0.1:8000/predict")

_main_module = None


def _get_main_module():
    """Lazy-load main.py only if the standalone :8000 API server is not running."""
    global _main_module
    if _main_module is None:
        import main as loaded_main

        _main_module = loaded_main
    return _main_module


def _load_options() -> dict[str, list[str]]:
    if OPTIONS_FILE.exists():
        return json.loads(OPTIONS_FILE.read_text(encoding="utf-8"))

    main_mod = _get_main_module()
    preprocessor = main_mod.pipeline.named_steps["preprocessor"]
    options: dict[str, list[str]] = {}
    for _, trans, cols in preprocessor.transformers_:
        if hasattr(trans, "named_steps") and "onehot" in trans.named_steps:
            encoder = trans.named_steps["onehot"]
            for col, cats in zip(cols, encoder.categories_):
                options[col] = [str(item) for item in cats]
    return options


app = FastAPI(title="Hotel Booking Cancellation UI", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/options")
def get_options():
    return _load_options()


@app.post("/api/predict")
def proxy_predict(payload: dict[str, Any]):
    body = json.dumps(payload).encode("utf-8")
    req = urllib_request.Request(
        API_TARGET_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib_request.urlopen(req, timeout=5) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return {"source": "api:8000", **result}
    except urllib_error.HTTPError as exc:
        detail_text = exc.read().decode("utf-8", errors="replace")
        try:
            detail_json = json.loads(detail_text)
        except json.JSONDecodeError:
            detail_json = {"detail": detail_text}
        raise HTTPException(status_code=exc.code, detail=detail_json.get("detail", detail_json))
    except urllib_error.URLError:
        # Port 8000 is not running; fall back to the local pipeline via main.py
        main_mod = _get_main_module()
        parsed = main_mod.PredictionInput(**payload)
        result = main_mod.predict(parsed)
        return {"source": "local_pipeline", **result}


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8001"))
    print(f"Starting Hotel Booking Cancellation UI at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)

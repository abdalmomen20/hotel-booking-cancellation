import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "hotel_cancellation_pipeline.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run `python src/train.py` first")

SAMPLE = {
    "hotel": "Resort Hotel", "lead_time": 35, "adults": 2, "children": 0, "babies": 0,
    "meal": "Bed and Breakfast", "country": "Portugal", "market_segment": "Online Travel Agent",
    "distribution_channel": "Travel Agent/Tour Operator", "is_repeated_guest": 0,
    "previous_cancellations": 0, "previous_bookings_not_canceled": 0, "reserved_room_type": "A",
    "booking_changes": 0, "deposit_type": "No Deposit", "days_in_waiting_list": 0,
    "customer_type": "Transient", "average_daily_rate": 105.0, "required_car_parking_spaces": 0,
    "total_of_special_requests": 1, "total_nights": 3, "total_guests": 2,
    "stay_cost": 315.0, "adr_per_person": 52.5, "arrival_weekday": 3,
}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app)


def test_home(client):
    assert client.get("/").status_code == 200


def test_predict_ok(client):
    r = client.post("/predict", json={"features": SAMPLE})
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in {"Canceled", "Not Canceled"}
    assert abs(sum(body["probabilities"].values()) - 1) < 0.01


def test_predict_missing_feature(client):
    bad = {k: v for k, v in SAMPLE.items() if k != "lead_time"}
    assert client.post("/predict", json={"features": bad}).status_code == 422


def test_ui_options_file_valid():
    opts = json.loads((ROOT / "app" / "ui_opts_tmp.json").read_text())
    assert "hotel" in opts and "country" in opts

import numpy as np
import pytest


def test_home_page_renders(client):
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert 'id="car-form"' in html
    assert 'data-predict-url="/predict"' in html
    assert "Alfa Romeo" in html


def test_predict_defaults_ok(client, default_payload, meta):
    res = client.post("/predict", json=default_payload)
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert data["notes"] == []
    assert 0 < data["low"] < data["price"] < data["high"]
    assert np.isfinite([data["price"], data["low"], data["high"]]).all()


def test_low_high_use_expm1_on_log_price(client, default_payload, meta):
    data = client.post("/predict", json=default_payload).get_json()
    rmse = meta["metrics"]["rmse_log"]
    log_price = np.log1p(data["price"])
    assert data["low"] == pytest.approx(np.expm1(log_price - rmse), rel=1e-9)
    assert data["high"] == pytest.approx(np.expm1(log_price + rmse), rel=1e-9)


def test_predict_trims_and_normalizes_categorical_strings(client, default_payload):
    canonical = client.post("/predict", json=default_payload).get_json()
    padded = dict(
        default_payload,
        brand="  Toyota ",
        carbody=" Sedan ",
        aspiration=" TURBO ",
        fueltype="  GAS ",
    )
    res = client.post("/predict", json=padded)
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert data["price"] == pytest.approx(canonical["price"], rel=1e-12)


def test_predict_accepts_numeric_strings_with_whitespace(client, default_payload):
    res = client.post("/predict", json=dict(default_payload, horsepower=" 95 "))
    assert res.status_code == 200
    assert res.get_json()["ok"] is True


def test_rejects_unknown_category(client, default_payload):
    res = client.post("/predict", json=dict(default_payload, brand="tesla"))
    assert res.status_code == 400
    data = res.get_json()
    assert data["ok"] is False
    assert data["error_fields"] == ["brand"]
    assert "not a known option" in data["errors"][0]


def test_rejects_missing_fields(client):
    res = client.post("/predict", json={})
    assert res.status_code == 400
    data = res.get_json()
    assert data["ok"] is False
    assert len(data["errors"]) == 24
    assert len(data["error_fields"]) == 24
    assert all("required" in e for e in data["errors"])


def test_rejects_empty_string_field(client, default_payload):
    res = client.post("/predict", json=dict(default_payload, horsepower="   "))
    assert res.status_code == 400
    data = res.get_json()
    assert data["error_fields"] == ["horsepower"]
    assert "required" in data["errors"][0]


def test_rejects_fractional_integer_field(client, default_payload):
    res = client.post("/predict", json=dict(default_payload, horsepower="95.5"))
    assert res.status_code == 400
    data = res.get_json()
    assert data["error_fields"] == ["horsepower"]
    assert "whole number" in data["errors"][0]


def test_rejects_boolean_and_non_numeric(client, default_payload):
    res = client.post("/predict", json=dict(default_payload, citympg=True))
    assert res.status_code == 400
    assert res.get_json()["error_fields"] == ["citympg"]

    res = client.post("/predict", json=dict(default_payload, citympg="fast"))
    assert res.status_code == 400
    assert res.get_json()["error_fields"] == ["citympg"]


def test_rejects_non_object_and_invalid_json(client):
    res = client.post("/predict", json=[1, 2, 3])
    assert res.status_code == 400
    assert len(res.get_json()["errors"]) == 24

    res = client.post("/predict", data="{not json", content_type="application/json")
    assert res.status_code == 400
    assert len(res.get_json()["errors"]) == 24


def test_out_of_range_value_is_accepted_with_note(client, default_payload):
    res = client.post("/predict", json=dict(default_payload, curbweight=9000))
    assert res.status_code == 200
    data = res.get_json()
    assert data["ok"] is True
    assert any("outside the range" in n for n in data["notes"])


def test_get_predict_not_allowed(client):
    assert client.get("/predict").status_code == 405


def test_every_categorical_option_is_accepted(client, default_payload, meta):
    for field, info in meta["categorical"].items():
        for option in info["options"]:
            payload = dict(default_payload, **{field: option})
            res = client.post("/predict", json=payload)
            assert res.status_code == 200, f"{field}={option}: {res.get_json()}"
            assert res.get_json()["ok"] is True


def test_integer_fields_reject_fractions_and_accept_whole_numbers(client, default_payload, meta):
    int_fields = [c for c, i in meta["numeric"].items() if i["is_int"]]
    assert int_fields
    for field in int_fields:
        ok = client.post("/predict", json=dict(default_payload, **{field: 10}))
        # 10 may be outside the range (a note) but must still be accepted
        assert ok.status_code == 200, field
        bad = client.post("/predict", json=dict(default_payload, **{field: 10.5}))
        assert bad.status_code == 400, field
        assert bad.get_json()["error_fields"] == [field]

import shutil
from datetime import date

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ev_tariff import __version__
from ev_tariff.artifacts import LATEST_FILE, load_run
from ev_tariff.config import Config
from ev_tariff.daily import run_daily_job
from ev_tariff.serving import api
from ev_tariff.serving.api import create_app
from ev_tariff.serving.store import DATABASE, TariffStore
from tests.conftest import with_paths

NORMAL, FALLBACK = date(2022, 7, 13), date(2022, 7, 14)
ZONE = 101


@pytest.fixture(scope="module")
def served(finished: Config, tmp_path_factory: pytest.TempPathFactory) -> Config:
    """One normal day and one fallback day published, plus one day in shadow mode."""
    copy = with_paths(finished, finished.paths.raw_dir, tmp_path_factory.mktemp("served"))
    shutil.copytree(finished.paths.processed_dir, copy.paths.processed_dir)
    shutil.copytree(finished.paths.artifacts_dir, copy.paths.artifacts_dir)
    run_daily_job(copy, NORMAL, "publish")
    run_daily_job(copy, FALLBACK, "publish", force_fallback=True)
    run_daily_job(copy, date(2022, 7, 19), "shadow")
    return copy


@pytest.fixture(scope="module")
def client(served: Config) -> TestClient:
    return TestClient(create_app(served))


def test_health(client: TestClient) -> None:
    reply = client.get("/health")
    assert reply.status_code == 200
    assert reply.json() == {"status": "ok", "edition": "remastered", "version": __version__}


def test_ready_names_the_run_and_the_latest_published_day(
    client: TestClient, served: Config
) -> None:
    reply = client.get("/ready")
    assert reply.status_code == 200
    assert reply.json() == {
        "ready": True,
        "latest_published_day": str(FALLBACK),
        "model_run": load_run(served.paths.artifacts_dir).run_id,
        "problems": [],
    }


def test_zone_tariff_matches_the_store(client: TestClient, served: Config) -> None:
    reply = client.get(f"/tariffs/{ZONE}", params={"date": str(NORMAL)})
    assert reply.status_code == 200
    body = reply.json()
    assert set(body) == {
        "zone_id",
        "day",
        "mode",
        "currency",
        "timezone",
        "fallback_triggered",
        "solver_status",
        "average_price",
        "hours",
    }
    assert (body["zone_id"], body["day"], body["mode"]) == (ZONE, str(NORMAL), "publish")
    assert (body["currency"], body["timezone"]) == ("CNY", "Asia/Shanghai")
    assert body["fallback_triggered"] is False and body["solver_status"] == "OPTIMAL"
    assert [hour["hour"] for hour in body["hours"]] == list(range(24))
    stored = TariffStore(served.paths.artifacts_dir / DATABASE, read_only=True)
    rows = stored.zone_day(NORMAL, "publish", ZONE)
    assert [hour["price"] for hour in body["hours"]] == [row["price"] for row in rows]
    assert body["average_price"] == pytest.approx(np.mean([row["price"] for row in rows]))


def test_the_latest_published_day_is_the_default(client: TestClient) -> None:
    body = client.get(f"/tariffs/{ZONE}").json()
    assert body["day"] == str(FALLBACK), "the later shadow day must not be served"
    assert body["fallback_triggered"] is True


def test_shadow_tariffs_are_only_served_on_request(client: TestClient) -> None:
    body = client.get("/tariffs/summary", params={"mode": "shadow"}).json()
    assert (body["day"], body["mode"]) == ("2022-07-19", "shadow")
    missing = client.get(f"/tariffs/{ZONE}", params={"date": "2022-07-19"})
    assert missing.status_code == 404


def test_summary_adds_up(client: TestClient, served: Config) -> None:
    body = client.get("/tariffs/summary", params={"date": str(NORMAL)}).json()
    frame = TariffStore(served.paths.artifacts_dir / DATABASE, read_only=True).day(
        NORMAL, "publish"
    )
    assert body["zones"] == frame["zone_id"].nunique()
    assert body["average_price"] == pytest.approx(frame["price"].mean())
    assert body["lowest_price"] <= body["average_price"] <= body["highest_price"]
    assert np.mean(body["average_price_by_hour"]) == pytest.approx(body["average_price"])
    assert body["expected_energy_kwh"] == pytest.approx(frame["expected_kwh"].sum())
    paid = (frame["price"] * frame["expected_kwh"]).sum() / frame["expected_kwh"].sum()
    assert body["expected_average_price_paid"] == pytest.approx(paid)
    assert body["fallback_triggered"] is False and body["fallback_reason"] is None


def test_summary_explains_a_fallback(client: TestClient) -> None:
    body = client.get("/tariffs/summary", params={"date": str(FALLBACK)}).json()
    assert body["fallback_triggered"] is True
    assert "force-fallback-test" in body["fallback_reason"]


def test_metrics_report_the_jobs_and_their_alerts(client: TestClient) -> None:
    body = client.get("/metrics").json()
    assert body["jobs"] == 3
    assert body["fallback_rate"] == pytest.approx(1 / 3)
    assert body["solve_seconds_p95"] > 0
    assert (body["latest_job_day"], body["latest_job_mode"]) == ("2022-07-19", "shadow")
    assert "fallback_rate" in [alert["check"] for alert in body["alerts"]]


@pytest.mark.parametrize(
    "path",
    [
        "/tariffs/999999",
        f"/tariffs/{ZONE}?date=2021-01-01",
        "/tariffs/summary?date=2021-01-01",
        "/nothing-here",
    ],
)
def test_unknown_things_are_404(client: TestClient, path: str) -> None:
    reply = client.get(path)
    assert reply.status_code == 404
    assert set(reply.json()) == {"detail"}


@pytest.mark.parametrize(
    "path",
    [
        "/tariffs/abc",
        "/tariffs/-1",
        f"/tariffs/{ZONE}?date=yesterday",
        f"/tariffs/{ZONE}?date=2022-02-30",
        "/tariffs/summary?mode=draft",
    ],
)
def test_malformed_requests_are_422(client: TestClient, path: str) -> None:
    assert client.get(path).status_code == 422


@pytest.mark.parametrize("path", ["/health", "/tariffs/summary", f"/tariffs/{ZONE}", "/metrics"])
@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
def test_nothing_can_be_changed(client: TestClient, path: str, method: str) -> None:
    assert getattr(client, method)(path).status_code == 405


def test_without_tariffs_the_api_says_so(finished: Config) -> None:
    client = TestClient(create_app(finished))
    assert client.get("/health").status_code == 200
    for path in ("/tariffs/summary", f"/tariffs/{ZONE}", "/metrics"):
        assert client.get(path).status_code == 503
    reply = client.get("/ready")
    assert reply.status_code == 503
    assert reply.json()["problems"] == ["no published tariff"]


def test_a_damaged_run_is_not_ready(own_run: Config) -> None:
    (own_run.paths.artifacts_dir / LATEST_FILE).write_text("{}", encoding="utf-8")
    reply = TestClient(create_app(own_run)).get("/ready")
    assert reply.status_code == 503
    assert reply.json()["problems"] == ["no intact model run", "no published tariff"]


def test_unexpected_errors_do_not_leak(
    served: Config, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*_: object) -> None:
        raise RuntimeError("secret path /srv/somewhere")

    monkeypatch.setattr(api.TariffStore, "zone_day", broken)
    reply = TestClient(create_app(served)).get(f"/tariffs/{ZONE}")
    assert reply.status_code == 500
    assert reply.json() == {"detail": "Internal error"}
    assert "secret path" in caplog.text, "the full error goes to the log"


def test_the_schema_lists_every_endpoint(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()
    assert set(schema["paths"]) == {
        "/health",
        "/ready",
        "/metrics",
        "/tariffs/summary",
        "/tariffs/{zone_id}",
    }
    assert all(set(methods) == {"get"} for methods in schema["paths"].values())
    assert schema["components"]["schemas"]["ZoneTariff"]["additionalProperties"] is False

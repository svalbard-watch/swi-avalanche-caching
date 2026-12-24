"""main(): the cron job, end to end on the synthetic DEM with NVE and monitoring faked."""

import os
from datetime import UTC, datetime

import pytest
import requests
from conftest import FakeResponse
from test_avalanche_forecast_processing import (
    REGIONS,
    WARNINGS,
    forecasts_payload,
    regions_payload,
)

import main

PING = "https://status.example/heartbeat/key"


@pytest.fixture
def job(workdir, frozen, http, monkeypatch):
    monkeypatch.delenv("SWI_INSTANCE_SERVE_ONLY", raising=False)
    monkeypatch.setenv("SWI_AVALANCHE_MONITORING_ENDPOINT", PING)
    http.routes[REGIONS] = FakeResponse(regions_payload())
    http.routes[WARNINGS] = FakeResponse(forecasts_payload())
    http.routes[PING] = FakeResponse()
    return http


def test_main_publishes_both_days_and_reports(job, workdir):
    main.main()

    for day in (0, 1):
        assert (workdir / "data" / f"avalanche-forecast-{day}" / f"{day}.xml").exists()
        assert (
            workdir / "metadata" / f"avalanche-forecast-{day}" / "legend.json"
        ).exists()
    assert (workdir / "data" / "avalanche-forecast-0" / "0.shp").exists()
    assert not (
        workdir / "data" / "avalanche-forecast-1" / "1.shp"
    ).exists()  # no problems that day
    assert (workdir / "data" / "reload.trigger").exists()
    pings = [c for c in job.calls if c.startswith(PING)]
    assert pings == [f"{PING}/start", PING]


def test_main_reports_a_failure_instead_of_raising(job, workdir):
    job.routes[REGIONS] = FakeResponse(status=502)
    main.main()
    pings = [c for c in job.calls if c.startswith(PING)]
    assert pings == [f"{PING}/start", f"{PING}/fail"]
    assert not (workdir / "data" / "reload.trigger").exists()


def test_main_publishes_while_the_monitoring_service_is_down(job, workdir):
    job.routes[PING] = requests.ConnectionError("monitoring down")
    main.main()
    assert (workdir / "data" / "avalanche-forecast-0" / "0.shp").exists()
    assert (workdir / "data" / "reload.trigger").exists()


def test_touch_creates_then_updates(tmp_path):
    path = tmp_path / "reload.trigger"
    main.touch(path)
    assert path.read_bytes() == b""
    os.utime(path, (0, 0))
    main.touch(path)
    assert datetime.fromtimestamp(path.stat().st_mtime, UTC).year >= 2026

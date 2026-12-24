"""Shared fixtures: a synthetic DEM, a fake HTTP layer and a frozen clock.

The DEM is a 41 x 41 pyramid with 50 m pixels in EPSG:25833 near Longyearbyen. Each of its
four faces slopes at 35 degrees and faces one cardinal direction (N, E, S, W), so slope,
aspect, orientation and elevation filters have known answers.
"""

import io
import zipfile
from datetime import datetime

import numpy as np
import pytest
import rasterio
import requests
from pyproj import Transformer
from rasterio.transform import from_origin

DEM_CRS = "EPSG:25833"
X0, Y0, RES, N = 515000.0, 8682000.0, 50.0, 41
APEX_X, APEX_Y = X0 + 20.5 * RES, Y0 - 20.5 * RES
NOW = datetime(2026, 12, 7, 12, 0, 0)


def pyramid():
    r, c = np.mgrid[0:N, 0:N]
    # 35 m per 50 m pixel: a 0.7 gradient, i.e. a 35 degree slope
    return (1000.0 - 35.0 * np.maximum(abs(r - 20), abs(c - 20))).astype("float32")


def write_dem(path):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=N,
        width=N,
        count=1,
        dtype="float32",
        crs=DEM_CRS,
        transform=from_origin(X0, Y0, RES, RES),
    ) as dst:
        dst.write(pyramid(), 1)


def dem_zip(tmp_path, with_tif=True):
    """The npolar archive: a folder with the GeoTIFF, its metadata and other files."""
    tif = tmp_path / "S0_DTM50.tif"
    write_dem(tif)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        if with_tif:
            zf.write(tif, "NP_S0_DTM50/S0_DTM50.tif")
        zf.writestr("NP_S0_DTM50/S0_DTM50.txt", "metadata")
        zf.writestr("NP_S0_DTM50/README.pdf", "not moved")
    return buffer.getvalue()


def region_polygon(margin=500.0):
    """The DEM extent as NVE sends a region polygon: "lat,lon lat,lon ..."."""
    to_ll = Transformer.from_crs(DEM_CRS, "EPSG:4326", always_xy=True)
    x = (X0 - margin, X0 + N * RES + margin)
    y = (Y0 - N * RES - margin, Y0 + margin)
    ring = [(x[0], y[0]), (x[1], y[0]), (x[1], y[1]), (x[0], y[1]), (x[0], y[0])]
    return " ".join(f"{lat},{lon}" for lon, lat in (to_ll.transform(*p) for p in ring))


class FakeResponse:
    def __init__(self, json_data=None, content=b"", status=200, headers=None):
        self._json = json_data
        self.content = content
        self.status_code = status
        self.headers = headers or {}

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Server Error")

    def iter_content(self, size):
        for i in range(0, len(self.content), size):
            yield self.content[i : i + size]


@pytest.fixture
def http(monkeypatch):
    """Route requests.get by URL substring: http.routes[substring] = response or exception."""

    class Router:
        def __init__(self):
            self.routes = {}
            self.calls = []

        def get(self, url, **kwargs):
            self.calls.append(url)
            for key, response in self.routes.items():
                if key in url:
                    if isinstance(response, Exception):
                        raise response
                    return response
            raise requests.ConnectionError(f"no route for {url}")

    router = Router()
    monkeypatch.setattr(requests, "get", router.get)
    monkeypatch.setattr(requests, "post", router.get)
    return router


@pytest.fixture
def frozen(monkeypatch):
    """Freeze datetime.now() in the forecast module at NOW."""
    from src import avalanche_forecast_processing as afp

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW

    monkeypatch.setattr(afp, "datetime", Frozen)
    return NOW


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Run in tmp_path, with the synthetic DEM already in ./static/maps/managed."""
    managed = tmp_path / "static" / "maps" / "managed"
    managed.mkdir(parents=True)
    write_dem(managed / "DTM50_DEM_S0_DTM50.tif")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def problem(name, expositions, fill=0, e1=0, e2=0):
    return {
        "AvalancheProblemTypeName": name,
        "ValidExpositions": expositions,
        "TriggerSenitivityPropagationDestuctiveSizeText": f"{name} text",
        "AvalCauseName": f"{name} cause",
        "ExposedHeight1": e1,
        "ExposedHeight2": e2,
        "ExposedHeightFill": fill,
    }


def forecast(
    valid_from, published, problems=None, main_text="Wind slabs in lee slopes."
):
    return {
        "ValidFrom": valid_from,
        "ValidTo": valid_from.replace("T00:00:00", "T23:59:59"),
        "NextWarningTime": "2026-12-07T16:00:00",
        "PublishTime": published,
        "DangerLevelName": "3 Considerable",
        "MainText": main_text,
        "AvalancheProblems": problems,
        "AvalancheAdvices": [{"Text": "Keep away from lee slopes."}],
    }

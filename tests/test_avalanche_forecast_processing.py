"""AvalancheForecastProcessing: NVE regions and forecasts (faked HTTP, frozen clock) turned into
per-problem layers clipped to the region, on the synthetic pyramid DEM."""

import json

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import pytest
from conftest import APEX_X, APEX_Y, FakeResponse, forecast, problem, region_polygon
from pyproj import Transformer
from shapely.geometry import MultiPolygon, Point, Polygon

from src.avalanche_forecast_processing import AvalancheForecastProcessing

REGIONS = "api/Region/A"
WARNINGS = "AvalancheWarningByRegion/Detail/3003/2/"
VARSOM_DAY0 = (
    "https://www.varsom.no/en/snow/forecast/warning/Nordenski%C3%B6ld%20Land/2026-12-07"
)

PROBLEMS = [
    problem("Wind slab", "10000000", fill=1, e1=650),  # north, above 650 m
    None,
    problem(
        "Persistent weak layer", "00100000", fill=0, e1=300, e2=500
    ),  # east, all heights
]


def regions_payload():
    return [
        {
            "Id": 3001,
            "Name": "Nord-Spitsbergen",
            "Polygon": ["79.5,14.0 79.6,15.0 79.5,15.0"],
        },
        {"Id": 3003, "Name": "Nordenskiöld Land", "Polygon": [region_polygon()]},
    ]


def forecasts_payload(problems=PROBLEMS):
    return [
        forecast("2026-12-07T00:00:00", "2026-12-06T16:00:00", problems),
        # an update published later for the same day replaces the first one
        forecast("2026-12-07T00:00:00", "2026-12-07T06:30:00", problems),
        # an older one listed later does not
        forecast("2026-12-07T00:00:00", "2026-12-06T08:00:00", None, main_text="old"),
        forecast("2026-12-08T00:00:00", "2026-12-07T06:30:00", None),
    ]


@pytest.fixture
def nve(http):
    http.routes[REGIONS] = FakeResponse(regions_payload())
    http.routes[WARNINGS] = FakeResponse(forecasts_payload())
    return http


@pytest.fixture
def afp(workdir, frozen, monkeypatch):
    monkeypatch.delenv("SWI_INSTANCE_SERVE_ONLY", raising=False)
    return AvalancheForecastProcessing()


@pytest.fixture
def loaded(afp, nve):
    afp.fetch_region_data()
    afp.fetch_forecast_data()
    return afp


@pytest.fixture
def working_get_cmap(monkeypatch):
    """matplotlib >= 3.9 removed plt.cm.get_cmap; put back an equivalent to test the rest."""
    monkeypatch.setattr(
        plt.cm,
        "get_cmap",
        lambda name, n: matplotlib.colormaps[name].resampled(n),
        raising=False,
    )


# --- set-up and small helpers -----------------------------------------------------------------


def test_defaults(afp, workdir):
    assert afp.regions_list == ["3003"]
    assert afp.regions == {"3003": {}}
    assert afp.n_days_forecast == 2
    assert afp.serve_only is False
    assert afp.maps_cache.DEM_path.endswith("DTM50_DEM_S0_DTM50.tif")


@pytest.mark.parametrize("env, arg", [("true", False), (None, True)])
def test_serve_only_skips_processing(workdir, http, monkeypatch, env, arg):
    if env:
        monkeypatch.setenv("SWI_INSTANCE_SERVE_ONLY", env)
    else:
        monkeypatch.delenv("SWI_INSTANCE_SERVE_ONLY", raising=False)
    afp = AvalancheForecastProcessing(regions_list=[3003, 3004], serve_only=arg)
    assert afp.regions_list == ["3003", "3004"]
    assert afp.serve_only is True
    assert afp.process_3003() == -1
    assert http.calls == []


@pytest.mark.parametrize(
    "bits, directions",
    [
        ("00000000", []),
        ("10000001", ["N", "NW"]),
        ("01111110", ["NE", "E", "SE", "S", "SW", "W"]),
    ],
)
def test_binary_to_directions(afp, bits, directions):
    assert afp._binary_to_directions(bits) == directions


def test_binary_to_directions_needs_eight_bits(afp):
    with pytest.raises(RuntimeError, match="Error processing binary string"):
        afp._binary_to_directions("101")


# --- NVE API ---------------------------------------------------------------------------------


def test_fetch_region_data_keeps_the_configured_regions(loaded, nve):
    region = loaded.get_region("3003")
    assert region["name"] == "Nordenskiöld Land"
    lat, lon = region["polygon"][0]
    assert 78 < lat < 79 and 15 < lon < 17
    assert "3001" not in loaded.regions
    assert (
        nve.calls[0]
        == "https://api01.nve.no/hydrology/forecast/avalanche/v6.3.0/api/Region/A"
    )


def test_fetch_forecast_data_keeps_the_latest_forecast_per_day(loaded, nve):
    assert nve.calls[1].endswith(
        "/AvalancheWarningByRegion/Detail/3003/2/2026-12-07/2026-12-09"
    )
    days = loaded.get_region("3003")["forecast"]
    assert sorted(days) == [0, 1]
    assert days[0]["PublishTime"] == "2026-12-07T06:30:00"
    assert days[0]["MainText"] == "Wind slabs in lee slopes."
    assert days[0]["AvalancheProblems"] == PROBLEMS
    assert days[1]["AvalancheProblems"] is None
    assert set(days[0]) == {
        "AvalancheProblems",
        "AvalancheAdvices",
        "ValidFrom",
        "ValidTo",
        "NextWarningTime",
        "PublishTime",
        "DangerLevelName",
        "MainText",
    }


@pytest.mark.parametrize("route", [REGIONS, WARNINGS])
def test_api_errors_are_raised(afp, nve, route):
    nve.routes[route] = FakeResponse(status=500)
    with pytest.raises(
        RuntimeError, match="Error fetching data from API: 500 Server Error"
    ):
        afp.fetch_region_data()
        afp.fetch_forecast_data()


def test_unknown_region(afp):
    assert afp.get_region("9999") is None


# --- clipping --------------------------------------------------------------------------------


def test_clip_keeps_the_part_inside_the_region(afp, workdir):
    shp = afp.maps_cache.get_steepness_contour(25, 65)
    # A region around the northern half of the pyramid only
    to_ll = Transformer.from_crs("EPSG:25833", "EPSG:4326", always_xy=True)
    box = [
        (APEX_X - 2000, APEX_Y),
        (APEX_X + 2000, APEX_Y),
        (APEX_X + 2000, APEX_Y + 2000),
        (APEX_X - 2000, APEX_Y + 2000),
    ]
    latlon = [(lat, lon) for lon, lat in (to_ll.transform(x, y) for x, y in box)]

    clipped = afp.clip_shapefile_with_gps_contour(latlon, shp)
    assert not clipped.empty
    assert clipped.total_bounds[1] > APEX_Y - 15  # the 10 m buffer, and rounding
    assert clipped.union_all().contains(Point(APEX_X, APEX_Y + 600))


def test_clip_outside_the_shapes_is_empty(afp, workdir):
    shp = afp.maps_cache.get_steepness_contour(25, 65)
    assert afp.clip_shapefile_with_gps_contour(
        [(70.0, 20.0), (70.1, 20.0), (70.1, 20.1)], shp
    ).empty


def test_clip_with_an_invalid_polygon_is_empty(afp, workdir):
    shp = afp.maps_cache.get_steepness_contour(25, 65)
    bow_tie = [(78.1, 15.0), (78.2, 16.0), (78.1, 16.0), (78.2, 15.0)]
    assert afp.clip_shapefile_with_gps_contour(bow_tie, shp).empty


# --- shapes for the map (the path main() uses) ----------------------------------------------


def test_forecast_layer_shapes(loaded):
    results = loaded._create_forecast_layer_region_shape(loaded.get_region("3003"))
    assert sorted(results) == [0, 1]

    day0 = results[0]
    assert day0["url"] == VARSOM_DAY0
    assert "AvalancheProblems" not in day0["forecast"]
    assert day0["forecast"]["DangerLevelName"] == "3 Considerable"
    assert day0["legend"] == {
        0: {
            "label": "Wind slab",
            "description": "Wind slab text",
            "cause_name": "Wind slab cause",
            "orientation_str": "N",
            "orientation_bin": "10000000",
            "e1": 650,
            "e2": None,
        },
        1: {
            "label": "Persistent weak layer",
            "description": "Persistent weak layer text",
            "cause_name": "Persistent weak layer cause",
            "orientation_str": "E",
            "orientation_bin": "00100000",
            "e1": None,
            "e2": None,
        },
    }
    gdf = day0["gdf"]
    assert sorted(gdf["problem_id"].unique()) == [0, 1]
    wind = gdf[gdf.problem_id == 0].union_all()
    weak = gdf[gdf.problem_id == 1].union_all()
    # Wind slab: the north face above 650 m, i.e. within 10 pixels of the apex
    assert wind.centroid.y > APEX_Y + 150 and wind.bounds[3] < APEX_Y + 600
    # Persistent weak layer: the whole east face
    assert weak.centroid.x > APEX_X + 300 and weak.bounds[2] > APEX_X + 900

    assert results[1]["gdf"] is None and results[1]["legend"] is None
    assert results[1]["url"].endswith("/2026-12-08")


# The pyramid's south face loses 35 m every 50 m from 1000 m: a height in metres for a northing
def height(y):
    return 1000 - 35 * (APEX_Y - y) / 50


@pytest.mark.parametrize(
    "fill, first, second, legend, lowest, highest, gap",
    [
        (0, 300, 500, (None, None), 300, 1000, None),
        (1, 600, 600, (600, None), 600, 1000, None),
        (1, 0, 0, (None, None), 300, 1000, None),
        (2, 500, 500, (None, 500), 300, 500, None),
        (3, 800, 500, (500, 800), 300, 1000, 650),
        (4, 800, 500, (500, 800), 500, 800, None),
        (4, 800, 100, (100, 800), 300, 800, None),  # published by NVE on 2026-04-21
        (9, 800, 500, (None, None), 300, 1000, None),  # unknown: keep everything
    ],
)
def test_exposed_heights(loaded, fill, first, second, legend, lowest, highest, gap):
    region = loaded.get_region("3003")
    region["forecast"] = {
        0: forecast(
            "2026-12-07T00:00:00",
            "2026-12-07T06:30:00",
            [problem("Wet snow", "00001000", fill=fill, e1=first, e2=second)],
        )
    }
    results = loaded._create_forecast_layer_region_shape(region)

    assert (results[0]["legend"][0]["e1"], results[0]["legend"][0]["e2"]) == legend
    south = results[0]["gdf"].union_all()
    # The foot of the pyramid is at 300 m, and shapes are simplified by about a pixel
    assert height(south.bounds[1]) == pytest.approx(lowest, abs=60)
    assert height(south.bounds[3]) == pytest.approx(highest, abs=60)
    if gap:
        assert not south.intersects(Point(APEX_X, APEX_Y - (1000 - gap) * 50 / 35))


def test_no_rating_has_no_shapes(loaded):
    region = loaded.get_region("3003")
    region["forecast"][0]["MainText"] = "No Rating"
    results = loaded._create_forecast_layer_region_shape(region)
    assert results[0]["gdf"] is None and results[0]["legend"] is None


def test_shape_layer_for_an_unknown_region_fails(loaded):
    with pytest.raises(RuntimeError, match="Error processing forecast"):
        loaded._create_forecast_layer_region_shape(loaded.get_region("9999"))


# --- legacy GeoJSON layer (process_3003) ----------------------------------------------------


def geojson_file(workdir, day):
    return json.loads(
        (workdir / "maps" / "avalanche_forecast" / f"{day}.geojson").read_text()
    )


def test_process_3003_writes_one_geojson_per_day(workdir, frozen, nve, monkeypatch):
    monkeypatch.delenv("SWI_INSTANCE_SERVE_ONLY", raising=False)
    nve.routes[WARNINGS] = FakeResponse(forecasts_payload(problems=None))
    AvalancheForecastProcessing().process_3003()

    day0 = geojson_file(workdir, 0)
    assert day0["type"] == "FeatureCollection" and day0["features"] == []
    assert day0["date"] == "2026-12-07T06:30:00"
    assert day0["lastDownload"] == "2026-12-07T12:00:00"
    assert day0["description"] == (
        "<strong>Danger Level : 3 Considerable</strong> : Wind slabs in lee slopes. <br> "
        f"<a target='_blank' rel='noopener noreferrer' href='{VARSOM_DAY0}'>Full forecast on Varsom.no</a>"
    )
    assert geojson_file(workdir, 1)["description"].count("2026-12-08") == 1


def test_geojson_layer_with_problems(loaded, workdir, working_get_cmap):
    loaded._create_forecast_layer_region(loaded.get_region("3003"))
    features = geojson_file(workdir, 0)["features"]
    assert [f["properties"]["name"] for f in features] == [
        "Wind slab",
        "Persistent weak layer",
    ]
    assert (
        features[0]["properties"]["description"]
        == "Wind slab text - (Wind slab cause) <br><i> N</i>"
    )
    assert features[0]["properties"]["color"] == "#440154"  # viridis, first of two
    assert features[1]["properties"]["fillOpacity"] == 0.5
    assert features[0]["geometry"]["type"] == "MultiPolygon"
    lon, lat = features[0]["geometry"]["coordinates"][0][0][0]
    assert 15 < lon < 17 and 78 < lat < 79  # reprojected to WGS 84


@pytest.mark.parametrize("fill, first, second", [(2, 500, 500), (4, 500, 300)])
def test_geojson_layer_below_or_between_heights(
    loaded, workdir, working_get_cmap, fill, first, second
):
    region = loaded.get_region("3003")
    region["forecast"] = {
        0: forecast(
            "2026-12-07T00:00:00",
            "2026-12-07T06:30:00",
            [problem("Wet snow", "00001000", fill=fill, e1=first, e2=second)],
        )
    }
    loaded._create_forecast_layer_region(region)
    (feature,) = geojson_file(workdir, 0)["features"]
    lats = [lat for ring in feature["geometry"]["coordinates"] for lon, lat in ring[0]]
    _, apex_lat = Transformer.from_crs(
        "EPSG:25833", "EPSG:4326", always_xy=True
    ).transform(APEX_X, APEX_Y)
    assert max(lats) < apex_lat  # south face, below 500 m


@pytest.mark.xfail(
    strict=True,
    reason="bug: plt.cm.get_cmap was removed in matplotlib 3.9, so a day with avalanche "
    "problems fails and process_3003 writes no layer for it",
)
def test_geojson_layer_with_problems_on_current_matplotlib(loaded, workdir):
    loaded._create_forecast_layer_region(loaded.get_region("3003"))
    assert geojson_file(workdir, 0)["features"]


def test_geojson_from_dicts_mixes_polygons_and_skips_the_rest(afp, working_get_cmap):
    square = Polygon(
        [(500000, 8600000), (501000, 8600000), (501000, 8601000), (500000, 8601000)]
    )
    moved = Polygon([(p[0] + 2000, p[1]) for p in square.exterior.coords])
    gdf = gpd.GeoDataFrame(
        geometry=[square, MultiPolygon([moved, square]), Point(0, 0)], crs="EPSG:25833"
    )
    empty = gpd.GeoDataFrame(geometry=[Point(1, 1)], crs="EPSG:25833")
    fc = afp._create_geojson_from_dicts(
        [
            {"gdf": gdf, "label": "a", "description": "d"},
            {"gdf": empty, "label": "points only", "description": "d"},
        ]
    )
    (feature,) = fc["features"]
    assert len(feature["geometry"]["coordinates"]) == 3


def test_geojson_from_dicts_returns_none_on_bad_input(afp, working_get_cmap):
    assert afp._create_geojson_from_dicts([{"gdf": None}]) is None


def test_save_geojson_failure_is_logged_not_raised(afp, workdir):
    (workdir / "maps").write_text("a file where the folder should be")
    afp._save_geojson_to_file({"type": "FeatureCollection"}, 0)
    assert (workdir / "maps").is_file()


def test_geojson_layer_for_an_unknown_region_fails(loaded):
    with pytest.raises(RuntimeError, match="Error processing forecast"):
        loaded._create_forecast_layer_region(None)

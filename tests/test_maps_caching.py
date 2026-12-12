"""MapsCaching: DEM download, slope and aspect rasters and steepness contours, on a synthetic
pyramid DEM whose four faces slope at 35 degrees towards N, E, S and W."""

import zipfile

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import requests
from conftest import APEX_X, APEX_Y, RES, FakeResponse, dem_zip, write_dem
from shapely.geometry import Point

from src import maps_caching as mc
from src.maps_caching import MapsCaching

DTM50 = "next.api.npolar.no"


@pytest.fixture
def managed(tmp_path):
    path = tmp_path / "maps" / "managed"
    path.mkdir(parents=True)
    return path


@pytest.fixture
def maps(tmp_path, managed):
    write_dem(managed / "DTM50_DEM_S0_DTM50.tif")
    return MapsCaching(path=str(tmp_path / "maps"))


def read(path):
    with rasterio.open(path) as src:
        return src.read(1)


# The middle of each face, as map points: north, east, south, west
FACE_POINTS = {
    "N": Point(APEX_X, APEX_Y + 12 * RES),
    "E": Point(APEX_X + 12 * RES, APEX_Y),
    "S": Point(APEX_X, APEX_Y - 12 * RES),
    "W": Point(APEX_X - 12 * RES, APEX_Y),
}


def face(values):
    """Values on the middle of each face: north, east, south, west."""
    return values[8, 20], values[20, 32], values[32, 20], values[20, 8]


# --- finding existing files -------------------------------------------------------------------


def test_init_creates_the_managed_folder_and_finds_nothing(tmp_path):
    maps = MapsCaching(path=str(tmp_path / "new"))
    assert (tmp_path / "new" / "managed").is_dir()
    assert (maps.DEM_path, maps.steepness_raster_path, maps.contour_path) == (
        None,
        None,
        None,
    )


def test_init_finds_existing_files(tmp_path, managed):
    for name in (
        "other.tif",
        "DTM20_DEM_x.txt",
        "DTM20_DEM_x.tif",
        "DTM50_steepness_raster.tif",
    ):
        (managed / name).write_text("")
    (managed / "notes.shp").write_text("")
    (managed / "steepness_contour_25_65.shp").write_text("")
    maps = MapsCaching(path=str(tmp_path / "maps"))
    assert maps.DEM_path == str(managed / "DTM20_DEM_x.tif")
    assert maps.steepness_raster_path == str(managed / "DTM50_steepness_raster.tif")
    assert maps.contour_path == str(managed / "steepness_contour_25_65.shp")


def test_force_forgets_existing_files(tmp_path, managed):
    (managed / "DTM50_DEM_x.tif").write_text("")
    (managed / "DTM50_steepness_raster.tif").write_text("")
    maps = MapsCaching(path=str(tmp_path / "maps"), force=True)
    assert (maps.DEM_path, maps.steepness_raster_path, maps.contour_path) == (
        None,
        None,
        None,
    )


# --- DEM download ---------------------------------------------------------------------------


def test_download_extracts_and_renames_the_dem(tmp_path, managed, http):
    content = dem_zip(tmp_path)
    http.routes[DTM50] = FakeResponse(
        content=content, headers={"content-length": str(len(content))}
    )
    maps = MapsCaching(path=str(tmp_path / "maps"))

    assert maps.get_DEM() == str(managed / "DTM50_DEM_S0_DTM50.tif")
    assert sorted(p.name for p in managed.iterdir()) == [
        "DTM50_DEM_S0_DTM50.tif",
        "DTM50_DEM_S0_DTM50.txt",
    ]
    assert http.calls == [maps.DEM_res["DTM50"]]
    assert read(maps.DEM_path).max() == 1000.0
    # Already there: no second download
    assert maps.get_DEM() == maps.DEM_path
    assert len(http.calls) == 1


def test_download_of_an_unknown_resolution_does_nothing(tmp_path, http):
    maps = MapsCaching(path=str(tmp_path / "maps"))
    assert maps.get_DEM("DTM5") is None
    assert http.calls == []


def test_download_http_error(tmp_path, http):
    http.routes[DTM50] = FakeResponse(status=503)
    maps = MapsCaching(path=str(tmp_path / "maps"))
    with pytest.raises(requests.RequestException, match="Failed to download DEM"):
        maps.get_DEM()


def test_download_bad_zip(tmp_path, http):
    http.routes[DTM50] = FakeResponse(content=b"<html>maintenance</html>")
    maps = MapsCaching(path=str(tmp_path / "maps"))
    with pytest.raises(zipfile.BadZipFile, match="Failed to extract DEM"):
        maps.get_DEM()


def test_download_rejects_a_zip_slip(tmp_path, http):
    import io

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("../../evil.tif", "x")
    http.routes[DTM50] = FakeResponse(content=buffer.getvalue())
    maps = MapsCaching(path=str(tmp_path / "maps"))
    with pytest.raises(ValueError, match="zip slip"):
        maps.get_DEM()


def test_archive_without_a_dem_leaves_everything_unavailable(tmp_path, http):
    http.routes[DTM50] = FakeResponse(content=dem_zip(tmp_path, with_tif=False))
    maps = MapsCaching(path=str(tmp_path / "maps"))
    assert maps.get_DEM() is None
    assert maps.get_steepness_raster() is None
    assert maps.get_aspect_raster() is None
    assert maps.get_steepness_contour(25, 65) is None


# --- slope and aspect -----------------------------------------------------------------------


def test_steepness_raster_is_the_slope_in_degrees(maps, managed):
    path = maps.get_steepness_raster()
    assert path == str(managed / "DTM50_steepness_raster.tif")
    assert np.allclose(face(read(path)), 35.0, atol=0.01)
    # Cached: the second call does not recompute
    (managed / "DTM50_steepness_raster.tif").write_bytes(b"cached")
    assert maps.get_steepness_raster() == path


def test_aspect_raster_is_the_compass_direction_each_face_looks_to(maps, managed):
    path = maps.get_aspect_raster()
    assert path == str(managed / "DTM50_aspect_raster.tif")
    north, east, south, west = face(read(path))
    assert north % 360 == pytest.approx(0.0, abs=0.01)
    assert (east, south, west) == pytest.approx((90.0, 180.0, 270.0), abs=0.01)
    # Cached: an existing file is returned as is
    assert maps.get_aspect_raster() == path


@pytest.mark.parametrize(
    "method", ["_compute_steepness_raster", "_compute_aspect_raster"]
)
def test_unreadable_dem_fails_loudly(tmp_path, managed, method):
    (managed / "DTM50_DEM_broken.tif").write_text("not a GeoTIFF")
    maps = MapsCaching(path=str(tmp_path / "maps"))
    with pytest.raises(RuntimeError, match="computation failed"):
        getattr(maps, method)()


# --- aspect sectors --------------------------------------------------------------------------

SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


@pytest.mark.parametrize(
    "aspect, sector",
    [
        (0.0, "N"),
        (22.4, "N"),
        (22.5, "NE"),
        (44.0, "NE"),
        (90.0, "E"),
        (337.4, "NW"),
        (337.5, "N"),
        (359.9, "N"),
        (360.0, "N"),  # what a tiny negative angle becomes after "% 360"
    ],
)
def test_aspect_sector_boundaries(aspect, sector):
    found = [o for o in SECTORS if mc._aspect_mask(np.float32(aspect), [o])]
    assert found == [sector]


def test_aspect_sectors_share_the_circle_equally():
    angles = np.arange(0, 360, 0.5)
    masks = np.array([mc._aspect_mask(angles, [o]) for o in SECTORS])
    assert (masks.sum(axis=0) == 1).all()  # every angle in exactly one sector
    assert (masks.sum(axis=1) == 90).all()  # 45 degrees each
    assert mc._aspect_mask(angles, SECTORS).all()


# --- steepness contours ---------------------------------------------------------------------


def contour(path):
    gdf = gpd.read_file(path)
    assert not gdf.empty
    return gdf


def test_contour_of_every_steep_slope_covers_all_faces(maps, managed):
    path = maps.get_steepness_contour(25, 65)
    assert path == str(managed / "DTM50_steepness_contour_25_65____v2.shp")
    gdf = contour(path)
    assert gdf.crs.to_epsg() == 25833
    minx, miny, maxx, maxy = gdf.total_bounds
    assert minx < APEX_X - 800 and maxx > APEX_X + 800
    assert miny < APEX_Y - 800 and maxy > APEX_Y + 800


@pytest.mark.parametrize(
    "orientation, side",
    [(["N"], (0, 1)), (["E"], (1, 0)), (["S"], (0, -1)), (["W"], (-1, 0))],
)
def test_orientation_keeps_only_that_face(maps, orientation, side):
    gdf = contour(maps.get_steepness_contour(25, 65, orientations=orientation))
    c = gdf.union_all().centroid
    dx, dy = c.x - APEX_X, c.y - APEX_Y
    # The centroid is well out on that side of the apex, not on the other axis
    assert dx * side[0] + dy * side[1] > 300
    assert abs(dx * side[1]) + abs(dy * side[0]) < 150


def test_two_orientations_are_combined(maps, managed):
    path = maps.get_steepness_contour(25, 65, orientations=["S", "N"])
    assert path.endswith("DTM50_steepness_contour_25_65_N_S___v2.shp")
    area = contour(path).union_all()
    assert area.contains(FACE_POINTS["N"]) and area.contains(FACE_POINTS["S"])
    assert not area.intersects(FACE_POINTS["E"]) and not area.intersects(
        FACE_POINTS["W"]
    )


def test_elevation_band(maps):
    # The pyramid is 1000 m at the apex and loses 35 m per pixel: 650-860 m is 4-10 pixels out
    gdf = contour(
        maps.get_steepness_contour(25, 65, elevation_start=650, elevation_end=860)
    )
    minx, miny, maxx, maxy = gdf.total_bounds
    assert APEX_X - 600 < minx and maxx < APEX_X + 600
    assert APEX_Y - 600 < miny and maxy < APEX_Y + 600
    assert not gdf.union_all().contains(gpd.points_from_xy([APEX_X], [APEX_Y])[0])


@pytest.mark.parametrize("start, end", [(650, None), (None, 400)])
def test_open_elevation_bands(maps, start, end):
    gdf = contour(
        maps.get_steepness_contour(25, 65, elevation_start=start, elevation_end=end)
    )
    minx, _, maxx, _ = gdf.total_bounds
    if start:  # high ground only: near the apex
        assert APEX_X - 600 < minx and maxx < APEX_X + 600
    else:  # low ground only: the outer ring
        assert minx < APEX_X - 800 and maxx > APEX_X + 800
        assert (
            not gdf.union_all()
            .buffer(-1)
            .intersects(gpd.points_from_xy([APEX_X], [APEX_Y])[0].buffer(500))
        )


def test_outside_band_keeps_the_top_and_the_bottom(maps):
    # Below 400 m is 18+ pixels out, above 860 m is within 4 pixels of the apex
    gdf = contour(
        maps.get_steepness_contour(
            25, 65, elevation_start=400, elevation_end=860, outside=True
        )
    )
    area = gdf.union_all()
    assert area.intersects(Point(APEX_X, APEX_Y + 2 * RES).buffer(RES))
    assert area.intersects(Point(APEX_X, APEX_Y + 19 * RES).buffer(RES))
    assert not area.intersects(FACE_POINTS["N"])  # 12 pixels out, 580 m


def test_zero_metres_and_no_bound_are_cached_apart(maps):
    names = {
        maps.get_steepness_contour(25, 65, elevation_end=0),
        maps.get_steepness_contour(25, 65),
        maps.get_steepness_contour(25, 65, elevation_start=400, elevation_end=860),
        maps.get_steepness_contour(
            25, 65, elevation_start=400, elevation_end=860, outside=True
        ),
    }
    assert len(names) == 4


def test_existing_contour_is_reused(maps, managed, monkeypatch):
    first = maps.get_steepness_contour(25, 65, orientations=["N"])
    monkeypatch.setattr(maps, "_create_steepness_contour", pytest.fail)
    assert maps.get_steepness_contour(25, 65, orientations=["N"]) == first
    assert maps.contour_path == first


def test_contour_without_aspect_raster_is_refused_only_with_orientations(
    tmp_path, managed, http
):
    # A steepness raster exists, but the DEM (and so the aspect raster) cannot be had
    write_dem(managed / "DTM50_steepness_raster.tif")
    http.routes[DTM50] = FakeResponse(content=dem_zip(tmp_path, with_tif=False))
    maps = MapsCaching(path=str(tmp_path / "maps"))
    assert maps._create_steepness_contour(25, 65, orientations=["N"]) is None
    # Without orientations the steepness raster alone is enough
    assert maps._create_steepness_contour(0, 2000) is not None


def test_contour_failure_is_raised(maps):
    with pytest.raises(RuntimeError, match="Steepness contour computation failed"):
        maps.get_steepness_contour(25, 65, orientations=["UP"])


def test_contour_by_direction_creates_and_reuses(maps, managed):
    path = maps.get_steepness_contour_direction("N")
    assert contour(path).union_all().centroid.y > APEX_Y + 300
    expected = managed / "DTM50_steepness_contour_25_55_N.shp"
    expected.write_text("")
    assert maps.get_steepness_contour_direction("N") == str(expected)


@pytest.mark.xfail(
    strict=True,
    reason="bug: get_steepness_contour_direction looks for '<...>_N.shp' but the file it creates "
    "is named '<...>_N__.shp', so the contour is computed again on every call",
)
def test_contour_by_direction_is_computed_once(maps, monkeypatch):
    calls = []
    real = maps._create_steepness_contour
    monkeypatch.setattr(
        maps, "_create_steepness_contour", lambda *a: calls.append(a) or real(*a)
    )
    maps.get_steepness_contour_direction("N")
    maps.get_steepness_contour_direction("N")
    assert len(calls) == 1


@pytest.mark.xfail(
    strict=True,
    reason="bug: get_steepness_contour_direction passes the orientation string as the list of "
    "orientations, so 'SW' is read as 'S' and 'W'",
)
def test_contour_by_direction_keeps_a_two_letter_orientation(maps):
    by_direction = maps.get_steepness_contour_direction("SW")
    assert by_direction == maps.get_steepness_contour(25, 55, orientations=["SW"])


def test_safe_extract_allows_the_target_folder_itself(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("./", "")
        zf.writestr("a.txt", "x")
    with zipfile.ZipFile(archive) as zf:
        mc._safe_extractall(zf, str(tmp_path / "out"))
    assert (tmp_path / "out" / "a.txt").read_text() == "x"

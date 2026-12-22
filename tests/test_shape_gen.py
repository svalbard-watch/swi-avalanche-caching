"""create_shape_legend: the shapefile, Mapnik style and legends MapProxy serves, per day."""

import json
import os
from datetime import UTC, datetime

import geopandas as gpd
import pytest
from shapely.geometry import Polygon

from src import shape_gen

FORECAST = {
    "DangerLevelName": "3 Considerable",
    "MainText": "Wind slabs in lee slopes.",
    "PublishTime": "2026-12-07T06:30:00",
    "ValidFrom": "2026-12-07T00:00:00",
}
LEGEND = {
    0: {"label": "Wind slab", "description": "Fresh wind slabs."},
    1: {"label": "Wet snow", "description": "Afternoon wet slides."},
}


def gdf():
    square = Polygon(
        [(515000, 8680000), (516000, 8680000), (516000, 8681000), (515000, 8681000)]
    )
    return gpd.GeoDataFrame(
        {"problem_id": [0, 1]}, geometry=[square, square.buffer(-200)], crs="EPSG:25833"
    )


def result(**changes):
    r = {
        "gdf": gdf(),
        "forecast": dict(FORECAST),
        "legend": LEGEND,
        "url": "https://varsom.no/x",
    }
    r.update(changes)
    return r


def run(tmp_path, results):
    shape_gen.create_shape_legend(
        results, path_shape=str(tmp_path / "data"), path_legend=str(tmp_path / "meta")
    )


def test_day_with_problems(tmp_path):
    run(tmp_path, {0: result()})

    layer = tmp_path / "data" / "avalanche-forecast-0"
    shp = gpd.read_file(layer / "0.shp")
    assert shp.crs.to_epsg() == 3857
    assert sorted(shp["problem_id"]) == [0, 1]

    xml = (layer / "0.xml").read_text(encoding="utf-8")
    assert xml.count("<Rule>") == 2
    assert "<Filter><![CDATA[([problem_id] = 1)]]></Filter>" in xml
    assert (
        f'<PolygonSymbolizer fill="{shape_gen.COLORS[1]}" fill-opacity="0.5" />' in xml
    )
    assert '<Parameter name="file">./0.shp</Parameter>' in xml

    html = (tmp_path / "meta" / "avalanche-forecast-0" / "legend.html").read_text(
        encoding="utf-8"
    )
    assert "level-3.svg" in html and "Danger level 3 Considerable" in html
    assert html.count('class="legend-item"') == 2
    assert "Wet snow" in html and "Afternoon wet slides." in html
    assert "<strong>2026-12-07 06:30 CET</strong>" in html
    assert "<strong>2026-12-07</strong>" in html
    assert 'href="https://varsom.no/x"' in html


@pytest.mark.parametrize(
    ("published", "shown"),
    [
        ("2026-04-20T15:35:16", "2026-04-20 15:35 CEST"),
        ("2026-04-20T13:35:16+00:00", "2026-04-20 15:35 CEST"),
    ],
)
def test_html_legend_is_in_norwegian_time(tmp_path, monkeypatch, published, shown):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 4, 20, 22, 30, tzinfo=UTC).astimezone(tz)

    monkeypatch.setattr(shape_gen, "datetime", Clock)
    forecast = dict(FORECAST, PublishTime=published, ValidFrom="2026-04-21T00:00:00")
    run(tmp_path, {0: result(gdf=None, forecast=forecast)})
    html = (tmp_path / "meta" / "avalanche-forecast-0" / "legend.html").read_text(
        encoding="utf-8"
    )
    assert "<strong>2026-04-21 00:30 CEST</strong>" in html  # updated
    assert f"<strong>{shown}</strong>" in html  # published
    assert "<strong>2026-04-21</strong>" in html  # valid for
    assert "UTC" not in html


def test_every_output_credits_the_data_providers(tmp_path):
    run(tmp_path, {0: result()})
    legend_dir = tmp_path / "meta" / "avalanche-forecast-0"
    xml = (tmp_path / "data" / "avalanche-forecast-0" / "0.xml").read_text("utf-8")
    html = (legend_dir / "legend.html").read_text("utf-8")
    links = json.loads((legend_dir / "legend.json").read_text("utf-8"))["links"]

    assert f"<![CDATA[{shape_gen.ATTRIBUTION}]]>" in xml
    for text in (shape_gen.CREDIT, shape_gen.TERRAIN_CREDIT, shape_gen.NLOD_URL):
        assert text in html
    assert [link["url"] for link in links] == [
        "https://varsom.no/x",
        shape_gen.NLOD_URL,
        shape_gen.TERRAIN_MODEL_URL,
    ]
    assert "Svalbard Watch" in links[1]["label"]
    assert "Norwegian Polar Institute" in links[2]["label"]
    for document in (xml, html, json.dumps(links)):
        assert "Meteorological" not in document and "Met Norway" not in document


def test_day_without_problems_has_a_style_without_rules(tmp_path):
    run(tmp_path, {1: result(gdf=None, legend=None)})
    layer = tmp_path / "data" / "avalanche-forecast-1"
    assert os.listdir(layer) == ["1.xml"]
    assert "<Rule>" not in (layer / "1.xml").read_text(encoding="utf-8")


def test_a_shapefile_that_cannot_be_written_skips_the_day(tmp_path, monkeypatch):
    def broken(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(gpd.GeoDataFrame, "to_file", broken)
    run(tmp_path, {0: result(), 1: result(gdf=None)})
    assert not (tmp_path / "meta" / "avalanche-forecast-0").exists()
    assert (tmp_path / "meta" / "avalanche-forecast-1" / "legend.json").exists()


def test_incomplete_days_are_reported_together_after_the_others(tmp_path):
    with pytest.raises(ExceptionGroup) as info:
        run(
            tmp_path, {0: {"gdf": None}, 1: result(gdf=None), 2: {"forecast": FORECAST}}
        )
    assert [str(e) for e in info.value.exceptions] == [
        "Missing required data for day 0",
        "Missing required data for day 2",
    ]
    assert (tmp_path / "meta" / "avalanche-forecast-1" / "legend.json").exists()


def test_layer_folder_that_cannot_be_created_is_raised(tmp_path):
    (tmp_path / "data").write_text("a file")
    with pytest.raises(OSError):
        run(tmp_path, {0: result(gdf=None)})


def test_legend_folder_failure_still_writes_the_style(tmp_path):
    (tmp_path / "meta").write_text("a file")
    run(tmp_path, {0: result(gdf=None)})
    assert (tmp_path / "data" / "avalanche-forecast-0" / "0.xml").exists()


def test_style_failure_is_logged(tmp_path):
    (tmp_path / "data" / "avalanche-forecast-0" / "0.xml").mkdir(parents=True)
    run(tmp_path, {0: result(gdf=None)})
    assert (tmp_path / "meta" / "avalanche-forecast-0" / "legend.json").exists()


@pytest.mark.parametrize("value", [None, "NA"])
def test_forecast_without_times_still_gets_a_legend(tmp_path, value):
    forecast = dict(FORECAST, PublishTime=value, ValidFrom=value)
    run(tmp_path, {0: result(gdf=None, forecast=forecast)})
    legend_dir = tmp_path / "meta" / "avalanche-forecast-0"
    html = (legend_dir / "legend.html").read_text(encoding="utf-8")
    assert html.count("<strong>unknown</strong>") == 2
    assert (legend_dir / "legend.json").exists()


# --- write_json_atomic ----------------------------------------------------------------------


def test_write_json_atomic_in_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shape_gen.write_json_atomic("legend.json", {"a": "Ø"})
    assert json.loads((tmp_path / "legend.json").read_text(encoding="utf-8")) == {
        "a": "Ø"
    }
    assert oct(os.stat(tmp_path / "legend.json").st_mode & 0o777) == "0o644"


def test_write_json_atomic_failure_leaves_no_file(tmp_path):
    with pytest.raises(TypeError):
        shape_gen.write_json_atomic(
            str(tmp_path / "legend.json"), {"not json": object()}
        )
    assert os.listdir(tmp_path) == []


def test_write_json_atomic_when_the_temp_file_is_already_gone(tmp_path, monkeypatch):
    def replace(src, dst):
        os.remove(src)
        raise OSError("rename failed")

    monkeypatch.setattr(shape_gen.os, "replace", replace)
    with pytest.raises(OSError, match="rename failed"):
        shape_gen.write_json_atomic(str(tmp_path / "legend.json"), {})
    assert os.listdir(tmp_path) == []


def test_timezone_aware_timestamps_are_converted_to_utc():
    assert shape_gen._iso_utc("2026-12-07T07:30:00+01:00") == "2026-12-07T06:30:00Z"
    assert shape_gen._iso_utc(None) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-01-15T15:35:16", "2026-01-15T14:35:16Z"),  # winter, UTC+1
        ("2026-04-20T15:35:16", "2026-04-20T13:35:16Z"),  # summer, UTC+2
        ("2026-04-20T00:00:00", "2026-04-19T22:00:00Z"),
        ("2026-10-25T02:30:00", "2026-10-25T00:30:00Z"),  # hour that occurs twice
        ("2026-03-29T02:30:00", "2026-03-29T01:00:00Z"),  # hour that does not exist
        ("NA", None),
        ("not a time", None),
    ],
)
def test_timestamps_without_an_offset_are_norwegian_time(value, expected):
    assert shape_gen._iso_utc(value) == expected


HOSTILE = '<script>alert("x")</script>'


def test_html_legend_escapes_the_bulletin_text(tmp_path):
    forecast = dict(
        FORECAST,
        DangerLevelName=f'3 "><img src=x onerror=alert(1)> {HOSTILE}',
        MainText=f"Wind slabs & {HOSTILE}",
    )
    legend = {0: {"label": f"Slab {HOSTILE}", "description": f"<b>bold</b> {HOSTILE}"}}
    run(tmp_path, {0: result(forecast=forecast, legend=legend)})
    html = (tmp_path / "meta" / "avalanche-forecast-0" / "legend.html").read_text(
        encoding="utf-8"
    )

    assert "<script>" not in html and "<b>bold</b>" not in html
    assert "<img src=x" not in html
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in html
    assert "Wind slabs &amp; " in html
    assert "Slab &lt;script&gt;" in html
    # The icon URL only ever takes the level number.
    assert "level-3.svg" in html


@pytest.mark.parametrize(
    "url", ["javascript:alert(1)", "data:text/html,hi", "//evil.example/x", "", None]
)
def test_only_an_http_bulletin_link_is_kept(tmp_path, url):
    run(tmp_path, {0: result(url=url)})
    legend_dir = tmp_path / "meta" / "avalanche-forecast-0"
    html = (legend_dir / "legend.html").read_text(encoding="utf-8")
    assert "View on Varsom" not in html
    if url:
        assert url not in html
    links = json.loads((legend_dir / "legend.json").read_text("utf-8"))["links"]
    assert "View on Varsom" not in [link["label"] for link in links]


def test_the_bulletin_link_is_escaped(tmp_path):
    run(tmp_path, {0: result(url='https://varsom.no/x?a=1&b="2"')})
    html = (tmp_path / "meta" / "avalanche-forecast-0" / "legend.html").read_text(
        encoding="utf-8"
    )
    assert 'href="https://varsom.no/x?a=1&amp;b=&quot;2&quot;"' in html


def test_an_unknown_danger_level_shows_level_zero(tmp_path):
    run(
        tmp_path,
        {0: result(forecast=dict(FORECAST, DangerLevelName="../../evil Not rated"))},
    )
    html = (tmp_path / "meta" / "avalanche-forecast-0" / "legend.html").read_text(
        encoding="utf-8"
    )
    assert "level-0.svg" in html and "../../evil" not in html.split("Danger level")[0]

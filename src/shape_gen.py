import json
import os
import tempfile
from datetime import UTC, datetime
from html import escape
from typing import Any
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import pandas as pd
from loguru import logger

# Define colors as constants
COLORS = [
    "#9B2226",
    "#005F73",
    "#E9D8A6",
    "#BB3E03",
    "#94D2BD",
    "#EE9B00",
    "#CA6702",
    "#8D8D8D",
]

NLOD_URL = "https://data.norge.no/nlod/en/2.0"
# The Norwegian Polar Institute terrain model that the shapes are cut from
TERRAIN_MODEL_URL = "https://doi.org/10.21334/npolar.2014.dce53a47"
CREDIT = "Svalbard Watch, with data from NVE / Varsom.no"
TERRAIN_CREDIT = "Terrain model: Norwegian Polar Institute (CC BY 4.0)"
ATTRIBUTION = (
    "Svalbard Watch, with data from NVE / Varsom.no and the Norwegian Polar Institute"
)


# NVE sends its times as Norwegian local time, without an offset
OSLO = ZoneInfo("Europe/Oslo")


def _parse_nve_time(value: Any) -> pd.Timestamp | None:
    """Read an NVE timestamp as a time zone aware one, or None if unusable."""
    try:
        ts = pd.to_datetime(value)
    except (ValueError, TypeError):
        return None
    if pd.isna(ts):
        return None
    if ts.tzinfo is None:
        # The two hours a year that the clock change makes ambiguous or skips
        ts = ts.tz_localize(OSLO, ambiguous=True, nonexistent="shift_forward")
    return ts


def _iso_utc(value: Any) -> str | None:
    """Format a timestamp as UTC ISO 8601 with a Z suffix, or None if unusable."""
    ts = _parse_nve_time(value)
    return None if ts is None else ts.tz_convert(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_oslo(ts: datetime | None, pattern: str = "%Y-%m-%d %H:%M %Z") -> str:
    """Format a time zone aware timestamp in Norwegian time (CET or CEST)."""
    return "unknown" if ts is None else ts.astimezone(OSLO).strftime(pattern)


def _danger_level(level_name: Any) -> int | None:
    """The number NVE's danger level name starts with ("3 Considerable" -> 3), or None."""
    token = level_name.split(" ")[0] if isinstance(level_name, str) else ""
    return int(token) if token.isdigit() else None


def _http_url(value: Any) -> str | None:
    """`value` when it is an absolute http(s) URL, otherwise None (javascript:, data:...)."""
    if not isinstance(value, str):
        return None
    url = value.strip()
    parts = urlsplit(url)
    return url if parts.scheme.lower() in ("http", "https") and parts.netloc else None


def build_legend_json(ar: dict[str, Any], updated: datetime) -> dict[str, Any]:
    """Build the JSON legend (schema version 1) for one forecast day."""
    forecast = ar["forecast"]
    level_name = forecast.get("DangerLevelName")
    level = _danger_level(level_name)

    items = [
        {
            "id": str(key),
            "label": pb.get("label", "Unknown"),
            "fill": COLORS[i % len(COLORS)],
            "border": "#998100",
            "opacity": 0.5,
            "description": pb.get("description"),
        }
        for i, (key, pb) in enumerate((ar.get("legend") or {}).items())
    ]

    bulletin_url = _http_url(ar.get("url"))
    links = [{"label": "View on Varsom", "url": bulletin_url}] if bulletin_url else []
    links += [
        {"label": f"{CREDIT} (NLOD)", "url": NLOD_URL},
        {"label": TERRAIN_CREDIT, "url": TERRAIN_MODEL_URL},
    ]

    return {
        "version": 1,
        "title": "Avalanche forecast",
        "updated": updated.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "published": _iso_utc(forecast.get("PublishTime")),
        "validFrom": _iso_utc(forecast.get("ValidFrom")),
        "items": items,
        "summary": {
            "level": level,
            "levelName": level_name,
            "text": forecast.get("MainText"),
            "iconUrl": f"https://www.varsom.no/Content/Images/AvalancheDangerLevels/level-{level or 0}.svg",
        },
        "links": links,
    }


def write_json_atomic(path: str, data: dict[str, Any]) -> None:
    """Write JSON via a temp file and os.replace so readers never see a partial file."""
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def create_shape_legend(
    results: dict[str, Any],
    path_shape: str = "./data/",
    path_legend: str = "./metadata/",
    layer_name: str = "avalanche-forecast",
) -> None:
    """
    Create shapefile, mapnik configuration and legend for avalanche forecasts.

    Args:
        results: Dictionary containing forecast data and geodataframes.
        path: Path to save the output files.

    Raises:
        ValueError: If required data is missing or invalid.
        IOError: If there's an issue writing files.
    """

    errors = []

    for day, ar in results.items():
        spath = os.path.join(path_shape, f"{layer_name}-{day}")

        try:
            os.makedirs(spath, exist_ok=True)
        except OSError as e:
            logger.error(f"Failed to create directory {spath}: {e}")
            raise

        try:
            logger.info(f"Processing data for day: {day}")

            # Check if required data exists
            if "gdf" not in ar or "forecast" not in ar:
                raise ValueError(f"Missing required data for day {day}")

            # Save shapefile if geodataframe exists
            if ar["gdf"] is not None:
                try:
                    ar["gdf"].to_crs(epsg=3857).to_file(
                        os.path.join(spath, f"{day}.shp")
                    )
                    logger.info(f"Saved shapefile for {day}")
                except Exception as e:
                    logger.error(f"Failed to save shapefile for {day}: {e}")
                    continue

            # Generate mapnik XML file
            mapnik_file_xml = f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE Map[]>
<Map srs="+proj=merc +a=6378137 +b=6378137 +lat_ts=0.0 +lon_0=0.0 +x_0=0.0 +y_0=0.0 +k=1.0 +units=m +nadgrids=@null +wktext +no_defs +over">
  <Parameters>
    <Parameter name="bounds">0,50,50,90</Parameter>
    <Parameter name="format"><![CDATA[png8]]></Parameter>
    <Parameter name="name"><![CDATA[Avalanche Forecast]]></Parameter>
    <Parameter name="attribution"><![CDATA[{ATTRIBUTION}]]></Parameter>
    <Parameter name="tilejson"><![CDATA[2.0.0]]></Parameter>
    <Parameter name="scheme"><![CDATA[xyz]]></Parameter>
  </Parameters>
  <Style name="avalanche_style_simple">
"""

            # NVE's text goes into the HTML escaped, and the bulletin link only when it is
            # an http(s) URL: the legend is shown by the app, so it must never carry markup.
            forecast = ar["forecast"]
            level_name = forecast.get("DangerLevelName") or "Not Rated / NA"
            level = _danger_level(level_name) or 0
            main_text = forecast.get("MainText") or "NA"
            bulletin_url = _http_url(ar.get("url"))
            bulletin_link = (
                f'''<a href="{escape(bulletin_url)}" target="_blank" rel="noopener noreferrer">
        View on Varsom →
    </a>'''
                if bulletin_url
                else ""
            )

            # Generate legend HTML with minimal CSS
            legend_file_html = f"""
<!DOCTYPE html>
<html>
<head>
    <style>
        .legend-item {{
            display: flex;
            align-items: flex-start;
            margin-bottom: 15px;
        }}
        .legend-color {{
            width: 24px;
            height: 24px;
            margin-right: 12px;
            flex-shrink: 0;
        }}
        .legend-label {{
            font-weight: bold;
            margin-right: 8px;
        }}
        .danger-level {{
            display: flex;
            align-items: center;
            margin-bottom: 20px;
        }}
        .danger-icon {{
            width: 150px;
            margin-right: 10px;
        }}
    </style>
</head>
<body>
    <div>
        <div class="danger-level">
            <img src="https://www.varsom.no/Content/Images/AvalancheDangerLevels/level-{level}.svg" class="danger-icon">
            <div>
                <div class="legend-label">Danger level {escape(str(level_name))}</div>
                <div>{escape(str(main_text))}</div>
            </div>
        </div>
"""

            # Add legend items if legend data exists
            if ar["legend"] is not None:
                for i, (key, pb) in enumerate(
                    zip(ar["legend"].keys(), ar["legend"].values())
                ):
                    color = COLORS[i % len(COLORS)]
                    mapnik_file_xml += f"""    <Rule>
        <Filter><![CDATA[([problem_id] = {key})]]></Filter>
        <PolygonSymbolizer fill="{color}" fill-opacity="0.5" />
        <LineSymbolizer stroke="#8D8D8D" stroke-linejoin="round" stroke-width="1" />
        </Rule>
    """

                    legend_file_html += f"""
    <div class="legend-item">
        <div class="legend-color" style="background-color: {color}; opacity: 0.5; border: 1px solid #998100;"></div>
        <div>
            <div class="legend-label">{escape(str(pb.get("label", "Unknown")))}</div>
            <div>{escape(str(pb.get("description", "Unknown")))}</div>
        </div>
    </div>
    """

            # Close the mapnik XML file
            mapnik_file_xml += f"""  </Style>
  <Layer name="avalanche_layer" srs="+proj=merc +a=6378137 +b=6378137 +lat_ts=0.0 +lon_0=0.0 +x_0=0.0 +y_0=0.0 +k=1.0 +units=m +nadgrids=@null +wktext +no_defs +over">
    <StyleName>avalanche_style_simple</StyleName>
    <Datasource>
      <Parameter name="file">./{day}.shp</Parameter>
      <Parameter name="type">shape</Parameter>
    </Datasource>
  </Layer>
</Map>
  """

            # Close the legend HTML
            legend_file_html += f"""
    
    This layer was updated on
    <strong>{_format_oslo(datetime.now(UTC))}</strong> based on the avalanche forecast
    published by <strong>NVE / Varsom.no</strong> on the <strong>{_format_oslo(_parse_nve_time(ar["forecast"].get("PublishTime")))}</strong>. It is valid for the <strong>{_format_oslo(_parse_nve_time(ar["forecast"].get("ValidFrom")), "%Y-%m-%d")}</strong>
    <br>
    {CREDIT} (<a href="{NLOD_URL}" target="_blank" rel="noopener noreferrer">NLOD</a>).
    <a href="{TERRAIN_MODEL_URL}" target="_blank" rel="noopener noreferrer">{TERRAIN_CREDIT}</a>.
    <br>

    {bulletin_link}
</div>
</body>
</html>
  """

            # Write files with explicit UTF-8 encoding
            try:
                lpath = os.path.join(path_legend, f"{layer_name}-{day}")
                os.makedirs(lpath, exist_ok=True)
                with open(
                    os.path.join(lpath, "legend.html"), "w", encoding="utf-8"
                ) as file:
                    file.write(legend_file_html)
                    logger.info(f"Wrote legend HTML for {day}")
            except OSError as e:
                logger.error(f"Failed to write HTML file for {day}: {e}")

            try:
                write_json_atomic(
                    os.path.join(lpath, "legend.json"),
                    build_legend_json(ar, datetime.now(UTC)),
                )
                logger.info(f"Wrote legend JSON for {day}")
            except OSError as e:
                logger.error(f"Failed to write JSON file for {day}: {e}")

            try:
                with open(
                    os.path.join(spath, f"{day}.xml"), "w", encoding="utf-8"
                ) as file:
                    file.write(mapnik_file_xml)
                    logger.info(f"Wrote mapnik XML for {day}")
            except OSError as e:
                logger.error(f"Failed to write XML file for {day}: {e}")

        except Exception as e:
            errors.append(e)
            logger.error(f"Error processing day {day}: {e}")
            continue

    if errors:
        # Raise all collected errors at the end
        raise ExceptionGroup("Errors occurred during processing", errors)

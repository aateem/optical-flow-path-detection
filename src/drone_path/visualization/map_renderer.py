from __future__ import annotations

from pathlib import Path
import json
import math
from typing import Iterable

import folium

from drone_path.models import PathPoint


def _coords(points: Iterable[PathPoint]) -> list[tuple[float, float]]:
    return [(point.lat, point.lon) for point in points]


def _series(points: Iterable[PathPoint]) -> list[tuple[float, float, float]]:
    return sorted(
        [(point.timestamp_sec, point.lat, point.lon) for point in points],
        key=lambda entry: entry[0],
    )


def _map_center(*paths: list[tuple[float, float]]) -> tuple[float, float]:
    all_points = [point for path in paths for point in path]
    if not all_points:
        return (0.0, 0.0)
    lat = sum(point[0] for point in all_points) / len(all_points)
    lon = sum(point[1] for point in all_points) / len(all_points)
    return lat, lon


def _apply_offset_to_series(
    series: list[tuple[float, float, float]],
    offset_m: float,
) -> list[tuple[float, float, float]]:
    coords = [(lat, lon) for _, lat, lon in series]
    offset_coords = _offset_path(coords, offset_m)
    return [
        (series[idx][0], offset_coords[idx][0], offset_coords[idx][1])
        for idx in range(len(series))
    ]


def _offset_path(
    coords: list[tuple[float, float]],
    offset_m: float,
) -> list[tuple[float, float]]:
    if not coords:
        return coords

    ref_lat, ref_lon = coords[0]
    cos_lat = math.cos(math.radians(ref_lat))
    meters_per_deg = 111_132.0

    def to_local(lat: float, lon: float) -> tuple[float, float]:
        x = (lon - ref_lon) * meters_per_deg * cos_lat
        y = (lat - ref_lat) * meters_per_deg
        return x, y

    def to_geo(x: float, y: float) -> tuple[float, float]:
        lat = ref_lat + (y / meters_per_deg)
        lon = ref_lon + (x / (meters_per_deg * cos_lat))
        return lat, lon

    local_points = [to_local(lat, lon) for lat, lon in coords]
    if len(local_points) == 1:
        x, y = local_points[0]
        return [to_geo(x + offset_m, y)]

    offset_coords: list[tuple[float, float]] = []
    for idx, (x, y) in enumerate(local_points):
        prev_x, prev_y = local_points[idx - 1] if idx > 0 else local_points[idx]
        next_x, next_y = (
            local_points[idx + 1] if idx < len(local_points) - 1 else local_points[idx]
        )
        dx = next_x - prev_x
        dy = next_y - prev_y
        length = math.hypot(dx, dy)
        if length < 1e-6:
            offset_x, offset_y = offset_m, 0.0
        else:
            offset_x = -dy / length * offset_m
            offset_y = dx / length * offset_m
        offset_coords.append(to_geo(x + offset_x, y + offset_y))

    return offset_coords


def render_map(
    gps_points: list[PathPoint],
    predicted_points: list[PathPoint],
    output_path: Path,
    handover_point: PathPoint | None = None,
) -> None:
    gps_series = _series(gps_points)
    predicted_series = _series(predicted_points)
    gps_coords = [(lat, lon) for _, lat, lon in gps_series]
    predicted_coords = [(lat, lon) for _, lat, lon in predicted_series]
    if gps_coords and predicted_coords:
        gps_series = _apply_offset_to_series(gps_series, offset_m=1.5)
        gps_coords = [(lat, lon) for _, lat, lon in gps_series]
    center = _map_center(gps_coords, predicted_coords)

    folium_map = folium.Map(location=center, zoom_start=18, tiles="OpenStreetMap")

    if predicted_coords:
        folium.PolyLine(
            predicted_coords, color="red", weight=3, opacity=0.45
        ).add_to(folium_map)
        predicted_progress = folium.PolyLine(
            [predicted_coords[0]], color="red", weight=5, opacity=0.9
        )
        predicted_progress.add_to(folium_map)
        predicted_progress_name = predicted_progress.get_name()
        predicted_cursor = folium.CircleMarker(
            location=predicted_coords[0], radius=4, color="red", fill=True, fill_opacity=1.0
        )
        predicted_cursor.add_to(folium_map)
        predicted_cursor_name = predicted_cursor.get_name()
    else:
        predicted_progress_name = None
        predicted_cursor_name = None

    if gps_coords:
        gps_layer = folium.FeatureGroup(name="Telemetry path (GPS)", show=True)
        folium.PolyLine(gps_coords, color="blue", weight=3, opacity=0.45).add_to(gps_layer)
        gps_progress = folium.PolyLine(
            [gps_coords[0]], color="blue", weight=5, opacity=0.9
        )
        gps_progress.add_to(gps_layer)
        gps_progress_name = gps_progress.get_name()
        gps_cursor = folium.CircleMarker(
            location=gps_coords[0], radius=4, color="blue", fill=True, fill_opacity=1.0
        )
        gps_cursor.add_to(gps_layer)
        gps_cursor_name = gps_cursor.get_name()
        gps_layer.add_to(folium_map)
        folium.LayerControl(collapsed=False).add_to(folium_map)
    else:
        gps_progress_name = None
        gps_cursor_name = None

    marker_start = predicted_points[0] if predicted_points else (gps_points[0] if gps_points else None)
    if marker_start is not None:
        folium.Marker(
            location=(marker_start.lat, marker_start.lon),
            popup="Start",
            icon=folium.Icon(color="green"),
        ).add_to(folium_map)

    marker_handover = None
    if handover_point is not None and predicted_points:
        marker_handover = next(
            (point for point in predicted_points if point.timestamp_sec >= handover_point.timestamp_sec),
            None,
        )
    if marker_handover is None:
        marker_handover = handover_point

    if marker_handover is not None:
        folium.Marker(
            location=(marker_handover.lat, marker_handover.lon),
            popup="Handover",
            icon=folium.Icon(color="orange"),
        ).add_to(folium_map)

    marker_end = predicted_points[-1] if predicted_points else (gps_points[-1] if gps_points else None)
    if marker_end is not None:
        folium.Marker(
            location=(marker_end.lat, marker_end.lon),
            popup="End",
            icon=folium.Icon(color="red"),
        ).add_to(folium_map)

    legend_html = """
    <div style="
        position: fixed;
        bottom: 30px;
        left: 30px;
        z-index: 9999;
        background: white;
        border: 1px solid #999;
        border-radius: 4px;
        padding: 8px 10px;
        font-size: 12px;
        color: #222;
        line-height: 18px;
    ">
        <div><span style="display:inline-block;width:12px;height:12px;background:#ff0000;margin-right:6px;"></span>Predicted path</div>
        <div><span style="display:inline-block;width:12px;height:12px;background:#0000ff;margin-right:6px;"></span>Telemetry path</div>
    </div>
    """
    folium_map.get_root().html.add_child(folium.Element(legend_html))

    if predicted_series or gps_series:
        total_duration = int(
            max(
                [entry[0] for entry in predicted_series] + [entry[0] for entry in gps_series]
            )
        )
        slider_html = f"""
        <div style="
            position: fixed;
            bottom: 30px;
            right: 30px;
            z-index: 9999;
            background: white;
            border: 1px solid #999;
            border-radius: 4px;
            padding: 8px 10px;
            font-size: 12px;
            color: #222;
            line-height: 18px;
            min-width: 220px;
        ">
            <div style="margin-bottom:6px;">Time: <span id="drone-time-label">0</span>s</div>
            <input id="drone-time-slider" type="range" min="0" max="{total_duration}" step="1" value="0" style="width: 100%;">
        </div>
        """
        folium_map.get_root().html.add_child(folium.Element(slider_html))

        script = f"""
        <script>
            function initDroneSlider() {{
                var predictedSeries = {json.dumps(predicted_series)};
                var gpsSeries = {json.dumps(gps_series)};
                var predictedProgress = {json.dumps(predicted_progress_name) if predicted_progress_name else 'null'};
                var gpsProgress = {json.dumps(gps_progress_name) if gps_progress_name else 'null'};
                var predictedCursor = {json.dumps(predicted_cursor_name) if predicted_cursor_name else 'null'};
                var gpsCursor = {json.dumps(gps_cursor_name) if gps_cursor_name else 'null'};

                function coordsUpTo(series, t) {{
                    var coords = [];
                    for (var i = 0; i < series.length; i++) {{
                        if (series[i][0] <= t + 1e-6) {{
                            coords.push([series[i][1], series[i][2]]);
                        }} else {{
                            break;
                        }}
                    }}
                    return coords;
                }}

                function lastCoord(series, t) {{
                    var last = null;
                    for (var i = 0; i < series.length; i++) {{
                        if (series[i][0] <= t + 1e-6) {{
                            last = [series[i][1], series[i][2]];
                        }} else {{
                            break;
                        }}
                    }}
                    return last;
                }}

                function updatePaths(t) {{
                    if (predictedProgress && window[predictedProgress]) {{
                        var predCoords = coordsUpTo(predictedSeries, t);
                        if (predCoords.length === 0 && predictedSeries.length > 0) {{
                            predCoords = [[predictedSeries[0][1], predictedSeries[0][2]]];
                        }}
                        window[predictedProgress].setLatLngs(predCoords);
                    }}
                    if (gpsProgress && window[gpsProgress]) {{
                        var gpsCoords = coordsUpTo(gpsSeries, t);
                        if (gpsCoords.length === 0 && gpsSeries.length > 0) {{
                            gpsCoords = [[gpsSeries[0][1], gpsSeries[0][2]]];
                        }}
                        window[gpsProgress].setLatLngs(gpsCoords);
                    }}
                    if (predictedCursor && window[predictedCursor]) {{
                        var predLast = lastCoord(predictedSeries, t);
                        if (predLast) {{
                            window[predictedCursor].setLatLng(predLast);
                        }}
                    }}
                    if (gpsCursor && window[gpsCursor]) {{
                        var gpsLast = lastCoord(gpsSeries, t);
                        if (gpsLast) {{
                            window[gpsCursor].setLatLng(gpsLast);
                        }}
                    }}
                }}

                var slider = document.getElementById("drone-time-slider");
                var label = document.getElementById("drone-time-label");
                if (slider && label) {{
                    slider.addEventListener("input", function(e) {{
                        var value = parseInt(e.target.value || "0", 10);
                        label.textContent = value.toString();
                        updatePaths(value);
                    }});
                    updatePaths(parseInt(slider.value || "0", 10));
                }}
            }}

            if (document.readyState === "complete") {{
                initDroneSlider();
            }} else {{
                window.addEventListener("load", initDroneSlider);
            }}
        </script>
        """
        folium_map.get_root().html.add_child(folium.Element(script))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    folium_map.save(str(output_path))

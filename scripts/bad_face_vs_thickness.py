"""Compare first-layer failures with local wing thickness and trailing-edge distance."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.openfoam_runner.stl_geometry import Triangle, read_stl_triangles, triangle_bbox
from scripts.section_thickness import _section_segments, section_thickness

SPAN_BUCKET_COUNT = 1024
LENGTH_BIN_WIDTH_MM = 0.5
XC_BIN_WIDTH = 0.05


@dataclass(frozen=True)
class FaceMetrics:
    h1_um: float
    thickness_mm: float
    distance_to_te_mm: float
    chord_mm: float
    x_c: float
    bad: bool


@dataclass(frozen=True)
class BinSummary:
    lower: float
    upper: float
    representative: float
    count: int
    bad_count: int

    @property
    def bad_fraction(self) -> float:
        return self.bad_count / self.count


@dataclass(frozen=True)
class Transition:
    at_10: float
    at_90: float
    width: float
    relative_width: float


def _coordinate_scale(triangles: list[Triangle]) -> float:
    return max(
        1.0,
        *(
            abs(coordinate)
            for triangle in triangles
            for key in ("v1", "v2", "v3")
            for coordinate in triangle[key]
        ),
    )


def _build_span_buckets(
    triangles: list[Triangle],
    y_min: float,
    y_max: float,
    tolerance: float,
) -> list[list[tuple[Triangle, float, float]]]:
    buckets: list[list[tuple[Triangle, float, float]]] = [
        [] for _ in range(SPAN_BUCKET_COUNT)
    ]
    span = y_max - y_min
    for triangle in triangles:
        vertex_y = [triangle[key][1] for key in ("v1", "v2", "v3")]
        triangle_y_min = min(vertex_y)
        triangle_y_max = max(vertex_y)
        first = max(
            0,
            min(
                SPAN_BUCKET_COUNT - 1,
                int((triangle_y_min - tolerance - y_min) / span * SPAN_BUCKET_COUNT),
            ),
        )
        last = max(
            0,
            min(
                SPAN_BUCKET_COUNT - 1,
                int((triangle_y_max + tolerance - y_min) / span * SPAN_BUCKET_COUNT),
            ),
        )
        record = (triangle, triangle_y_min, triangle_y_max)
        for index in range(first, last + 1):
            buckets[index].append(record)
    return buckets


def analyze_faces(
    csv_path: Path, stl_path: Path, bad_threshold_um: float = 40.8
) -> list[FaceMetrics]:
    if not math.isfinite(bad_threshold_um) or bad_threshold_um < 0:
        raise ValueError("bad_threshold_um must be a finite value >= 0")

    triangles = read_stl_triangles(str(stl_path))
    bounds = triangle_bbox(triangles)
    if bounds is None:
        raise ValueError(f"STL contains no triangles: {stl_path}")
    y_min, y_max = bounds[0][1], bounds[1][1]
    span = y_max - y_min
    if span <= 0:
        raise ValueError(f"STL has no spanwise extent along y: {stl_path}")

    tolerance = _coordinate_scale(triangles) * 1e-10
    span_buckets = _build_span_buckets(triangles, y_min, y_max, tolerance)
    face_metrics = []
    with csv_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        required_fields = {"x", "y", "h1_um"}
        missing_fields = required_fields.difference(reader.fieldnames or ())
        if missing_fields:
            raise ValueError(
                f"{csv_path} is missing required columns: {', '.join(sorted(missing_fields))}"
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                x = float(row["x"])
                y = float(row["y"])
                h1_um = float(row["h1_um"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{csv_path}:{row_number} has invalid x, y, or h1_um values"
                ) from exc
            if not all(math.isfinite(value) for value in (x, y, h1_um)):
                raise ValueError(
                    f"{csv_path}:{row_number} has non-finite x, y, or h1_um values"
                )

            if y < y_min - tolerance or y > y_max + tolerance:
                raise ValueError(
                    f"{csv_path}:{row_number} span coordinate {y:g} is outside "
                    f"the STL span [{y_min:g}, {y_max:g}]"
                )
            y = min(y_max, max(y_min, y))
            span_fraction = (y - y_min) / span
            bucket_index = min(
                SPAN_BUCKET_COUNT - 1,
                int(span_fraction * SPAN_BUCKET_COUNT),
            )
            records = span_buckets[bucket_index]
            candidate_triangles = [record[0] for record in records]
            if not candidate_triangles:
                raise ValueError(
                    f"{csv_path}:{row_number} has no STL triangles near span y={y:g}"
                )

            segments = _section_segments(candidate_triangles, y, tolerance)
            if not segments:
                raise ValueError(
                    f"{csv_path}:{row_number} has no STL section at span y={y:g}"
                )
            section_x = [point[0] for segment in segments for point in segment]
            chord_min, chord_max = min(section_x), max(section_x)
            chord = chord_max - chord_min
            if chord <= tolerance:
                raise ValueError(
                    f"{csv_path}:{row_number} has no local chord at span y={y:g}"
                )

            x_c = (x - chord_min) / chord
            x_tolerance = max(tolerance / chord, 1e-6)
            if x_c < -x_tolerance or x_c > 1.0 + x_tolerance:
                raise ValueError(
                    f"{csv_path}:{row_number} x/c={x_c:g} is outside the local STL chord"
                )
            x_c = min(1.0, max(0.0, x_c))

            candidate_y_min = min(record[1] for record in records)
            candidate_y_max = max(record[2] for record in records)
            candidate_span = candidate_y_max - candidate_y_min
            if candidate_span <= 0:
                raise ValueError(
                    f"{csv_path}:{row_number} has no spanwise extent in nearby STL triangles"
                )
            local_span_fraction = (y - candidate_y_min) / candidate_span
            local_span_fraction = min(1.0, max(0.0, local_span_fraction))
            try:
                thickness_m = section_thickness(
                    candidate_triangles, local_span_fraction, x_c
                )
            except ValueError as exc:
                raise ValueError(f"{csv_path}:{row_number}: {exc}") from exc

            face_metrics.append(
                FaceMetrics(
                    h1_um=h1_um,
                    thickness_mm=thickness_m * 1000,
                    distance_to_te_mm=abs(chord_max - x) * 1000,
                    chord_mm=chord * 1000,
                    x_c=x_c,
                    bad=h1_um > bad_threshold_um,
                )
            )

    if not face_metrics:
        raise ValueError(f"{csv_path} contains no face rows")
    return face_metrics


def _make_bins(
    samples: list[FaceMetrics],
    value: Callable[[FaceMetrics], float],
    width: float,
) -> list[BinSummary]:
    bin_values: dict[int, list[FaceMetrics]] = {}
    for sample in samples:
        index = math.floor(value(sample) / width)
        bin_values.setdefault(index, []).append(sample)

    return [
        BinSummary(
            lower=index * width,
            upper=(index + 1) * width,
            representative=statistics.median(value(sample) for sample in members),
            count=len(members),
            bad_count=sum(sample.bad for sample in members),
        )
        for index, members in sorted(bin_values.items())
    ]


def _crossings(bins: list[BinSummary], fraction: float) -> list[float]:
    points = [(item.representative, item.bad_fraction) for item in bins]
    crossings = []
    for value, bad_fraction in points:
        if math.isclose(bad_fraction, fraction):
            crossings.append(value)
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        if (y1 - fraction) * (y2 - fraction) < 0:
            crossings.append(x1 + (fraction - y1) * (x2 - x1) / (y2 - y1))
    return sorted(set(crossings))


def _transition(
    bins: list[BinSummary], observed_min: float, observed_max: float
) -> Transition | None:
    observed_range = observed_max - observed_min
    if observed_range <= 0:
        return None
    at_10 = _crossings(bins, 0.10)
    at_90 = _crossings(bins, 0.90)
    if not at_10 or not at_90:
        return None
    x10, x90 = min(
        ((x10, x90) for x10 in at_10 for x90 in at_90),
        key=lambda pair: abs(pair[1] - pair[0]),
    )
    width = abs(x90 - x10)
    return Transition(x10, x90, width, width / observed_range)


def _summary(values: list[float]) -> str:
    if not values:
        return "NA"
    return (
        f"{min(values):.3f} / {statistics.median(values):.3f} / "
        f"{max(values):.3f}"
    )


def _format_bins(title: str, bins: list[BinSummary], unit: str) -> list[str]:
    lines = [
        f"{title} (occupied bins; bin range {unit} | faces | bad | bad%):"
    ]
    for item in bins:
        rate = f"{item.bad_fraction:.1%}"
        lines.append(
            f"  [{item.lower:.2f}, {item.upper:.2f}) | "
            f"{item.count} | {item.bad_count} | {rate}"
        )
    return lines


def format_report(samples: list[FaceMetrics], bad_threshold_um: float = 40.8) -> str:
    if not samples:
        raise ValueError("No face metrics were provided")
    if not math.isfinite(bad_threshold_um) or bad_threshold_um < 0:
        raise ValueError("bad_threshold_um must be a finite value >= 0")

    bad_samples = [sample for sample in samples if sample.bad]
    good_samples = [sample for sample in samples if not sample.bad]
    lines = [
        f"Bad-face threshold: h1 > {bad_threshold_um:g} um",
        f"Faces: {len(samples)} total; {len(bad_samples)} bad; {len(good_samples)} good",
        "Min / median / max (thickness, TE distance, chord in mm; x/c unitless):",
    ]
    for label, group in (("bad", bad_samples), ("good", good_samples)):
        lines.append(
            f"  {label} ({len(group)}): "
            f"thickness {_summary([sample.thickness_mm for sample in group])}; "
            f"distance-to-TE {_summary([sample.distance_to_te_mm for sample in group])}; "
            f"chord {_summary([sample.chord_mm for sample in group])}; "
            f"x/c {_summary([sample.x_c for sample in group])}"
        )

    thickness_bins = _make_bins(
        samples, lambda sample: sample.thickness_mm, LENGTH_BIN_WIDTH_MM
    )
    te_bins = _make_bins(
        samples, lambda sample: sample.distance_to_te_mm, LENGTH_BIN_WIDTH_MM
    )
    xc_bins = _make_bins(samples, lambda sample: sample.x_c, XC_BIN_WIDTH)
    lines.extend(["", *_format_bins("Local absolute thickness", thickness_bins, "mm")])
    lines.extend(["", *_format_bins("Absolute distance to trailing edge", te_bins, "mm")])
    lines.extend(["", *_format_bins("Chord fraction x/c", xc_bins, "x/c")])

    values_by_name = {
        "thickness": [sample.thickness_mm for sample in samples],
        "distance to TE": [sample.distance_to_te_mm for sample in samples],
        "x/c": [sample.x_c for sample in samples],
    }
    bins_by_name = {
        "thickness": thickness_bins,
        "distance to TE": te_bins,
        "x/c": xc_bins,
    }
    transitions = []
    for name in values_by_name:
        values = values_by_name[name]
        transition = _transition(bins_by_name[name], min(values), max(values))
        if transition is not None:
            transitions.append((name, transition))
    if transitions:
        name, sharpest = min(
            transitions, key=lambda item: item[1].relative_width
        )
        lines.extend(
            [
                "",
                "Sharpest 10%-to-90% bad-rate transition "
                "(width normalized by each variable's observed range; "
                "interpolated across occupied-bin medians):",
                f"  {name}: width {sharpest.width:.3f}; "
                f"10% at {sharpest.at_10:.3f}, 90% at {sharpest.at_90:.3f}; "
                f"{sharpest.relative_width:.1%} of observed range",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "No variable has an observed 10%-to-90% bad-rate transition.",
            ]
        )

    thickness_50 = _crossings(thickness_bins, 0.50)
    if thickness_50:
        lines.append(
            f"Local thickness at 50% bad: {min(thickness_50):.3f} mm "
            "(interpolated across occupied-bin medians)"
        )
    else:
        closest_bin = min(
            thickness_bins,
            key=lambda item: abs(item.bad_fraction - 0.50),
        )
        lines.append(
            f"Local thickness closest to 50% bad: "
            f"{closest_bin.representative:.3f} mm "
            f"({closest_bin.bad_fraction:.1%} bad; no 50% crossing)"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="first-layer face CSV")
    parser.add_argument("--stl", type=Path, required=True, help="wing_surface.stl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--bad-threshold-um",
        type=float,
        default=40.8,
        help="Faces with h1 above this value are bad (default: 40.8 um)",
    )
    args = parser.parse_args()

    samples = analyze_faces(args.csv, args.stl, args.bad_threshold_um)
    report = format_report(samples, args.bad_threshold_um)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "bad_face_vs_thickness.txt"
    report_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()

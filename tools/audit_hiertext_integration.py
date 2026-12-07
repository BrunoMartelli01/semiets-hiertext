#!/usr/bin/env python3
"""Audit the HierText -> SemiETS conversion without modifying datasets.

The audit covers the limits that are easy to miss when adapting HierText:

* validity of the 25-point boundary reconstructed by the real loader;
* capacity lost when an image has more instances than transformer queries;
* CTC targets that cannot fit in ``NUM_POINTS`` time steps;
* exact bbox fallbacks and, with ``--source``, fidelity to raw polygons/text.

The source reader is streaming so the 1 GB train annotation does not need to
be loaded into memory.
"""

from __future__ import annotations

import argparse
import gzip
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon


PRINTABLE_ASCII = {chr(code): code - 32 for code in range(32, 127)}
PAD_TOKEN = 96


def _open_text(path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def iter_top_level_array(path, key, chunk_size=1 << 20):
    """Yield objects in a named top-level JSON array using bounded memory."""

    decoder = json.JSONDecoder()
    needle = json.dumps(key)
    with _open_text(path) as handle:
        buffer = ""
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                raise ValueError(f"top-level array {key!r} not found in {path}")
            buffer += chunk
            key_pos = buffer.find(needle)
            if key_pos < 0:
                buffer = buffer[-len(needle) :]
                continue
            array_pos = buffer.find("[", key_pos + len(needle))
            while array_pos < 0:
                chunk = handle.read(chunk_size)
                if not chunk:
                    raise ValueError(f"array opening for {key!r} not found in {path}")
                buffer += chunk
                array_pos = buffer.find("[", key_pos + len(needle))
            buffer = buffer[array_pos + 1 :]
            break

        pos = 0
        eof = False
        while True:
            while pos < len(buffer) and buffer[pos] in " \t\r\n,":
                pos += 1
            if pos < len(buffer) and buffer[pos] == "]":
                return
            try:
                value, end = decoder.raw_decode(buffer, pos)
            except json.JSONDecodeError:
                if eof:
                    raise
                buffer = buffer[pos:]
                pos = 0
                chunk = handle.read(chunk_size)
                if not chunk:
                    eof = True
                else:
                    buffer += chunk
                continue
            yield value
            pos = end
            if pos > chunk_size:
                buffer = buffer[pos:]
                pos = 0


def _sample_cubic(control, count):
    control = np.asarray(control, dtype=np.float64).reshape(4, 2)
    u = np.linspace(0.0, 1.0, count)[:, None]
    one_minus = 1.0 - u
    return (
        one_minus**3 * control[0]
        + 3.0 * one_minus**2 * u * control[1]
        + 3.0 * one_minus * u**2 * control[2]
        + u**3 * control[3]
    )


def bezier_ring(bezier_pts, count):
    control = np.asarray(bezier_pts, dtype=np.float64).reshape(2, 4, 2)
    return np.vstack(
        [_sample_cubic(control[0], count), _sample_cubic(control[1], count)]
    )


def bbox_bezier(bbox):
    x_min, y_min, width, height = map(float, bbox)
    x_max, y_max = x_min + width, y_min + height
    epsilon = min(width, height) * 1e-4
    return np.asarray(
        [
            [x_min, y_min + epsilon],
            [(2 * x_min + x_max) / 3, y_min],
            [(x_min + 2 * x_max) / 3, y_min],
            [x_max, y_min + epsilon],
            [x_max, y_max - epsilon],
            [(2 * x_max + x_min) / 3, y_max],
            [(x_max + 2 * x_min) / 3, y_max],
            [x_min, y_max - epsilon],
        ],
        dtype=np.float64,
    ).reshape(-1)


def usable_polygon(points):
    try:
        polygon = Polygon(points)
    except Exception:
        return False
    return bool(polygon.is_valid and not polygon.is_empty and polygon.area > 0)


def _largest_polygon(geometry):
    if isinstance(geometry, Polygon):
        return geometry
    if isinstance(geometry, (MultiPolygon, GeometryCollection)):
        polygons = [part for part in geometry.geoms if isinstance(part, Polygon)]
        return max(polygons, key=lambda part: part.area) if polygons else None
    return None


def repaired_polygon(points):
    try:
        polygon = Polygon(points)
    except Exception:
        return None, False
    was_valid = polygon.is_valid and polygon.area > 0
    if not was_valid:
        try:
            polygon = polygon.buffer(0)
        except Exception:
            return None, False
    polygon = _largest_polygon(polygon)
    if polygon is None or polygon.is_empty or polygon.area <= 0:
        return None, was_valid
    return polygon, was_valid


def quantiles(values):
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    nonfinite = int((~np.isfinite(array)).sum())
    array = array[np.isfinite(array)]
    if not len(array):
        return {"nonfinite": nonfinite}
    return {
        "min": float(np.min(array)),
        "p01": float(np.quantile(array, 0.01)),
        "p05": float(np.quantile(array, 0.05)),
        "median": float(np.quantile(array, 0.5)),
        "p95": float(np.quantile(array, 0.95)),
        "p99": float(np.quantile(array, 0.99)),
        "max": float(np.max(array)),
        "mean": float(np.mean(array)),
        "nonfinite": nonfinite,
    }


def decode_rec(rec, pad_token=PAD_TOKEN):
    decoded = []
    for token in rec:
        if token == pad_token:
            break
        decoded.append(int(token))
    return decoded


def ctc_min_steps(tokens):
    return len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))


def vertices_to_pixels(vertices, width, height):
    points = []
    for vertex in vertices:
        if isinstance(vertex, dict):
            points.append((float(vertex["x"]), float(vertex["y"])))
        else:
            points.append((float(vertex[0]), float(vertex[1])))
    points = np.asarray(points, dtype=np.float64)
    if len(points) and np.max(np.abs(points)) <= 1.5 and width > 1 and height > 1:
        points[:, 0] *= width
        points[:, 1] *= height
    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)
    return points


def audit_dataset(dataset, num_queries, num_points, pad_token):
    with Path(dataset).open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    images = data["images"]
    annotations = data["annotations"]
    image_by_id = {image["id"]: image for image in images}
    per_image = Counter(annotation["image_id"] for annotation in annotations)
    counts = [per_image.get(image["id"], 0) for image in images]

    raw_valid = 0
    bbox_fallbacks = 0
    ctc_infeasible = 0
    text_over_points = 0
    rec_lengths = []
    ctc_steps = []
    bad_bezier_lengths = 0
    outside_points = 0

    for annotation in annotations:
        bezier = annotation.get("bezier_pts", [])
        if len(bezier) != 16:
            bad_bezier_lengths += 1
            continue
        ring = bezier_ring(bezier, num_points)
        raw_valid += int(usable_polygon(ring))
        bbox_fallbacks += int(
            np.allclose(
                np.asarray(bezier),
                bbox_bezier(annotation["bbox"]),
                rtol=0,
                atol=1e-4,
            )
        )

        image = image_by_id[annotation["image_id"]]
        outside_points += int(
            np.any(ring[:, 0] < -1e-6)
            or np.any(ring[:, 1] < -1e-6)
            or np.any(ring[:, 0] > image["width"] - 1 + 1e-6)
            or np.any(ring[:, 1] > image["height"] - 1 + 1e-6)
        )

        tokens = decode_rec(annotation.get("rec", []), pad_token)
        required = ctc_min_steps(tokens)
        rec_lengths.append(len(tokens))
        ctc_steps.append(required)
        text_over_points += int(len(tokens) > num_points)
        ctc_infeasible += int(required > num_points)

    query_coverage = {}
    for queries in sorted({num_queries, 100, 150, 200, 300, 400}):
        covered = sum(min(count, queries) for count in counts)
        query_coverage[str(queries)] = {
            "covered": covered,
            "excluded": len(annotations) - covered,
            "fraction": covered / len(annotations) if annotations else 1.0,
            "images_over_capacity": sum(count > queries for count in counts),
        }

    return data, {
        "dataset": str(dataset),
        "images": len(images),
        "annotations": len(annotations),
        "unique_image_ids": len(image_by_id),
        "unique_annotation_ids": len({annotation["id"] for annotation in annotations}),
        "instances_per_image": quantiles(counts),
        "query_coverage": query_coverage,
        "loader_boundary": {
            "num_points": num_points,
            "valid": raw_valid,
            "invalid": len(annotations) - raw_valid - bad_bezier_lengths,
            "bad_bezier_length": bad_bezier_lengths,
            "exact_bbox_fallbacks": bbox_fallbacks,
            "outside_image": outside_points,
        },
        "recognition": {
            "pad_token": pad_token,
            "lengths": quantiles(rec_lengths),
            "ctc_required_steps": quantiles(ctc_steps),
            "length_over_num_points": text_over_points,
            "ctc_infeasible_at_num_points": ctc_infeasible,
        },
    }


def audit_source(source, dataset_data, dense_samples=100):
    annotations = {ann["id"]: ann for ann in dataset_data["annotations"]}
    wanted_ids = set(annotations)
    image_by_id = {image["id"]: image for image in dataset_data["images"]}
    wanted_image_ids = set(image_by_id)

    annotation_id = 1
    matched = 0
    ious = []
    hausdorff = []
    area_ratios = []
    original_invalid = 0
    unrecoverable_original = 0
    rec_mismatch = 0
    partial_ascii = 0
    source_text_over_25 = 0
    endpoint_not_source_vertex = 0
    endpoint_not_source_vertex_ids = []
    distortions = []

    for image_id, sample in enumerate(iter_top_level_array(source, "annotations")):
        selected_image = image_id in wanted_image_ids
        width = sample.get("image_width", 0)
        height = sample.get("image_height", 0)
        for paragraph in sample.get("paragraphs", []):
            for line in paragraph.get("lines", []):
                for word in line.get("words", []):
                    vertices = word.get("vertices", [])
                    if len(vertices) < 3:
                        continue
                    current_id = annotation_id
                    annotation_id += 1
                    if not selected_image or current_id not in wanted_ids:
                        continue

                    annotation = annotations[current_id]
                    points = vertices_to_pixels(vertices, width, height)
                    original, was_valid = repaired_polygon(points)
                    original_invalid += int(not was_valid)
                    if original is None:
                        unrecoverable_original += 1
                        continue

                    fitted_ring = bezier_ring(annotation["bezier_pts"], dense_samples)
                    fitted, _ = repaired_polygon(fitted_ring)
                    if fitted is None:
                        continue
                    union = original.union(fitted).area
                    iou = original.intersection(fitted).area / union if union else 0.0
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        distance = original.hausdorff_distance(fitted)
                    area_ratio = fitted.area / original.area
                    ious.append(iou)
                    hausdorff.append(distance)
                    area_ratios.append(area_ratio)

                    endpoints = np.asarray(annotation["bezier_pts"]).reshape(2, 4, 2)[
                        :, [0, 3], :
                    ].reshape(-1, 2)
                    endpoints_changed = any(
                        np.min(np.linalg.norm(points - endpoint, axis=1)) > 1e-4
                        for endpoint in endpoints
                    )
                    endpoint_not_source_vertex += int(endpoints_changed)
                    if endpoints_changed:
                        endpoint_not_source_vertex_ids.append(current_id)
                    distortions.append(
                        {
                            "annotation_id": current_id,
                            "image_id": image_id,
                            "iou": float(iou),
                            "hausdorff_pixels": float(distance),
                            "area_ratio": float(area_ratio),
                            "endpoints_changed": endpoints_changed,
                        }
                    )

                    raw_text = str(word.get("text", "")).strip()
                    ascii_text = "".join(char for char in raw_text if char in PRINTABLE_ASCII)[:100]
                    partial_ascii += int(bool(raw_text) and ascii_text != raw_text[:100])
                    source_text_over_25 += int(len(ascii_text) > 25)
                    expected_rec = [PRINTABLE_ASCII[char] for char in ascii_text]
                    rec_mismatch += int(decode_rec(annotation.get("rec", [])) != expected_rec)
                    matched += 1

    return {
        "source": str(source),
        "wanted_annotations": len(wanted_ids),
        "matched_annotations": matched,
        "missing_annotations": len(wanted_ids) - matched,
        "raw_words_with_vertices_seen": annotation_id - 1,
        "original_invalid": original_invalid,
        "unrecoverable_original": unrecoverable_original,
        "exact_rec_mismatch": rec_mismatch,
        "partially_filtered_non_ascii_or_control_text": partial_ascii,
        "source_ascii_length_over_25": source_text_over_25,
        "bezier_endpoint_not_source_vertex": endpoint_not_source_vertex,
        "bezier_endpoint_not_source_vertex_ids": endpoint_not_source_vertex_ids,
        "polygon_iou": quantiles(ious),
        "hausdorff_pixels": quantiles(hausdorff),
        "fitted_to_original_area_ratio": quantiles(area_ratios),
        "iou_below_0_5": sum(value < 0.5 for value in ious),
        "iou_below_0_75": sum(value < 0.75 for value in ious),
        "worst_polygon_fits": sorted(
            distortions,
            key=lambda item: (item["iou"], -item["hausdorff_pixels"]),
        )[:25],
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", help="converted COCO-like HierText JSON")
    parser.add_argument("--source", help="raw HierText JSON/JSONL, optionally .gz")
    parser.add_argument("--num-queries", type=int, default=100)
    parser.add_argument("--num-points", type=int, default=25)
    parser.add_argument("--pad-token", type=int, default=PAD_TOKEN)
    parser.add_argument("--output", help="write the report as JSON")
    parser.add_argument("--quiet", action="store_true", help="do not print JSON")
    return parser.parse_args()


def main():
    args = parse_args()
    data, dataset_report = audit_dataset(
        args.dataset, args.num_queries, args.num_points, args.pad_token
    )
    report = {"dataset_audit": dataset_report}
    if args.source:
        report["source_fidelity"] = audit_source(args.source, data)
    encoded = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        output = Path(args.output)
        if output.exists():
            raise FileExistsError(f"refusing to overwrite existing report: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + "\n", encoding="utf-8")
    if not args.quiet:
        print(encoded)


if __name__ == "__main__":
    main()

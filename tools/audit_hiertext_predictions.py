#!/usr/bin/env python3
"""Audit SemiETS text polygons without running model inference.

The evaluator currently converts every non-CTW polygon coordinate with ``int()``
and drops polygons rejected by Shapely.  This tool measures independently:

* validity of the floating-point model output;
* validity after the evaluator's truncation and after nearest-integer rounding;
* validity after continuity-based reassignment of the two predicted boundary sides;
* geometry types returned by ``make_valid`` and ``buffer(0)``.

It is intentionally read-only unless ``--output`` is supplied.  An existing report
is never overwritten.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import shapely


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="Detectron text_results.json")
    parser.add_argument("--score-threshold", type=float, default=0.1)
    parser.add_argument("--examples", type=int, default=10)
    parser.add_argument("--output", type=Path, help="Optional new JSON report")
    return parser.parse_args()


def reason_name(reason: object) -> str:
    return str(reason).split("[", 1)[0]


def geometry_stats(coords: np.ndarray) -> Tuple[np.ndarray, Dict[str, object]]:
    geometries = shapely.polygons(coords)
    valid = np.asarray(shapely.is_valid(geometries), dtype=bool)
    empty = np.asarray(shapely.is_empty(geometries), dtype=bool)
    area = np.asarray(shapely.area(geometries), dtype=np.float64)
    reasons = Counter(
        reason_name(reason) for reason in shapely.is_valid_reason(geometries[~valid])
    )
    stats: Dict[str, object] = {
        "valid": int(valid.sum()),
        "invalid": int((~valid).sum()),
        "empty": int(empty.sum()),
        "zero_area": int((area == 0).sum()),
        "invalid_reasons": dict(sorted(reasons.items())),
    }
    return valid, stats


def transition_stats(first: np.ndarray, second: np.ndarray) -> Dict[str, int]:
    return {
        "valid_to_valid": int((first & second).sum()),
        "valid_to_invalid": int((first & ~second).sum()),
        "invalid_to_valid": int((~first & second).sum()),
        "invalid_to_invalid": int((~first & ~second).sum()),
    }


def continuity_reassignment(coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Choose the endpoint assignment that makes both boundary sides continuous.

    The serialized polygon is ``side_a + reversed(side_b)``.  Each cross-section
    contains two predicted endpoints, but a local endpoint swap can make both sides
    cross.  A two-state dynamic program chooses the lowest total adjacent distance,
    anchored to the original assignment at the first cross-section.  This is an audit
    strategy only; it is not automatically a valid repair policy.
    """

    if coords.ndim != 3 or coords.shape[2] != 2 or coords.shape[1] % 2:
        raise ValueError("Expected [detections, even_points, 2] polygon coordinates")

    half = coords.shape[1] // 2
    side_a = coords[:, :half, :]
    side_b = coords[:, half:, :][:, ::-1, :]
    count = coords.shape[0]

    dp_original = np.zeros(count, dtype=np.float64)
    dp_swapped = np.full(count, np.inf, dtype=np.float64)
    previous_original = np.zeros((count, half), dtype=np.uint8)
    previous_swapped = np.zeros((count, half), dtype=np.uint8)

    for index in range(1, half):
        same = np.linalg.norm(side_a[:, index] - side_a[:, index - 1], axis=1)
        same += np.linalg.norm(side_b[:, index] - side_b[:, index - 1], axis=1)
        crossed = np.linalg.norm(side_a[:, index] - side_b[:, index - 1], axis=1)
        crossed += np.linalg.norm(side_b[:, index] - side_a[:, index - 1], axis=1)

        original_from_original = dp_original + same
        original_from_swapped = dp_swapped + crossed
        swapped_from_original = dp_original + crossed
        swapped_from_swapped = dp_swapped + same

        choose_swapped_for_original = original_from_swapped < original_from_original
        choose_swapped_for_swapped = swapped_from_swapped < swapped_from_original
        previous_original[:, index] = choose_swapped_for_original
        previous_swapped[:, index] = choose_swapped_for_swapped

        dp_original = np.minimum(original_from_original, original_from_swapped)
        dp_swapped = np.minimum(swapped_from_original, swapped_from_swapped)

    states = np.zeros((count, half), dtype=bool)
    states[:, -1] = dp_swapped < dp_original
    rows = np.arange(count)
    for index in range(half - 1, 0, -1):
        states[:, index - 1] = np.where(
            states[:, index],
            previous_swapped[rows, index],
            previous_original[rows, index],
        )

    reassigned_a = np.where(states[:, :, None], side_b, side_a)
    reassigned_b = np.where(states[:, :, None], side_a, side_b)
    polygon = np.concatenate([reassigned_a, reassigned_b[:, ::-1, :]], axis=1)
    return polygon, states


def repair_type_stats(geometries: np.ndarray) -> Dict[str, object]:
    type_names = Counter(str(name) for name in shapely.get_type_id(geometries))
    # Shapely's numeric type ids are stable, but names are clearer in the report.
    readable = Counter(str(shapely.get_type_id(geometry)) for geometry in geometries)
    geom_names = Counter(geometry.geom_type for geometry in geometries)
    return {
        "valid": int(np.asarray(shapely.is_valid(geometries), dtype=bool).sum()),
        "nonempty": int((~np.asarray(shapely.is_empty(geometries), dtype=bool)).sum()),
        "geometry_types": dict(sorted(geom_names.items())),
        "geometry_type_ids": dict(sorted(readable.items())),
        "raw_type_id_count": int(sum(type_names.values())),
    }


def make_examples(
    data: Sequence[dict],
    selected_indices: Sequence[int],
    masks: Iterable[Tuple[str, np.ndarray]],
    limit: int,
) -> Dict[str, List[dict]]:
    output: Dict[str, List[dict]] = {}
    for name, mask in masks:
        examples: List[dict] = []
        for local_index in np.flatnonzero(mask)[:limit]:
            source_index = int(selected_indices[int(local_index)])
            record = data[source_index]
            examples.append(
                {
                    "record_index": source_index,
                    "image_id": record["image_id"],
                    "score": record["score"],
                    "rec": record["rec"],
                }
            )
        output[name] = examples
    return output


def main() -> None:
    args = parse_args()
    if args.output is not None and args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing report: {args.output}")
    if not math.isfinite(args.score_threshold):
        raise ValueError("--score-threshold must be finite")

    with args.predictions.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    selected_indices = [
        index for index, record in enumerate(data) if record["score"] > args.score_threshold
    ]
    coords = np.asarray([data[index]["polys"] for index in selected_indices], dtype=np.float64)
    if coords.ndim != 3 or coords.shape[2] != 2:
        raise ValueError(f"Unexpected polygon tensor shape: {coords.shape}")
    if not np.isfinite(coords).all():
        raise ValueError("Prediction coordinates contain NaN or infinity")

    raw_valid, raw_stats = geometry_stats(coords)
    truncated = np.trunc(coords)
    trunc_valid, trunc_stats = geometry_stats(truncated)
    rounded = np.rint(coords)
    round_valid, round_stats = geometry_stats(rounded)

    continuity, states = continuity_reassignment(coords)
    continuity_valid, continuity_stats = geometry_stats(continuity)
    continuity_trunc_valid, continuity_trunc_stats = geometry_stats(np.trunc(continuity))

    raw_geometries = shapely.polygons(coords)
    invalid_geometries = raw_geometries[~raw_valid]
    make_valid_geometries = shapely.make_valid(invalid_geometries)
    buffered_geometries = shapely.buffer(invalid_geometries, 0)

    report = {
        "predictions": str(args.predictions),
        "score_threshold_strictly_greater_than": args.score_threshold,
        "records_total": len(data),
        "records_selected": len(selected_indices),
        "images_selected": len({data[index]["image_id"] for index in selected_indices}),
        "coordinate_shape": list(coords.shape),
        "all_coordinates_finite": True,
        "point_count_distribution": dict(
            sorted(Counter(str(len(data[index]["polys"])) for index in selected_indices).items())
        ),
        "strategies": {
            "raw_float": raw_stats,
            "evaluator_int_truncation": trunc_stats,
            "nearest_integer_rounding": round_stats,
            "continuity_reassignment_float": continuity_stats,
            "continuity_reassignment_int_truncation": continuity_trunc_stats,
        },
        "transitions": {
            "raw_float_to_evaluator_int_truncation": transition_stats(raw_valid, trunc_valid),
            "raw_float_to_nearest_integer_rounding": transition_stats(raw_valid, round_valid),
            "raw_float_to_continuity_reassignment_float": transition_stats(
                raw_valid, continuity_valid
            ),
            "continuity_float_to_continuity_int_truncation": transition_stats(
                continuity_valid, continuity_trunc_valid
            ),
        },
        "continuity_reassignment": {
            "detections_with_any_swapped_cross_section": int(states.any(axis=1).sum()),
            "swapped_cross_sections": int(states.sum()),
            "cross_sections_total": int(states.size),
        },
        "raw_invalid_repairs": {
            "input_invalid": int((~raw_valid).sum()),
            "make_valid": repair_type_stats(make_valid_geometries),
            "buffer_zero": repair_type_stats(buffered_geometries),
        },
        "examples": make_examples(
            data,
            selected_indices,
            [
                ("raw_invalid", ~raw_valid),
                ("valid_float_invalid_after_truncation", raw_valid & ~trunc_valid),
                ("invalid_float_valid_after_continuity", ~raw_valid & continuity_valid),
                ("invalid_after_continuity", ~continuity_valid),
            ],
            args.examples,
        ),
    }

    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(rendered)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Audit teacher predictions as a proxy for HierText pseudo-label quality.

The script consumes the tiled ``text_results.json`` files already produced by
evaluation.  It never feeds validation annotations back into training.  For
each model it reproduces the fixed-float matching protocol over a sweep of
detection thresholds and reports:

* detection and exact-transcription precision/recall/H-mean;
* recognition accuracy conditional on a geometrically matched detection;
* score-bin calibration for detection and end-to-end correctness;
* raw invalid-geometry rates as a function of the score threshold.

The saved predictions do not contain the teacher CTC confidence, so this audit
calibrates the detection confidence and decoded text, not ``T_R`` directly.
"""

import argparse
import gc
import json
import math
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import shapely


SPECIAL_CHARACTERS = "!?.:,*\"()·[]/'"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        metavar="NAME=PATH",
        help="Named text_results.json; repeat for multiple teachers",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
    )
    parser.add_argument(
        "--score-bins",
        type=float,
        nargs="+",
        default=(0.1, 0.4, 0.6, 0.7, 0.8, 0.9, 1.000001),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def parse_named_paths(values: Iterable[str]) -> List[Tuple[str, Path]]:
    result = []
    names = set()
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=PATH, got {value!r}")
        name, raw_path = value.split("=", 1)
        if not name or name in names:
            raise ValueError(f"Invalid or duplicate prediction name {name!r}")
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        names.add(name)
        result.append((name, path))
    return result


def transcription_match(gt: str, prediction: str) -> bool:
    """Match the repository evaluator's None-E2E normalization."""

    gt = gt.upper()
    prediction = prediction.upper()
    if gt == prediction:
        return True
    if not gt:
        return False
    if gt[0] in SPECIAL_CHARACTERS and gt[1:] == prediction:
        return True
    if gt[-1] in SPECIAL_CHARACTERS and gt[:-1] == prediction:
        return True
    return (
        len(gt) >= 2
        and gt[0] in SPECIAL_CHARACTERS
        and gt[-1] in SPECIAL_CHARACTERS
        and gt[1:-1] == prediction
    )


def parse_gt(gt_path: Path) -> Dict[int, Dict[str, object]]:
    if not gt_path.is_file():
        raise FileNotFoundError(gt_path)
    records: Dict[int, Dict[str, object]] = {}
    with zipfile.ZipFile(gt_path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".txt"):
                continue
            image_id = int(Path(name).stem)
            care_points, care_texts, ignore_points = [], [], []
            payload = archive.read(name).decode("utf-8")
            for line in payload.splitlines():
                if not line:
                    continue
                coords_raw, text = line.split(",####", 1)
                coords = np.asarray(
                    [float(value) for value in coords_raw.split(",")],
                    dtype=np.float64,
                ).reshape(-1, 2)
                if text == "###":
                    ignore_points.append(coords)
                else:
                    care_points.append(coords)
                    care_texts.append(text)
            # HierText GT rings are ragged: different words can have a
            # different number of polygon vertices.  Keep an object array
            # instead of coercing them into one rectangular NumPy tensor.
            care = np.empty((len(care_points),), dtype=object)
            care[:] = [shapely.Polygon(points) for points in care_points]
            ignore = np.empty((len(ignore_points),), dtype=object)
            ignore[:] = [shapely.Polygon(points) for points in ignore_points]
            records[image_id] = {
                "care": care,
                "care_texts": care_texts,
                "ignore": ignore,
            }
    return records


def hmean(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def safe_intersection_area(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if len(left) == 0 or len(right) == 0:
        return np.empty((len(left), len(right)), dtype=np.float64)
    with np.errstate(all="ignore"):
        values = shapely.area(shapely.intersection(left[:, None], right[None, :]))
    return np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0)


def build_image_cache(
    gt_record: Dict[str, object], predictions: Sequence[dict], min_threshold: float
) -> Dict[str, object]:
    selected = [item for item in predictions if float(item["score"]) > min_threshold]
    if selected:
        points = np.asarray([item["polys"] for item in selected], dtype=np.float64)
        polygons = shapely.polygons(points)
        valid = np.asarray(shapely.is_valid(polygons), dtype=bool)
        valid &= ~np.asarray(shapely.is_empty(polygons), dtype=bool)
        valid &= np.asarray(shapely.area(polygons), dtype=np.float64) > 0
        scores_all = np.asarray([float(item["score"]) for item in selected])
        texts_all = np.asarray([str(item["rec"]) for item in selected], dtype=object)
        polygons_valid = polygons[valid]
        scores = scores_all[valid]
        texts = texts_all[valid]
    else:
        valid = np.empty((0,), dtype=bool)
        scores_all = np.empty((0,), dtype=np.float64)
        polygons_valid = np.empty((0,), dtype=object)
        scores = np.empty((0,), dtype=np.float64)
        texts = np.empty((0,), dtype=object)

    care = gt_record["care"]
    ignore = gt_record["ignore"]
    care_area = np.asarray(shapely.area(care), dtype=np.float64)
    pred_area = np.asarray(shapely.area(polygons_valid), dtype=np.float64)

    intersection = safe_intersection_area(care, polygons_valid)
    union = care_area[:, None] + pred_area[None, :] - intersection
    iou = np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0,
    )

    ignore_intersection = safe_intersection_area(ignore, polygons_valid)
    ignore_precision = np.divide(
        ignore_intersection,
        pred_area[None, :],
        out=np.zeros_like(ignore_intersection),
        where=pred_area[None, :] > 0,
    )
    pred_ignore = (
        (ignore_precision > 0.5).any(axis=0)
        if len(ignore)
        else np.zeros(len(polygons_valid), dtype=bool)
    )

    return {
        "scores": scores,
        "texts": texts,
        "iou": iou,
        "pred_ignore": pred_ignore,
        "gt_texts": gt_record["care_texts"],
        "raw_scores": scores_all,
        "raw_valid": valid,
    }


def match_at_threshold(cache: Dict[str, object], threshold: float) -> Dict[str, object]:
    scores = cache["scores"]
    selected = np.flatnonzero(scores > threshold)
    iou = cache["iou"][:, selected]
    ignored = cache["pred_ignore"][selected]
    texts = cache["texts"][selected]
    matched_gt = np.zeros(iou.shape[0], dtype=bool)
    matched_pred = np.zeros(iou.shape[1], dtype=bool)
    detection_tp = 0
    e2e_tp = 0
    matched_text_correct = []

    # The repository evaluator iterates GT first and detections second.
    for gt_index in range(iou.shape[0]):
        candidates = np.flatnonzero(
            (iou[gt_index] > 0.5) & ~matched_pred & ~ignored
        )
        if not len(candidates):
            continue
        pred_index = int(candidates[0])
        matched_gt[gt_index] = True
        matched_pred[pred_index] = True
        detection_tp += 1
        correct = transcription_match(
            cache["gt_texts"][gt_index], str(texts[pred_index])
        )
        e2e_tp += int(correct)
        matched_text_correct.append(bool(correct))

    return {
        "gt": int(iou.shape[0]),
        "pred": int((~ignored).sum()),
        "detection_tp": detection_tp,
        "e2e_tp": e2e_tp,
        "matched_text_correct": matched_text_correct,
    }


def calibration_bins(
    cache: Dict[str, object], bin_edges: Sequence[float]
) -> List[Dict[str, object]]:
    scores = cache["scores"]
    ignored = cache["pred_ignore"]
    iou = cache["iou"]
    if len(scores):
        best_gt = np.argmax(iou, axis=0) if iou.shape[0] else np.zeros(len(scores), dtype=int)
        best_iou = np.max(iou, axis=0) if iou.shape[0] else np.zeros(len(scores))
    else:
        best_gt = np.empty((0,), dtype=int)
        best_iou = np.empty((0,), dtype=np.float64)
    output = []
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (scores > lower) & (scores <= upper) & ~ignored
        indices = np.flatnonzero(mask)
        det_correct = best_iou[indices] > 0.5
        e2e_correct = 0
        for pred_index in indices[det_correct]:
            if transcription_match(
                cache["gt_texts"][best_gt[pred_index]],
                str(cache["texts"][pred_index]),
            ):
                e2e_correct += 1
        output.append(
            {
                "lower_exclusive": float(lower),
                "upper_inclusive": float(upper),
                "count": int(len(indices)),
                "detection_correct": int(det_correct.sum()),
                "e2e_correct": int(e2e_correct),
            }
        )
    return output


def aggregate_model(
    name: str,
    path: Path,
    gt: Dict[int, Dict[str, object]],
    thresholds: Sequence[float],
    bin_edges: Sequence[float],
) -> Dict[str, object]:
    started = time.time()
    print(f"[{name}] loading {path}", flush=True)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    grouped: Dict[int, List[dict]] = defaultdict(list)
    for item in data:
        grouped[int(item["image_id"])].append(item)
    del data

    totals = {
        threshold: {"gt": 0, "pred": 0, "detection_tp": 0, "e2e_tp": 0}
        for threshold in thresholds
    }
    text_correct = {threshold: [] for threshold in thresholds}
    bins = [
        {
            "lower_exclusive": float(lower),
            "upper_inclusive": float(upper),
            "count": 0,
            "detection_correct": 0,
            "e2e_correct": 0,
        }
        for lower, upper in zip(bin_edges[:-1], bin_edges[1:])
    ]
    geometry = {
        threshold: {"input": 0, "raw_valid": 0, "raw_invalid": 0}
        for threshold in thresholds
    }

    for count, image_id in enumerate(sorted(gt), 1):
        cache = build_image_cache(gt[image_id], grouped.get(image_id, []), min(thresholds))
        raw_scores = cache["raw_scores"]
        raw_valid = cache["raw_valid"]
        for threshold in thresholds:
            raw_selected = raw_scores > threshold
            geometry[threshold]["input"] += int(raw_selected.sum())
            geometry[threshold]["raw_valid"] += int((raw_selected & raw_valid).sum())
            geometry[threshold]["raw_invalid"] += int((raw_selected & ~raw_valid).sum())
            result = match_at_threshold(cache, threshold)
            for key in ("gt", "pred", "detection_tp", "e2e_tp"):
                totals[threshold][key] += result[key]
            text_correct[threshold].extend(result["matched_text_correct"])
        for index, item in enumerate(calibration_bins(cache, bin_edges)):
            for key in ("count", "detection_correct", "e2e_correct"):
                bins[index][key] += item[key]
        if count % 200 == 0:
            print(f"[{name}] matched {count}/{len(gt)} images", flush=True)

    sweep = []
    for threshold in thresholds:
        values = totals[threshold]
        det_precision = values["detection_tp"] / values["pred"] if values["pred"] else 0.0
        det_recall = values["detection_tp"] / values["gt"] if values["gt"] else 0.0
        e2e_precision = values["e2e_tp"] / values["pred"] if values["pred"] else 0.0
        e2e_recall = values["e2e_tp"] / values["gt"] if values["gt"] else 0.0
        matched = len(text_correct[threshold])
        sweep.append(
            {
                "threshold_strictly_greater_than": float(threshold),
                **values,
                "detection": {
                    "precision": det_precision,
                    "recall": det_recall,
                    "hmean": hmean(det_precision, det_recall),
                },
                "e2e": {
                    "precision": e2e_precision,
                    "recall": e2e_recall,
                    "hmean": hmean(e2e_precision, e2e_recall),
                },
                "recognition_accuracy_given_detection_match": (
                    sum(text_correct[threshold]) / matched if matched else 0.0
                ),
                "geometry": geometry[threshold],
            }
        )

    for item in bins:
        count = item["count"]
        item["detection_precision_proxy"] = item["detection_correct"] / count if count else 0.0
        item["e2e_precision_proxy"] = item["e2e_correct"] / count if count else 0.0
        item["recognition_accuracy_given_detection_proxy"] = (
            item["e2e_correct"] / item["detection_correct"]
            if item["detection_correct"]
            else 0.0
        )

    best_detection = max(sweep, key=lambda item: item["detection"]["hmean"])
    best_e2e = max(sweep, key=lambda item: item["e2e"]["hmean"])
    report = {
        "name": name,
        "predictions": str(path),
        "images": len(gt),
        "threshold_sweep": sweep,
        "calibration_bins": bins,
        "best_detection_threshold_on_validation": best_detection[
            "threshold_strictly_greater_than"
        ],
        "best_e2e_threshold_on_validation": best_e2e[
            "threshold_strictly_greater_than"
        ],
        "elapsed_seconds": time.time() - started,
    }
    print(
        f"[{name}] done in {report['elapsed_seconds']:.1f}s; "
        f"best E2E threshold={report['best_e2e_threshold_on_validation']}",
        flush=True,
    )
    del grouped
    gc.collect()
    return report


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    predictions = parse_named_paths(args.prediction)
    thresholds = sorted(set(float(value) for value in args.thresholds))
    bin_edges = sorted(set(float(value) for value in args.score_bins))
    if not thresholds or not all(math.isfinite(value) for value in thresholds):
        raise ValueError("Thresholds must be finite")
    if len(bin_edges) < 2 or not all(math.isfinite(value) for value in bin_edges):
        raise ValueError("At least two finite score-bin edges are required")

    print(f"Loading GT {args.gt}", flush=True)
    gt = parse_gt(args.gt)
    report = {
        "ground_truth": str(args.gt),
        "protocol": {
            "polygon_mode": "float/drop-invalid",
            "iou_constraint": 0.5,
            "ignore_area_precision_constraint": 0.5,
            "lexicon": False,
            "note": (
                "Validation-only diagnostic. Saved JSON lacks CTC confidence; "
                "detection score is the only swept confidence."
            ),
        },
        "thresholds": thresholds,
        "score_bins": bin_edges,
        "models": [],
    }
    for name, path in predictions:
        report["models"].append(
            aggregate_model(name, path, gt, thresholds, bin_edges)
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

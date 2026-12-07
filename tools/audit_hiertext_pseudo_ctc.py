#!/usr/bin/env python3
"""Sample HierText tiles and audit SemiETS detection/CTC pseudo confidence.

Unlike ``text_results.json``, the in-training ``gen_coarse_label`` path keeps
both the detection score and the CTC beam confidence.  This diagnostic runs a
deterministic set of validation tiles through teacher checkpoints, maps their
predictions back to page coordinates, and measures threshold pairs against GT.
Validation annotations are used read-only and never enter a training loader.
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import shapely
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_hiertext_pseudo_quality import (
    hmean,
    parse_gt,
    safe_intersection_area,
    transcription_match,
)


def bootstrap_adet(config: Path) -> None:
    """Import AdelaiDet while insulating this script's CLI from builtin.py.

    ``adet.data.__init__`` imports ``adet.data.builtin``, whose legacy
    module-level parser consumes ``sys.argv`` and expects Detectron2's
    ``--config-file`` arguments.  Give that parser a minimal compatible argv,
    then restore this diagnostic's original command line.
    """
    global AdetCheckpointer
    global DatasetCatalog
    global DatasetMapperWithBasis
    global build_semi_wrapper
    global expand_dataset_dicts
    global get_cfg_semi

    original_argv = sys.argv[:]
    sys.argv = [original_argv[0], "--config-file", str(config)]
    try:
        from detectron2.data import DatasetCatalog as _DatasetCatalog

        import adet.modeling  # noqa: F401 - registers model components
        from adet.checkpoint import AdetCheckpointer as _AdetCheckpointer
        from adet.config import get_cfg_semi as _get_cfg_semi
        from adet.data.dataset_mapper import (
            DatasetMapperWithBasis as _DatasetMapperWithBasis,
        )
        from adet.data.hiertext_tiling import (
            expand_dataset_dicts as _expand_dataset_dicts,
        )
        from adet.modeling.utils.build_semi import (
            build_semi_wrapper as _build_semi_wrapper,
        )
    finally:
        sys.argv = original_argv

    AdetCheckpointer = _AdetCheckpointer
    DatasetCatalog = _DatasetCatalog
    DatasetMapperWithBasis = _DatasetMapperWithBasis
    build_semi_wrapper = _build_semi_wrapper
    expand_dataset_dicts = _expand_dataset_dicts
    get_cfg_semi = _get_cfg_semi


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", action="append", required=True, metavar="NAME=PATH"
    )
    parser.add_argument("--samples", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--det-thresholds",
        type=float,
        nargs="+",
        default=(0.4, 0.6, 0.7, 0.8, 0.9),
    )
    parser.add_argument(
        "--ctc-thresholds",
        type=float,
        nargs="+",
        default=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9),
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def parse_named_paths(values: Sequence[str]) -> List[Tuple[str, Path]]:
    output = []
    seen = set()
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=PATH, got {value!r}")
        name, raw_path = value.split("=", 1)
        path = Path(raw_path)
        if not name or name in seen:
            raise ValueError(f"Invalid or duplicate checkpoint name {name!r}")
        if not path.is_file():
            raise FileNotFoundError(path)
        output.append((name, path))
        seen.add(name)
    return output


def decode_tokens(tokens: np.ndarray, labels: Sequence[str], blank: int) -> str:
    return "".join(labels[int(token)] for token in tokens if int(token) < blank)


def fully_contained(geometries: np.ndarray, valid_box: Tuple[float, ...]) -> np.ndarray:
    if not len(geometries):
        return np.empty((0,), dtype=bool)
    bounds = np.asarray(shapely.bounds(geometries), dtype=np.float64)
    x0, y0, x1, y1 = valid_box
    return (
        (bounds[:, 0] >= x0)
        & (bounds[:, 1] >= y0)
        & (bounds[:, 2] <= x1)
        & (bounds[:, 3] <= y1)
    )


def tile_valid_box(sample: dict) -> Tuple[float, float, float, float]:
    x0, y0 = float(sample["tile_x0"]), float(sample["tile_y0"])
    x1, y1 = float(sample["tile_x1"]), float(sample["tile_y1"])
    width = float(sample["tile_original_width"])
    height = float(sample["tile_original_height"])
    margin = float(sample["tile_border_margin"])
    return (
        x0 + (margin if x0 > 0 else 0.0),
        y0 + (margin if y0 > 0 else 0.0),
        x1 - (margin if x1 < width else 0.0),
        y1 - (margin if y1 < height else 0.0),
    )


def make_sample_records(cfg, records: Sequence[dict], count: int, seed: int) -> List[dict]:
    if count <= 0:
        raise ValueError("--samples must be positive")
    image_indices = np.linspace(0, len(records) - 1, min(count, len(records)), dtype=int)
    samples = []
    for image_index in image_indices:
        record = records[int(image_index)]
        tiles = expand_dataset_dicts(
            [record],
            cfg.TEST.HIERTEXT_TILE.SIZE,
            cfg.TEST.HIERTEXT_TILE.OVERLAP,
            cfg.TEST.HIERTEXT_TILE.BORDER_MARGIN,
        )
        rng = np.random.RandomState(seed + int(record["image_id"]))
        samples.append(tiles[int(rng.randint(0, len(tiles)))])
    return samples


def geometry_matrices(
    care: np.ndarray, ignore: np.ndarray, polygons: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    care_area = np.asarray(shapely.area(care), dtype=np.float64)
    pred_area = np.asarray(shapely.area(polygons), dtype=np.float64)
    intersection = safe_intersection_area(care, polygons)
    union = care_area[:, None] + pred_area[None, :] - intersection
    iou = np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 0
    )
    ignore_intersection = safe_intersection_area(ignore, polygons)
    ignore_precision = np.divide(
        ignore_intersection,
        pred_area[None, :],
        out=np.zeros_like(ignore_intersection),
        where=pred_area[None, :] > 0,
    )
    ignored = (
        (ignore_precision > 0.5).any(axis=0)
        if len(ignore)
        else np.zeros(len(polygons), dtype=bool)
    )
    return iou, ignored


def match_cache(cache: dict, det_threshold: float, ctc_threshold: float) -> dict:
    selected = np.flatnonzero(
        (cache["det_scores"] > det_threshold)
        & (cache["ctc_scores"] > ctc_threshold)
    )
    iou = cache["iou"][:, selected]
    ignored = cache["ignored"][selected]
    texts = cache["texts"][selected]
    matched_pred = np.zeros(len(selected), dtype=bool)
    detection_tp = 0
    e2e_tp = 0
    for gt_index in range(iou.shape[0]):
        candidates = np.flatnonzero(
            (iou[gt_index] > 0.5) & ~matched_pred & ~ignored
        )
        if not len(candidates):
            continue
        pred_index = int(candidates[0])
        matched_pred[pred_index] = True
        detection_tp += 1
        e2e_tp += int(
            transcription_match(cache["gt_texts"][gt_index], str(texts[pred_index]))
        )
    return {
        "gt": int(iou.shape[0]),
        "pred": int((~ignored).sum()),
        "detection_tp": detection_tp,
        "e2e_tp": e2e_tp,
        "boundary_invalid": int(
            (
                (cache["invalid_det_scores"] > det_threshold)
                & (cache["invalid_ctc_scores"] > ctc_threshold)
            ).sum()
        ),
    }


def infer_checkpoint(
    model,
    mapper,
    cfg,
    checkpoint: Path,
    samples: Sequence[dict],
    gt: Dict[int, dict],
) -> Tuple[List[dict], float]:
    started = time.time()
    AdetCheckpointer(model).load(str(checkpoint))
    model.eval()
    caches = []
    with torch.no_grad():
        for index, raw_sample in enumerate(samples, 1):
            sample = mapper(raw_sample)
            pred, images = model.teacher.forward_model([sample])
            result = model.gen_coarse_label(
                **pred,
                image_sizes=images.image_sizes,
                threshold=cfg.SSL.PSEUDO_LABEL_INITIAL_SCORE_THR,
                use_task_specific_matcher=cfg.SSL.USE_SEPERATE_MATCHER,
                use_spotting_NMS=cfg.SSL.USE_SPOTTING_NMS,
            )[0]

            tile_width = float(sample["width"])
            tile_height = float(sample["height"])
            image_height, image_width = images.image_sizes[0]
            boundary = result.bd.detach().cpu().numpy().copy()
            boundary[..., 0::2] *= tile_width / float(image_width)
            boundary[..., 1::2] *= tile_height / float(image_height)
            first = boundary[..., :2]
            second = boundary[..., 2:]
            polygons = np.concatenate([first, second[:, ::-1, :]], axis=1)
            polygons[..., 0] += float(sample["tile_x0"])
            polygons[..., 1] += float(sample["tile_y0"])

            valid_box = tile_valid_box(sample)
            if len(polygons):
                xs, ys = polygons[..., 0], polygons[..., 1]
                keep = (
                    (xs.min(axis=1) >= valid_box[0])
                    & (ys.min(axis=1) >= valid_box[1])
                    & (xs.max(axis=1) <= valid_box[2])
                    & (ys.max(axis=1) <= valid_box[3])
                )
            else:
                keep = np.empty((0,), dtype=bool)
            polygons = polygons[keep]
            det_scores = result.scores.detach().cpu().numpy()[keep]
            ctc_scores = result.ctc_scores.detach().cpu().numpy()[keep]
            recs = result.recs.detach().cpu().numpy()[keep]
            texts = np.asarray(
                [decode_tokens(tokens, model.CTLABELS, model.voc_size) for tokens in recs],
                dtype=object,
            )
            raw_polygons = (
                shapely.polygons(polygons)
                if len(polygons)
                else np.empty((0,), dtype=object)
            )
            geometry_valid = np.asarray(shapely.is_valid(raw_polygons), dtype=bool)
            geometry_valid &= ~np.asarray(shapely.is_empty(raw_polygons), dtype=bool)
            geometry_valid &= np.asarray(shapely.area(raw_polygons), dtype=np.float64) > 0
            if result.has("bd_valid"):
                geometry_valid &= result.bd_valid.detach().cpu().numpy()[keep].astype(bool)

            invalid_det_scores = det_scores[~geometry_valid]
            invalid_ctc_scores = ctc_scores[~geometry_valid]
            pred_polygons = raw_polygons[geometry_valid]
            det_scores = det_scores[geometry_valid]
            ctc_scores = ctc_scores[geometry_valid]
            texts = texts[geometry_valid]

            image_gt = gt[int(sample["image_id"])]
            care_keep = fully_contained(image_gt["care"], valid_box)
            ignore_keep = fully_contained(image_gt["ignore"], valid_box)
            care = image_gt["care"][care_keep]
            ignore = image_gt["ignore"][ignore_keep]
            gt_texts = np.asarray(image_gt["care_texts"], dtype=object)[care_keep].tolist()
            iou, ignored = geometry_matrices(care, ignore, pred_polygons)
            caches.append(
                {
                    "det_scores": det_scores,
                    "ctc_scores": ctc_scores,
                    "texts": texts,
                    "invalid_det_scores": invalid_det_scores,
                    "invalid_ctc_scores": invalid_ctc_scores,
                    "iou": iou,
                    "ignored": ignored,
                    "gt_texts": gt_texts,
                }
            )
            if index % 32 == 0:
                print(f"  inferred {index}/{len(samples)} tiles", flush=True)
    return caches, time.time() - started


def summarize_grid(
    caches: Sequence[dict], det_thresholds: Sequence[float], ctc_thresholds: Sequence[float]
) -> List[dict]:
    grid = []
    for det_threshold in det_thresholds:
        for ctc_threshold in ctc_thresholds:
            total = {
                "gt": 0,
                "pred": 0,
                "detection_tp": 0,
                "e2e_tp": 0,
                "boundary_invalid": 0,
            }
            for cache in caches:
                item = match_cache(cache, det_threshold, ctc_threshold)
                for key in total:
                    total[key] += item[key]
            det_p = total["detection_tp"] / total["pred"] if total["pred"] else 0.0
            det_r = total["detection_tp"] / total["gt"] if total["gt"] else 0.0
            e2e_p = total["e2e_tp"] / total["pred"] if total["pred"] else 0.0
            e2e_r = total["e2e_tp"] / total["gt"] if total["gt"] else 0.0
            grid.append(
                {
                    "det_threshold_strictly_greater_than": float(det_threshold),
                    "ctc_threshold_strictly_greater_than": float(ctc_threshold),
                    **total,
                    "detection": {
                        "precision": det_p,
                        "recall": det_r,
                        "hmean": hmean(det_p, det_r),
                    },
                    "e2e": {
                        "precision": e2e_p,
                        "recall": e2e_r,
                        "hmean": hmean(e2e_p, e2e_r),
                    },
                    "recognition_accuracy_given_detection_match": (
                        total["e2e_tp"] / total["detection_tp"]
                        if total["detection_tp"]
                        else 0.0
                    ),
                    "boundary_invalid_rate": (
                        total["boundary_invalid"] / total["pred"]
                        if total["pred"]
                        else 0.0
                    ),
                }
            )
    return grid


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    bootstrap_adet(args.config)
    checkpoints = parse_named_paths(args.checkpoint)
    cfg = get_cfg_semi()
    cfg.merge_from_file(str(args.config))
    cfg.freeze()
    gt = parse_gt(args.gt)
    records = DatasetCatalog.get("hiertext_test")
    samples = make_sample_records(cfg, records, args.samples, args.seed)
    mapper = DatasetMapperWithBasis(cfg, False)
    model = build_semi_wrapper(cfg)
    model.eval()

    report = {
        "config": str(args.config),
        "ground_truth": str(args.gt),
        "sample_count": len(samples),
        "seed": args.seed,
        "image_ids": [int(item["image_id"]) for item in samples],
        "tile_indices": [int(item["tile_index"]) for item in samples],
        "det_thresholds": sorted(set(args.det_thresholds)),
        "ctc_thresholds": sorted(set(args.ctc_thresholds)),
        "models": [],
        "limitations": [
            "Deterministic validation-tile sample, not an unbiased benchmark result.",
            "Threshold selection on this sample must be confirmed on a separate run.",
            "The grid filters before greedy matching; the loss filters recognition after matching.",
        ],
    }
    for name, checkpoint in checkpoints:
        print(f"[{name}] {checkpoint}", flush=True)
        caches, elapsed = infer_checkpoint(
            model, mapper, cfg, checkpoint, samples, gt
        )
        grid = summarize_grid(caches, report["det_thresholds"], report["ctc_thresholds"])
        best = max(grid, key=lambda item: item["e2e"]["hmean"])
        report["models"].append(
            {
                "name": name,
                "checkpoint": str(checkpoint),
                "elapsed_seconds": elapsed,
                "grid": grid,
                "best_validation_sample_pair": {
                    "det_threshold": best["det_threshold_strictly_greater_than"],
                    "ctc_threshold": best["ctc_threshold_strictly_greater_than"],
                    "e2e": best["e2e"],
                },
            }
        )
        del caches
        gc.collect()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()

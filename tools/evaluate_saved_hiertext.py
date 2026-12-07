#!/usr/bin/env python3
"""Evaluate an existing text_results.json without rerunning GPU inference."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from adet.evaluation.hiertext_geometry import POLYGON_MODES
from adet.evaluation.text_evaluation_all import TextEvaluator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--polygon-mode", choices=POLYGON_MODES, required=True)
    parser.add_argument(
        "--reuse-detection-zip",
        type=Path,
        help="Evaluate an already generated det.zip instead of rebuilding it",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if not args.predictions.is_file():
        raise FileNotFoundError(args.predictions)
    if not args.gt.is_file():
        raise FileNotFoundError(args.gt)
    if args.reuse_detection_zip is not None and not args.reuse_detection_zip.is_file():
        raise FileNotFoundError(args.reuse_detection_zip)
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to reuse output directory: {args.output_dir}")
    args.output_dir.mkdir(parents=True)

    evaluator = TextEvaluator.__new__(TextEvaluator)
    evaluator.dataset_name = "hiertext"
    evaluator.lexicon_type = None
    evaluator._hiertext_polygon_mode = args.polygon_mode
    evaluator._text_eval_gt_path = str(args.gt)
    evaluator._word_spotting = False
    evaluator._output_dir = str(args.output_dir)
    evaluator._logger = logging.getLogger("evaluate_saved_hiertext")

    if args.reuse_detection_zip is None:
        temp_dir = args.output_dir / "temp_det_results"
        evaluator.to_eval_format(str(args.predictions), str(temp_dir))
        result_path, _ = evaluator.sort_detection(str(temp_dir))
        result_path = Path(result_path)
    else:
        result_path = args.reuse_detection_zip
    result = evaluator.evaluate_with_official_code(result_path, str(args.gt))
    per_sample_count = len(result.pop("per_sample", {}))

    report = {
        "predictions": str(args.predictions),
        "detection_zip": str(result_path),
        "detection_zip_sha256": sha256(result_path),
        "gt": str(args.gt),
        "gt_sha256": sha256(args.gt),
        "polygon_mode": args.polygon_mode,
        "per_sample_count_not_serialized": per_sample_count,
        "result": result,
    }
    result_json = args.output_dir / "evaluation.json"
    with result_json.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

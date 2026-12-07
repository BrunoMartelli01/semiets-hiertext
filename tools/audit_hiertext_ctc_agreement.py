#!/usr/bin/env python3
"""Measure whether two teacher views recover reliable medium-confidence text."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import shapely
import torch

import audit_hiertext_pseudo_ctc as audit


def reference_attention(value, shapes, _start, locations, weights, _step):
    from adet.layers.ms_deform_attn import ms_deform_attn_core_pytorch

    return ms_deform_attn_core_pytorch(value, shapes, locations, weights)


def infer_view(model, sample, det_threshold, spotting_nms):
    outputs, images = model.teacher.forward_model([sample])
    result = model.gen_coarse_label(
        **outputs,
        image_sizes=images.image_sizes,
        threshold=det_threshold,
        use_task_specific_matcher=False,
        use_spotting_NMS=spotting_nms,
    )[0]
    image_height, image_width = images.image_sizes[0]
    boundary = result.bd.cpu().numpy().copy()
    boundary[..., 0::2] *= sample["width"] / image_width
    boundary[..., 1::2] *= sample["height"] / image_height
    points = np.concatenate((boundary[..., :2], boundary[:, ::-1, 2:]), axis=1)
    points = points + np.array([sample["tile_x0"], sample["tile_y0"]])
    tokens = result.recs.cpu().numpy()
    confidence = result.ctc_scores.cpu().numpy()
    if not len(points):
        return np.empty(0, dtype=object), tokens, confidence

    polygons = shapely.polygons(points)
    keep = shapely.is_valid(polygons) & (shapely.area(polygons) > 0)
    keep &= audit.fully_contained(polygons, audit.tile_valid_box(sample))
    keep &= (tokens < model.voc_size).any(axis=1)
    if result.has("bd_valid"):
        keep &= result.bd_valid.cpu().numpy().astype(bool)
    return polygons[keep], tokens[keep], confidence[keep]


def match_by_iou(left, right, eligible_right):
    """One-to-one pairing by descending IoU, before comparing transcripts."""
    empty = np.empty(0, dtype=object)
    iou, _ = audit.geometry_matrices(left, empty, right)
    i, j = np.nonzero((iou > 0.5) & eligible_right[None, :])
    order = np.argsort(-iou[i, j], kind="stable")
    partner = np.full(len(left), -1, dtype=int)
    claimed = np.zeros(len(right), dtype=bool)
    for k in order:
        anchor, confirm = i[k], j[k]
        if partner[anchor] < 0 and not claimed[confirm]:
            partner[anchor] = confirm
            claimed[confirm] = True
    return partner


def score_tile(model, anchor, second, valid_box, gt):
    polygons, tokens, ctc = anchor
    other_polygons, other_tokens, other_ctc = second
    medium = (ctc > 0.5) & (ctc <= 0.7)
    supported = np.zeros(len(polygons), dtype=bool)
    has_partner = np.zeros(len(polygons), dtype=bool)
    # Pair all anchor detections that can contribute a text target, so a
    # medium-confidence candidate cannot reuse a stronger candidate's mate.
    anchors = np.flatnonzero(ctc > 0.5)
    partners = match_by_iou(polygons[anchors], other_polygons, other_ctc > 0.5)
    paired = partners >= 0
    has_partner[anchors[paired]] = True
    supported[anchors[paired]] = (tokens[anchors[paired]] == other_tokens[partners[paired]]).all(axis=1)

    care_mask = audit.fully_contained(gt["care"], valid_box)
    iou, ignored = audit.geometry_matrices(gt["care"][care_mask], gt["ignore"], polygons)
    target_texts = np.asarray(gt["care_texts"], dtype=object)[care_mask]
    matched = np.zeros(len(polygons), dtype=bool)
    correct = np.zeros(len(polygons), dtype=bool)
    available = ~ignored
    for row, target in zip(iou, target_texts):
        candidates = np.flatnonzero((row > 0.5) & available)
        if len(candidates):
            candidate = candidates[0]
            available[candidate] = False
            matched[candidate] = True
            prediction = audit.decode_tokens(tokens[candidate], model.CTLABELS, model.voc_size)
            correct[candidate] = audit.transcription_match(target, prediction)

    def count(mask):
        return {
            "raw": int(mask.sum()),
            "care": int((mask & ~ignored).sum()),
            "geometry_correct": int((mask & matched).sum()),
            "text_correct": int((mask & correct).sum()),
        }

    return {
        "high": count(ctc > 0.7),
        "medium": count(medium),
        "medium_geometric_pair": count(medium & has_partner),
        "medium_confirmed": count(medium & supported),
    }, int(care_mask.sum())


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--exclude-sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=192)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shards <= args.samples:
        parser.error("Require 0 <= shard index < shards <= samples")
    if args.output.exists():
        raise FileExistsError(args.output)

    torch.set_num_threads(args.threads)
    audit.bootstrap_adet(args.config)
    from adet.layers.ms_deform_attn import _MSDeformAttnFunction

    cfg = audit.get_cfg_semi()
    cfg.merge_from_file(str(args.config))
    cfg.MODEL.DEVICE = "cpu"
    cfg.freeze()
    gt = audit.parse_gt(args.gt)
    with args.exclude_sample.open() as handle:
        excluded = set(json.load(handle)["image_ids"])
    records = [record for record in audit.DatasetCatalog.get("hiertext_test")
               if record["image_id"] not in excluded]
    all_samples = audit.make_sample_records(cfg, records, args.samples, args.seed)
    samples = all_samples[args.shard_index::args.shards]
    mappers = []
    for scale in (800, 640):
        view_cfg = cfg.clone()
        view_cfg.defrost()
        view_cfg.INPUT.MIN_SIZE_TEST = scale
        view_cfg.INPUT.MAX_SIZE_TEST = scale
        mappers.append(audit.DatasetMapperWithBasis(view_cfg, False))

    model = audit.build_semi_wrapper(cfg)
    audit.AdetCheckpointer(model).load(str(args.checkpoint))
    model.eval()
    totals = {}
    care_count = 0
    start = time.monotonic()
    print(f"Audit on {len(samples)} tiles at 800/640 px, reference attention on CPU", flush=True)
    with patch.object(_MSDeformAttnFunction, "apply", reference_attention), torch.no_grad():
        for index, record in enumerate(samples, 1):
            anchor, second = [
                infer_view(model, mapper(record), cfg.SSL.PSEUDO_LABEL_INITIAL_SCORE_THR,
                           cfg.SSL.USE_SPOTTING_NMS)
                for mapper in mappers
            ]
            counts, gt_words = score_tile(model, anchor, second, audit.tile_valid_box(record),
                                         gt[record["image_id"]])
            care_count += gt_words
            for label, values in counts.items():
                totals.setdefault(label, Counter()).update(values)
            if index == 1 or index % 16 == 0 or index == len(samples):
                print(f"{index}/{len(samples)} tiles, {time.monotonic() - start:.1f}s, "
                      f"confirmed={dict(totals['medium_confirmed'])}", flush=True)

    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_hash(args.checkpoint),
        "config": str(args.config),
        "gt": str(args.gt),
        "gt_sha256": file_hash(args.gt),
        "excluded_sample": str(args.exclude_sample),
        "backend": "CPU float32, repository PyTorch deformable attention reference",
        "scales": [800, 640],
        "seed": args.seed,
        "shard_index": args.shard_index,
        "shards": args.shards,
        "total_sample_count": len(all_samples),
        "sample_count": len(samples),
        "image_ids": [record["image_id"] for record in samples],
        "tile_indices": [record["tile_index"] for record in samples],
        "gt_words": care_count,
        "elapsed_seconds": time.monotonic() - start,
        "groups": totals,
    }
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()

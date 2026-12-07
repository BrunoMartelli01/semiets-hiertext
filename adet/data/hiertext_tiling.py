"""Tile helpers for dense HierText training and inference.

The historical SemiETS pipeline processes one full image with 100 object
queries.  HierText frequently contains more than 100 words, so this module
provides a config-gated tiling path without changing the model architecture or
the pretrained query embeddings.
"""

import copy

import numpy as np
from detectron2.data import DatasetCatalog

from .semi_build import build_detection_test_loader


def tile_starts(length, tile_size, overlap):
    """Return deterministic starts that cover an axis, including its end."""

    length = int(length)
    tile_size = int(tile_size)
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1)")
    if length <= tile_size:
        return [0]
    stride = max(1, int(round(tile_size * (1.0 - overlap))))
    starts = list(range(0, length - tile_size + 1, stride))
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def tile_windows(height, width, tile_size, overlap):
    """Return ``(x0, y0, x1, y1)`` windows in row-major order."""

    tile_h, tile_w = (int(tile_size[0]), int(tile_size[1]))
    return [
        (x0, y0, min(x0 + tile_w, int(width)), min(y0 + tile_h, int(height)))
        for y0 in tile_starts(height, tile_h, overlap)
        for x0 in tile_starts(width, tile_w, overlap)
    ]


def random_tile_window(height, width, tile_size, anchor_box=None):
    """Sample one crop, optionally constrained to contain an XYXY box."""

    tile_h, tile_w = (int(tile_size[0]), int(tile_size[1]))
    crop_h = min(tile_h, int(height))
    crop_w = min(tile_w, int(width))
    if anchor_box is None:
        y0 = 0 if height <= crop_h else int(np.random.randint(0, height - crop_h + 1))
        x0 = 0 if width <= crop_w else int(np.random.randint(0, width - crop_w + 1))
    else:
        ax0, ay0, ax1, ay1 = [float(value) for value in anchor_box]

        def anchored_start(low_edge, high_edge, crop, full):
            low = max(0, int(np.ceil(high_edge - crop)))
            high = min(int(np.floor(low_edge)), full - crop)
            if low <= high:
                return int(np.random.randint(low, high + 1))
            center = 0.5 * (low_edge + high_edge)
            return int(np.clip(round(center - crop / 2.0), 0, full - crop))

        x0 = anchored_start(ax0, ax1, crop_w, int(width))
        y0 = anchored_start(ay0, ay1, crop_h, int(height))
    return x0, y0, x0 + crop_w, y0 + crop_h


def anchor_box_fits_tile(
    box_xyxy, image_height, image_width, tile_size, border_margin
):
    """Whether a box plus its required internal margin fits in one tile.

    The margin is not required where the annotation touches an outer image
    boundary, matching :func:`valid_local_box`. Oversized annotations cannot
    be crop anchors because centering a tile on them can yield an empty labeled
    sample after the fully-contained-instance filter.
    """

    tile_h, tile_w = (int(tile_size[0]), int(tile_size[1]))
    crop_h = min(tile_h, int(image_height))
    crop_w = min(tile_w, int(image_width))
    x0, y0, x1, y1 = [float(value) for value in box_xyxy]
    margin = float(border_margin)
    required_x0 = max(0.0, x0 - margin)
    required_y0 = max(0.0, y0 - margin)
    required_x1 = min(float(image_width), x1 + margin)
    required_y1 = min(float(image_height), y1 + margin)
    return (
        required_x1 - required_x0 <= crop_w
        and required_y1 - required_y0 <= crop_h
    )


def valid_local_box(window, image_height, image_width, border_margin):
    """Region kept for labels/predictions, expressed in tile coordinates."""

    x0, y0, x1, y1 = window
    margin = float(border_margin)
    return (
        margin if x0 > 0 else 0.0,
        margin if y0 > 0 else 0.0,
        float(x1 - x0) - (margin if x1 < image_width else 0.0),
        float(y1 - y0) - (margin if y1 < image_height else 0.0),
    )


def box_is_contained(box_xyxy, valid_box):
    """Whether an XYXY box is fully contained in a tile's valid region."""

    x0, y0, x1, y1 = box_xyxy
    vx0, vy0, vx1, vy1 = valid_box
    return x0 >= vx0 and y0 >= vy0 and x1 <= vx1 and y1 <= vy1


def expand_dataset_dicts(dataset_dicts, tile_size, overlap, border_margin):
    """Expand full-image dataset dicts into lightweight inference tile dicts."""

    expanded = []
    for record in dataset_dicts:
        height, width = int(record["height"]), int(record["width"])
        windows = tile_windows(height, width, tile_size, overlap)
        for tile_index, (x0, y0, x1, y1) in enumerate(windows):
            # Test annotations are not consumed by the mapper/evaluator.  Avoid
            # copying HierText's very large annotation lists into every tile.
            tile_record = {
                key: copy.copy(value)
                for key, value in record.items()
                if key != "annotations"
            }
            tile_record.update(
                {
                    "tile_x0": x0,
                    "tile_y0": y0,
                    "tile_x1": x1,
                    "tile_y1": y1,
                    "tile_index": tile_index,
                    "tile_count": len(windows),
                    "tile_original_height": height,
                    "tile_original_width": width,
                    "tile_border_margin": int(border_margin),
                }
            )
            expanded.append(tile_record)
    return expanded


def build_tiled_test_loader(cfg, dataset_name, mapper):
    """Build the normal or HierText-tiled test loader from one entry point."""

    if not (
        cfg.TEST.HIERTEXT_TILE.ENABLED and "hiertext" in dataset_name.lower()
    ):
        return None
    dataset = DatasetCatalog.get(dataset_name)
    dataset = expand_dataset_dicts(
        dataset,
        cfg.TEST.HIERTEXT_TILE.SIZE,
        cfg.TEST.HIERTEXT_TILE.OVERLAP,
        cfg.TEST.HIERTEXT_TILE.BORDER_MARGIN,
    )
    return build_detection_test_loader(
        dataset,
        mapper=mapper,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
    )

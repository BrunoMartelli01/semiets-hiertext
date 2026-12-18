#!/usr/bin/env python3
"""Create an image-only COCO JSON without altering the source file."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")

    with source.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    image_only = {
        key: data[key]
        for key in ("info", "licenses", "categories", "images")
        if key in data
    }
    image_only["annotations"] = []

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(image_only, handle)
    print(
        f"created {output}: {len(image_only.get('images', []))} images, "
        "0 annotations"
    )


if __name__ == "__main__":
    main()

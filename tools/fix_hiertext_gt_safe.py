#!/usr/bin/env python3
"""Ricostruisce e verifica il GT do-not-care HierText senza sovrascritture.

La modalità predefinita è di sola lettura e verifica gli artefatti esistenti.
`--build` pubblica nuovi output solo se i percorsi non esistono già, quindi li
verifica. Compatibile con Python 3.8 e dipendente soltanto dalla libreria
standard.
"""

import argparse
import hashlib
import json
import os
import re
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


DELIMITER = ",####"
DONT_CARE = "###"
PAD_TOKEN = 96
N_SAMPLE = 7
VALID_LINE_RE = re.compile(r"^(-?\d+,-?\d+)(,-?\d+,-?\d+){5,}(,####.*)$")


class VerificationError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise VerificationError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def load_samples(path):
    data = load_json(path)
    if isinstance(data, dict):
        require("annotations" in data, "validation.jsonl non contiene 'annotations'")
        return data["annotations"]
    require(isinstance(data, list), "Formato validation.jsonl non riconosciuto")
    return data


def _bezier_cubic(p0, p1, p2, p3, t):
    u = 1.0 - t
    return [
        u ** 3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t ** 3 * p3[0],
        u ** 3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t ** 3 * p3[1],
    ]


def _sample_curve(control, count):
    step = 1.0 / (count - 1)
    return [
        tuple(int(round(value)) for value in _bezier_cubic(*control, index * step))
        for index in range(count)
    ]


def _bezier_coords(bezier_pts):
    if not bezier_pts or len(bezier_pts) != 16:
        return None
    top = [bezier_pts[0:2], bezier_pts[2:4], bezier_pts[4:6], bezier_pts[6:8]]
    bottom = [bezier_pts[8:10], bezier_pts[10:12], bezier_pts[12:14], bezier_pts[14:16]]
    return _sample_curve(top, N_SAMPLE) + _sample_curve(bottom, N_SAMPLE)


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, point):
    return (
        min(a[0], b[0]) <= point[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= point[1] <= max(a[1], b[1])
    )


def _segments_intersect(a, b, c, d):
    o1, o2 = _orient(a, b, c), _orient(a, b, d)
    o3, o4 = _orient(c, d, a), _orient(c, d, b)
    if o1 == 0 and _on_segment(a, b, c):
        return True
    if o2 == 0 and _on_segment(a, b, d):
        return True
    if o3 == 0 and _on_segment(c, d, a):
        return True
    if o4 == 0 and _on_segment(c, d, b):
        return True
    return ((o1 > 0) != (o2 > 0)) and ((o3 > 0) != (o4 > 0))


def _remove_consecutive_duplicates(points):
    cleaned = []
    for point in points:
        if not cleaned or cleaned[-1] != point:
            cleaned.append(point)
    if len(cleaned) > 1 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned


def _has_self_intersection(points):
    points = _remove_consecutive_duplicates(points)
    count = len(points)
    if count < 3:
        return True
    if count == 3:
        return False
    for i in range(count):
        a, b = points[i], points[(i + 1) % count]
        if a == b:
            return True
        for j in range(i + 1, count):
            if (i + 1) % count == j or (j + 1) % count == i or (i == 0 and j == count - 1):
                continue
            c, d = points[j], points[(j + 1) % count]
            if c == d or _segments_intersect(a, b, c, d):
                return True
    return False


def make_gt_line(annotation, ignored, corrected):
    points = _bezier_coords(annotation.get("bezier_pts"))
    if points is None:
        return None
    points = _remove_consecutive_duplicates(points)
    if len(points) < 3 or _has_self_intersection(points):
        return None
    coords = ",".join(str(value) for point in points for value in point)
    text = str(annotation.get("text", "")).strip()
    safe_text = text.replace("####", "").strip()
    if ignored or not text or not safe_text:
        output_text = DONT_CARE if corrected else ""
    else:
        output_text = safe_text
    line = coords + DELIMITER + output_text
    if not VALID_LINE_RE.match(line):
        return None
    if len(line.split(DELIMITER)) != 2 or len(coords.split(",")) < 6:
        return None
    return line


def raw_words(sample):
    return [
        word
        for paragraph in sample.get("paragraphs", [])
        for line in paragraph.get("lines", [])
        for word in line.get("words", [])
        if len(word.get("vertices", [])) >= 3
    ]


def align_raw_and_source(samples, source):
    images = source.get("images", [])
    annotations = source.get("annotations", [])
    require(len(samples) == len(images), "Numero immagini raw/source differente")
    by_image = defaultdict(list)
    seen_ids = set()
    for annotation in annotations:
        ann_id = annotation.get("id")
        require(ann_id not in seen_ids, "ID annotazione duplicato: {}".format(ann_id))
        seen_ids.add(ann_id)
        by_image[annotation["image_id"]].append(annotation)
    expected_ignore = {}
    stats = Counter()
    for index, (sample, image) in enumerate(zip(samples, images)):
        require(image.get("id") == index, "ID immagine non sequenziale all'indice {}".format(index))
        expected_name = str(sample.get("image_id")) + ".jpg"
        require(image.get("file_name") == expected_name, "Nome immagine non allineato: {}".format(index))
        words = raw_words(sample)
        anns = by_image[index]
        require(
            len(words) == len(anns),
            "Conteggio parole/annotazioni diverso per immagine {}: {} != {}".format(index, len(words), len(anns)),
        )
        for word, annotation in zip(words, anns):
            raw_text = str(word.get("text", "")).strip()
            require(
                annotation.get("text", "") == raw_text,
                "Testo non allineato: immagine {} ann {}".format(index, annotation.get("id")),
            )
            rec = annotation.get("rec")
            require(isinstance(rec, list) and rec, "Campo rec mancante: ann {}".format(annotation.get("id")))
            unreadable = not bool(word.get("legible", True))
            empty_text = raw_text == ""
            empty_encoded = all(token == PAD_TOKEN for token in rec)
            ignored = bool(unreadable or empty_encoded)
            expected_ignore[annotation["id"]] = ignored
            stats["raw_words"] += 1
            stats["raw_legible_false"] += int(unreadable)
            stats["raw_text_empty"] += int(empty_text)
            stats["rec_all_pad"] += int(empty_encoded)
            stats["expected_ignore"] += int(ignored)
            stats["source_ignore_mismatch"] += int(bool(annotation.get("ignore", 0)) != ignored)
    require(stats["raw_words"] == len(annotations), "Annotazioni source non tutte allineate")
    return by_image, expected_ignore, stats


def verify_fixed_source(source_path, fixed_path, expected_ignore):
    if sha256(source_path) == sha256(fixed_path):
        source = load_json(source_path)
        mismatches = sum(
            bool(annotation.get("ignore", 0)) != expected_ignore[annotation["id"]]
            for annotation in source["annotations"]
        )
        require(mismatches == 0, "Source fixed identico ma con {} flag ignore errati".format(mismatches))
        return "identical_with_valid_ignore"
    source = load_json(source_path)
    fixed = load_json(fixed_path)
    require(source.get("images") == fixed.get("images"), "Immagini diverse nel source fixed")
    require(source.get("categories") == fixed.get("categories"), "Categorie diverse nel source fixed")
    require(len(source["annotations"]) == len(fixed["annotations"]), "Numero annotazioni diverso nel source fixed")
    for original, corrected in zip(source["annotations"], fixed["annotations"]):
        original_without_ignore = {k: v for k, v in original.items() if k != "ignore"}
        corrected_without_ignore = {k: v for k, v in corrected.items() if k != "ignore"}
        require(original_without_ignore == corrected_without_ignore, "Source fixed altera ann {}".format(original.get("id")))
        require(
            bool(corrected.get("ignore", 0)) == expected_ignore[corrected["id"]],
            "Flag ignore errato nel source fixed: ann {}".format(corrected.get("id")),
        )
    return "ignore_only"


def expected_zip_rows(source, by_image, expected_ignore):
    legacy_rows, fixed_rows = {}, {}
    stats = Counter()
    for image in source["images"]:
        image_id = image["id"]
        name = "{:07d}.txt".format(image_id)
        old_lines, new_lines = [], []
        for annotation in by_image[image_id]:
            ignored = expected_ignore[annotation["id"]]
            old_line = make_gt_line(annotation, ignored, corrected=False)
            new_line = make_gt_line(annotation, ignored, corrected=True)
            require(
                (old_line is None) == (new_line is None),
                "La correzione cambia la validità della geometria: ann {}".format(annotation["id"]),
            )
            if old_line is None:
                stats["skipped"] += 1
                stats["skipped_ignore"] += int(ignored)
                stats["skipped_care"] += int(not ignored)
                continue
            old_lines.append(old_line)
            new_lines.append(new_line)
            stats["written"] += 1
            stats["written_ignore"] += int(new_line.rsplit(DELIMITER, 1)[1] == DONT_CARE)
        legacy_rows[name] = old_lines
        fixed_rows[name] = new_lines
    stats["images"] = len(source["images"])
    return legacy_rows, fixed_rows, stats


def read_zip_rows(archive, expected_names):
    with zipfile.ZipFile(str(archive)) as handle:
        require(handle.testzip() is None, "CRC ZIP non valido: {}".format(archive))
        names = handle.namelist()
        require(names == expected_names, "Elenco o ordine file ZIP inatteso: {}".format(archive))
        return {
            name: [line for line in handle.read(name).decode("utf-8").splitlines() if line]
            for name in names
        }


def verify_zips(legacy_path, fixed_path, expected_legacy, expected_fixed):
    names = list(expected_legacy)
    require(names == list(expected_fixed), "Nomi attesi legacy/fixed differenti")
    actual_legacy = read_zip_rows(legacy_path, names)
    actual_fixed = read_zip_rows(fixed_path, names)
    stats = Counter()
    for name in names:
        require(actual_legacy[name] == expected_legacy[name], "ZIP storico non allineato alla sorgente: {}".format(name))
        require(actual_fixed[name] == expected_fixed[name], "ZIP corretto non allineato alla sorgente: {}".format(name))
        require(len(actual_legacy[name]) == len(actual_fixed[name]), "Numero righe diverso: {}".format(name))
        for old_line, new_line in zip(actual_legacy[name], actual_fixed[name]):
            old_coords, old_text = old_line.rsplit(DELIMITER, 1)
            new_coords, new_text = new_line.rsplit(DELIMITER, 1)
            require(old_coords == new_coords, "Geometria diversa: {}".format(name))
            require(
                new_text == old_text or (old_text == "" and new_text == DONT_CARE),
                "Cambio testo inatteso: {}".format(name),
            )
            stats["rows"] += 1
            stats["legacy_empty"] += int(old_text == "")
            stats["legacy_dont_care"] += int(old_text == DONT_CARE)
            stats["fixed_dont_care"] += int(new_text == DONT_CARE)
            stats["empty_to_dont_care"] += int(old_text == "" and new_text == DONT_CARE)
            stats["nonempty_to_dont_care"] += int(old_text not in ("", DONT_CARE) and new_text == DONT_CARE)
            stats["unchanged_normal"] += int(old_text not in ("", DONT_CARE) and new_text == old_text)
    stats["images"] = len(names)
    stats["unaligned"] = 0
    return stats


def publish_exclusive(target, writer):
    target.parent.mkdir(parents=True, exist_ok=True)
    require(not target.exists(), "Output già esistente, rifiuto sovrascrittura: {}".format(target))
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(prefix=target.name + ".tmp.", dir=str(target.parent), delete=False) as stream:
            temporary = Path(stream.name)
        writer(temporary)
        os.link(str(temporary), str(target))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def build_outputs(source, by_image, expected_ignore, fixed_source_path, fixed_zip_path):
    require(not fixed_source_path.exists(), "Source fixed già esistente: {}".format(fixed_source_path))
    require(not fixed_zip_path.exists(), "ZIP fixed già esistente: {}".format(fixed_zip_path))
    for annotation in source["annotations"]:
        annotation["ignore"] = int(expected_ignore[annotation["id"]])

    def write_source(path):
        with path.open("w", encoding="utf-8") as stream:
            json.dump(source, stream, ensure_ascii=False)

    def write_zip(path):
        with zipfile.ZipFile(str(path), "w", zipfile.ZIP_DEFLATED) as handle:
            for image in source["images"]:
                image_id = image["id"]
                lines = []
                for annotation in by_image[image_id]:
                    line = make_gt_line(annotation, expected_ignore[annotation["id"]], corrected=True)
                    if line is not None:
                        lines.append(line)
                handle.writestr("{:07d}.txt".format(image_id), "\n".join(lines))

    publish_exclusive(fixed_source_path, write_source)
    publish_exclusive(fixed_zip_path, write_zip)


def write_report(path, report):
    def writer(temp_path):
        with temp_path.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
    publish_exclusive(path, writer)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-existing", action="store_true", help="Modalità esplicita di sola verifica (default)")
    parser.add_argument("--build", action="store_true", help="Crea output nuovi e poi li verifica; non sovrascrive")
    parser.add_argument("--raw", type=Path, default=Path("datasets/hiertext/validation.jsonl"))
    parser.add_argument("--source", type=Path, default=Path("datasets/hiertext/test_gt_source.json"))
    parser.add_argument("--legacy-zip", type=Path, default=Path("datasets/evaluation/gt_hiertext.zip"))
    parser.add_argument("--fixed-source", type=Path, default=Path("datasets/hiertext/test_gt_source_fixed.json"))
    parser.add_argument("--fixed-zip", type=Path, default=Path("datasets/evaluation/gt_hiertext_fixed.zip"))
    parser.add_argument("--report", type=Path, help="Scrive un report JSON nuovo; rifiuta sovrascritture")
    return parser.parse_args()


def main():
    args = parse_args()
    require(not (args.build and args.verify_existing), "Scegliere --build oppure --verify-existing")
    if args.build:
        require(not args.fixed_source.exists(), "Source fixed già esistente: {}".format(args.fixed_source))
        require(not args.fixed_zip.exists(), "ZIP fixed già esistente: {}".format(args.fixed_zip))
    for path in (args.raw, args.source, args.legacy_zip):
        require(path.is_file(), "File mancante: {}".format(path))
    samples = load_samples(args.raw)
    source = load_json(args.source)
    by_image, expected_ignore, raw_stats = align_raw_and_source(samples, source)
    del samples
    if args.build:
        build_outputs(source, by_image, expected_ignore, args.fixed_source, args.fixed_zip)
    require(args.fixed_source.is_file(), "Source fixed mancante: {}".format(args.fixed_source))
    require(args.fixed_zip.is_file(), "ZIP fixed mancante: {}".format(args.fixed_zip))
    fixed_source_relation = verify_fixed_source(args.source, args.fixed_source, expected_ignore)
    expected_legacy, expected_fixed, generation_stats = expected_zip_rows(source, by_image, expected_ignore)
    zip_stats = verify_zips(args.legacy_zip, args.fixed_zip, expected_legacy, expected_fixed)
    paths = [args.raw, args.source, args.fixed_source, args.legacy_zip, args.fixed_zip]
    report = {
        "status": "ok",
        "fixed_source_relation": fixed_source_relation,
        "raw_alignment": dict(sorted(raw_stats.items())),
        "generation": dict(sorted(generation_stats.items())),
        "zip_comparison": dict(sorted(zip_stats.items())),
        "sha256": {str(path): sha256(path) for path in paths},
    }
    if args.report:
        write_report(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (VerificationError, OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        raise SystemExit("ERRORE: {}".format(error))

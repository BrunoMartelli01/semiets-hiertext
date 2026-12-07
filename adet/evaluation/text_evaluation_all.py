import contextlib
import copy
import hashlib
import io
import itertools
import json
import logging
import numpy as np
import os
import re
import torch
from collections import Counter, OrderedDict, defaultdict
from fvcore.common.file_io import PathManager
from pycocotools.coco import COCO

from detectron2.utils import comm
from detectron2.data import MetadataCatalog
from detectron2.evaluation.evaluator import DatasetEvaluator

import glob
import shutil
from shapely.geometry import Polygon, LinearRing
from adet.evaluation import text_eval_script
from adet.evaluation import text_eval_script_ic15
from adet.evaluation import text_eval_script_ct
from adet.evaluation.hiertext_geometry import POLYGON_MODES, sanitize_hiertext_polygon
import zipfile
import pickle
import editdistance
import cv2


class TextEvaluator():
    """
    Evaluate text proposals and recognition.
    """

    def __init__(self, dataset_name, cfg, distributed, output_dir=None):
        self._tasks = ("polygon", "recognition")
        self._distributed = distributed
        self._output_dir = output_dir

        self._cpu_device = torch.device("cpu")
        self._logger = logging.getLogger(__name__)

        self._metadata = MetadataCatalog.get(dataset_name)
        if not hasattr(self._metadata, "json_file"):
            raise AttributeError(
                f"json_file was not found in MetaDataCatalog for '{dataset_name}'."
            )

        self.voc_size = cfg.MODEL.TRANSFORMER.VOC_SIZE
        self.use_customer_dict = cfg.MODEL.TRANSFORMER.CUSTOM_DICT
        if self.voc_size == 37:
            self.CTLABELS = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's',
                             't', 'u', 'v', 'w', 'x', 'y', 'z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
        elif self.voc_size == 96:
            self.CTLABELS = [' ','!','"','#','$','%','&','\'','(',')','*','+',',','-','.','/',
                             '0','1','2','3','4','5','6','7','8','9',':',';','<','=','>','?','@',
                             'A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V',
                             'W','X','Y','Z','[','\\',']','^','_','`','a','b','c','d','e','f','g','h','i','j','k','l',
                             'm','n','o','p','q','r','s','t','u','v','w','x','y','z','{','|','}','~']
        else:
            with open(self.use_customer_dict, 'rb') as fp:
                self.CTLABELS = pickle.load(fp)

        assert(int(self.voc_size - 1) == len(self.CTLABELS)), \
            "voc_size is not matched dictionary size, got {} and {}.".format(int(self.voc_size - 1), len(self.CTLABELS))

        json_file = PathManager.get_local_path(self._metadata.json_file)
        with contextlib.redirect_stdout(io.StringIO()):
            self._coco_api = COCO(json_file)

        self.dataset_name = dataset_name
        self.submit = False
        self.lexicon_type = cfg.TEST.LEXICON_TYPE
        self._hiertext_tile_enabled = bool(cfg.TEST.HIERTEXT_TILE.ENABLED)
        self._hiertext_tile_nms_iou = float(cfg.TEST.HIERTEXT_TILE.NMS_IOU)
        self._hiertext_polygon_mode = cfg.TEST.HIERTEXT_POLYGON_MODE
        if self._hiertext_polygon_mode not in POLYGON_MODES:
            raise ValueError(
                "TEST.HIERTEXT_POLYGON_MODE must be one of {}, got {!r}".format(
                    POLYGON_MODES, self._hiertext_polygon_mode
                )
            )
        if "totaltext" in dataset_name:
            self._text_eval_gt_path = "datasets/evaluation/gt_totaltext.zip"
            self._word_spotting = True
            self.dataset_name = "totaltext"
        elif "ctw1500" in dataset_name:
            self._text_eval_gt_path = "datasets/evaluation/gt_ctw1500.zip"
            self._word_spotting = False
            self.dataset_name = "ctw1500"
        elif "ic15" in dataset_name:
            self._text_eval_gt_path = "datasets/evaluation/gt_icdar2015.zip"
            self._word_spotting = False
            self.dataset_name = "ic15"
        elif "inversetext" in dataset_name:
            self._text_eval_gt_path = "datasets/evaluation/gt_inversetext.zip"
            self._word_spotting = False
            self.dataset_name = "inversetext"
        elif "rects" in dataset_name:
            self.submit = True
            self._text_eval_gt_path = ""
            self.dataset_name = "rects"
        elif 'textocr' in dataset_name:
            self._text_eval_gt_path = "datasets/evaluation/gt_textocr_less.zip"
            self._word_spotting = False
            self.dataset_name = 'textocr'
        elif "cocotext_test" in dataset_name:
            self._text_eval_gt_path = "datasets/evaluation/gt_cocotext_37.zip"
            self._word_spotting = False
            self.dataset_name = "cocotext_test"
        elif "cocotext" in dataset_name:
            self._text_eval_gt_path = "datasets/evaluation/gt_cocotext.zip"
            self._word_spotting = False
            self.dataset_name = "cocotext"
        elif "hiertext" in dataset_name:
            self._text_eval_gt_path = (
                cfg.TEST.HIERTEXT_GT.strip()
                or "datasets/evaluation/gt_hiertext.zip"
            )
            if not cfg.TEST.HIERTEXT_EVAL_LEXICON:
                self.lexicon_type = None
            self._word_spotting = False
            self.dataset_name = "hiertext"
        else:
            raise NotImplementedError

    def reset(self):
        self._predictions = []

    @staticmethod
    def _tile_instances_to_global(instances, input_dict):
        """Drop internal-border predictions and shift a tile to image space."""

        if "tile_x0" not in input_dict or len(instances) == 0:
            return instances
        x0, y0 = int(input_dict["tile_x0"]), int(input_dict["tile_y0"])
        x1, y1 = int(input_dict["tile_x1"]), int(input_dict["tile_y1"])
        original_width = int(input_dict["tile_original_width"])
        original_height = int(input_dict["tile_original_height"])
        margin = float(input_dict.get("tile_border_margin", 0))

        boundaries = instances.bd
        xs = boundaries[..., 0::2]
        ys = boundaries[..., 1::2]
        keep = torch.ones(len(instances), dtype=torch.bool, device=boundaries.device)
        if x0 > 0:
            keep &= xs.flatten(1).min(dim=1).values >= margin
        if x1 < original_width:
            keep &= xs.flatten(1).max(dim=1).values <= (x1 - x0 - margin)
        if y0 > 0:
            keep &= ys.flatten(1).min(dim=1).values >= margin
        if y1 < original_height:
            keep &= ys.flatten(1).max(dim=1).values <= (y1 - y0 - margin)

        instances = instances[keep]
        shifted = instances.bd.clone()
        shifted[..., 0::2] += x0
        shifted[..., 1::2] += y0
        instances.bd = shifted
        return instances

    @staticmethod
    def _nms_geometry(points):
        try:
            geometry = Polygon(np.asarray(points, dtype=np.float64))
            if not geometry.is_valid:
                geometry = geometry.buffer(0)
            if geometry.is_empty or geometry.area <= 0:
                return None
            return geometry
        except Exception:
            return None

    def _merge_hiertext_tiles(self, predictions):
        """Merge tile records per image with geometry-only duplicate NMS."""

        grouped = OrderedDict()
        for prediction in predictions:
            grouped.setdefault(prediction["image_id"], []).extend(
                prediction["instances"]
            )

        merged = []
        before, after = 0, 0
        for image_id, instances in grouped.items():
            # Scores below 0.1 are ignored later by ``to_eval_format``.  Remove
            # them before spatial NMS to keep dense tiled evaluation tractable.
            instances = [item for item in instances if item["score"] > 0.1]
            before += len(instances)
            order = sorted(
                range(len(instances)),
                key=lambda index: (-instances[index]["score"], index),
            )
            kept = []
            kept_geometries = []
            kept_boxes = []
            spatial_grid = defaultdict(list)
            cell_size = 64.0

            for index in order:
                item = instances[index]
                points = np.asarray(item["polys"], dtype=np.float64)
                box = (
                    float(points[:, 0].min()), float(points[:, 1].min()),
                    float(points[:, 0].max()), float(points[:, 1].max()),
                )
                cells = [
                    (gx, gy)
                    for gx in range(int(np.floor(box[0] / cell_size)),
                                    int(np.floor(box[2] / cell_size)) + 1)
                    for gy in range(int(np.floor(box[1] / cell_size)),
                                    int(np.floor(box[3] / cell_size)) + 1)
                ]
                candidates = set()
                for cell in cells:
                    candidates.update(spatial_grid[cell])

                geometry = None
                suppress = False
                for kept_index in candidates:
                    other_box = kept_boxes[kept_index]
                    if (
                        box[2] <= other_box[0] or other_box[2] <= box[0]
                        or box[3] <= other_box[1] or other_box[3] <= box[1]
                    ):
                        continue
                    if geometry is None:
                        geometry = self._nms_geometry(points)
                    other_geometry = kept_geometries[kept_index]
                    if geometry is None or other_geometry is None:
                        continue
                    intersection = geometry.intersection(other_geometry).area
                    union = geometry.union(other_geometry).area
                    if union > 0 and intersection / union >= self._hiertext_tile_nms_iou:
                        suppress = True
                        break

                if suppress:
                    continue
                if geometry is None:
                    geometry = self._nms_geometry(points)
                kept_index = len(kept)
                kept.append(item)
                kept_geometries.append(geometry)
                kept_boxes.append(box)
                for cell in cells:
                    spatial_grid[cell].append(kept_index)

            after += len(kept)
            merged.append({"image_id": image_id, "instances": kept})

        self._logger.info(
            "HierText tiled merge: %d predictions above threshold -> %d after NMS",
            before, after,
        )
        return merged

    def process(self, inputs, outputs):
        for input, output in zip(inputs, outputs):
            prediction = {"image_id": input["image_id"]}
            instances = output["instances"].to(self._cpu_device)
            instances = self._tile_instances_to_global(instances, input)
            eval_input = input
            if "tile_x0" in input:
                eval_input = copy.copy(input)
                eval_input["width"] = input["tile_original_width"]
                eval_input["height"] = input["tile_original_height"]
            prediction["instances"] = self.instances_to_coco_json(
                instances, eval_input
            )
            self._predictions.append(prediction)

    def to_eval_format(self, file_path, temp_dir="temp_det_results"):
        def fis_ascii(s):
            a = (ord(c) < 128 for c in s)
            return all(a)

        def de_ascii(s):
            a = [c for c in s if ord(c) < 128]
            outa = ''
            for i in a:
                outa += i
            return outa

        dirn = temp_dir
        os.makedirs(dirn, exist_ok=True)
        aggregate_path = os.path.join(dirn, ".all_detections.tmp")
        with open(file_path, 'r') as f:
            data = json.load(f)
            with open(aggregate_path, 'w') as f2:
                for ix in range(len(data)):
                    if data[ix]['score'] > 0.1:
                        outstr = '{}: '.format(data[ix]['image_id'])
                        for i in range(len(data[ix]['polys'])):
                            use_float = "ctw1500" in self.dataset_name or (
                                self.dataset_name == "hiertext"
                                and self._hiertext_polygon_mode != "legacy"
                            )
                            if use_float:
                                outstr = outstr + str(float(data[ix]['polys'][i][0])) + \
                                         ',' + str(float(data[ix]['polys'][i][1])) + ','
                            else:
                                outstr = outstr + str(int(data[ix]['polys'][i][0])) + \
                                         ',' + str(int(data[ix]['polys'][i][1])) + ','
                        ass = str(data[ix]['rec'])
                        if len(ass) >= 0:
                            outstr = outstr + str(round(data[ix]['score'], 3)) + ',####' + ass + '\n'
                            f2.writelines(outstr)
                f2.close()
        with open(aggregate_path, 'r') as aggregate_handle:
            fres = aggregate_handle.readlines()
        for line in fres:
            line = line.strip()
            s = line.split(': ')
            if self.dataset_name == 'cocotext_test':
                filename = 'res_{}.txt'.format(int(s[0]))
            else:
                filename = '{:07d}.txt'.format(int(s[0]))
            outName = os.path.join(dirn, filename)
            with open(outName, 'a') as fout:
                ptr = s[1].strip().split(',####')
                score = ptr[0].split(',')[-1]
                cors = ','.join(e for e in ptr[0].split(',')[:-1])
                if self.dataset_name == 'cocotext_test':
                    fout.writelines(cors + ',' + score + ',####' + str(ptr[1]) + '\n')
                else:
                    fout.writelines(cors + ',####' + str(ptr[1]) + '\n')
        os.remove(aggregate_path)

    def sort_detection(self, temp_dir):
        normalized_temp_dir = os.path.normpath(temp_dir)
        origin_file = os.path.join(normalized_temp_dir, "")
        base = os.path.dirname(normalized_temp_dir)
        temp = os.path.basename(normalized_temp_dir)
        output_file = os.path.join(base, "final_" + temp, "")
        output_file_full = os.path.join(base, "full_final_" + temp, "")
        if not os.path.isdir(output_file_full):
            os.mkdir(output_file_full)
        if not os.path.isdir(output_file):
            os.mkdir(output_file)
        files = glob.glob(os.path.join(origin_file, '*.txt'))
        files.sort()
        if "totaltext" in self.dataset_name:
            if not self.lexicon_type == None:
                lexicon_path = 'datasets/totaltext/weak_voc_new.txt'
                lexicon_fid = open(lexicon_path, 'r')
                pair_list = open('datasets/totaltext/weak_voc_pair_list.txt', 'r')
                pairs = dict()
                for line in pair_list.readlines():
                    line = line.strip()
                    word = line.split(' ')[0].upper()
                    word_gt = line[len(word) + 1:]
                    pairs[word] = word_gt
                lexicon_fid = open(lexicon_path, 'r')
                lexicon = []
                for line in lexicon_fid.readlines():
                    line = line.strip()
                    lexicon.append(line)
        elif "ctw1500" in self.dataset_name:
            if not self.lexicon_type == None:
                lexicon_path = 'datasets/ctw1500/weak_voc_new.txt'
                lexicon_fid = open(lexicon_path, 'r')
                pair_list = open('datasets/ctw1500/weak_voc_pair_list.txt', 'r')
                pairs = dict()
                lexicon_fid = open(lexicon_path, 'r')
                lexicon = []
                for line in lexicon_fid.readlines():
                    line = line.strip()
                    lexicon.append(line)
                    pairs[line.upper()] = line
        elif "ic15" in self.dataset_name:
            if self.lexicon_type == 1:
                lexicon_path = 'datasets/ic15/GenericVocabulary_new.txt'
                lexicon_fid = open(lexicon_path, 'r')
                pair_list = open('datasets/ic15/GenericVocabulary_pair_list.txt', 'r')
                pairs = dict()
                for line in pair_list.readlines():
                    line = line.strip()
                    word = line.split(' ')[0].upper()
                    word_gt = line[len(word) + 1:]
                    pairs[word] = word_gt
                lexicon_fid = open(lexicon_path, 'r')
                lexicon = []
                for line in lexicon_fid.readlines():
                    line = line.strip()
                    lexicon.append(line)
            if self.lexicon_type == 2:
                lexicon_path = 'datasets/ic15/ch4_test_vocabulary_new.txt'
                lexicon_fid = open(lexicon_path, 'r')
                pair_list = open('datasets/ic15/ch4_test_vocabulary_pair_list.txt', 'r')
                pairs = dict()
                for line in pair_list.readlines():
                    line = line.strip()
                    word = line.split(' ')[0].upper()
                    word_gt = line[len(word) + 1:]
                    pairs[word] = word_gt
                lexicon_fid = open(lexicon_path, 'r')
                lexicon = []
                for line in lexicon_fid.readlines():
                    line = line.strip()
                    lexicon.append(line)
        elif "inversetext" in self.dataset_name:
            if not self.lexicon_type == None:
                lexicon_path = 'datasets/inversetext/inversetext_lexicon.txt'
                lexicon_fid = open(lexicon_path, 'r')
                pair_list = open('datasets/inversetext/inversetext_pair_list.txt', 'r')
                pairs = dict()
                for line in pair_list.readlines():
                    line = line.strip()
                    word = line.split(' ')[0].upper()
                    word_gt = line[len(word) + 1:]
                    pairs[word] = word_gt
                lexicon_fid = open(lexicon_path, 'r')
                lexicon = []
                for line in lexicon_fid.readlines():
                    line = line.strip()
                    lexicon.append(line)
        elif "textocr" in self.dataset_name:
            self.lexicon_type = None
        elif "cocotext" in self.dataset_name:
            self.lexicon_type = None
        elif "hiertext" in self.dataset_name:
            if not self.lexicon_type is None:
                lexicon_path = 'datasets/hiertext/weak_voc_new.txt'
                pair_list = open('datasets/hiertext/weak_voc_pair_list.txt', 'r')
                pairs = dict()
                for line in pair_list.readlines():
                    line = line.strip()
                    word = line.split(' ')[0].upper()
                    word_gt = line[len(word) + 1:]
                    pairs[word] = word_gt
                lexicon_fid = open(lexicon_path, 'r')
                lexicon = []
                for line in lexicon_fid.readlines():
                    line = line.strip()
                    lexicon.append(line)

        def find_match_word(rec_str, pairs, lexicon=None):
            rec_str = rec_str.upper()
            dist_min = 100
            dist_min_pre = 100
            match_word = ''
            match_dist = 100
            for word in lexicon:
                word = word.upper()
                ed = editdistance.eval(rec_str, word)
                length_dist = abs(len(word) - len(rec_str))
                dist = ed
                if dist < dist_min:
                    dist_min = dist
                    match_word = pairs[word]
                    match_dist = dist
            return match_word, match_dist

        geometry_counts = Counter()
        for i in files:
            if "ic15" in self.dataset_name:
                out = output_file + 'res_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt'
                out_full = output_file_full + 'res_img_' + str(int(i.split('/')[-1].split('.')[0])) + '.txt'
                if self.lexicon_type == 3:
                    lexicon_path = 'datasets/ic15/new_strong_lexicon/new_voc_img_' + str(
                        int(i.split('/')[-1].split('.')[0])) + '.txt'
                    lexicon_fid = open(lexicon_path, 'r')
                    pair_list = open('datasets/ic15/new_strong_lexicon/pair_voc_img_' + str(
                        int(i.split('/')[-1].split('.')[0])) + '.txt')
                    pairs = dict()
                    for line in pair_list.readlines():
                        line = line.strip()
                        word = line.split(' ')[0].upper()
                        word_gt = line[len(word) + 1:]
                        pairs[word] = word_gt
                    lexicon_fid = open(lexicon_path, 'r')
                    lexicon = []
                    for line in lexicon_fid.readlines():
                        line = line.strip()
                        lexicon.append(line)
            else:
                out = i.replace(origin_file, output_file)
                out_full = i.replace(origin_file, output_file_full)
            fin = open(i, 'r').readlines()
            fout = open(out, 'w')
            fout_full = open(out_full, 'w')
            for iline, line in enumerate(fin):
                ptr = line.strip().split(',####')
                rec = ptr[1]
                cors = ptr[0].split(',')
                if self.dataset_name == 'cocotext_test':
                    score = cors[-1]
                    cors = cors[:-1]
                assert (len(cors) % 2 == 0), 'cors invalid.'
                hiertext_float = (
                    self.dataset_name == "hiertext"
                    and self._hiertext_polygon_mode != "legacy"
                )
                if "ctw1500" in self.dataset_name or hiertext_float:
                    pts = [(float(cors[j]), float(cors[j + 1])) for j in range(0, len(cors), 2)]
                else:
                    pts = [(int(cors[j]), int(cors[j + 1])) for j in range(0, len(cors), 2)]
                if self.dataset_name == "hiertext":
                    geometry_counts["input"] += 1
                    sanitized, status = sanitize_hiertext_polygon(
                        np.asarray(pts, dtype=np.float64),
                        mode=self._hiertext_polygon_mode,
                    )
                    geometry_counts[status] += 1
                    if sanitized is None:
                        continue
                    pts = [tuple(point) for point in sanitized]
                else:
                    try:
                        pgt = Polygon(pts)
                    except Exception as e:
                        print(e)
                        print('An invalid detection in {} line {} is removed ... '.format(i, iline))
                        continue
                    if not self.dataset_name == 'cocotext_test' and not pgt.is_valid:
                        print('An invalid detection in {} line {} is removed ... '.format(i, iline))
                        continue
                pRing = LinearRing(pts)
                if not "ic15" in self.dataset_name:
                    if pRing.is_ccw:
                        pts.reverse()
                outstr = ''
                min_x = 100000
                max_x = 0
                min_y = 100000
                max_y = 0
                for ipt in pts:
                    if "ctw1500" in self.dataset_name or hiertext_float:
                        outstr += (str(float(ipt[0])) + ',' + str(float(ipt[1])) + ',')
                    elif self.dataset_name == 'cocotext_test':
                        min_x = min(min_x, int(ipt[0]))
                        max_x = max(max_x, int(ipt[0]))
                        min_y = min(min_y, int(ipt[1]))
                        max_y = max(max_y, int(ipt[1]))
                    else:
                        outstr += (str(int(ipt[0])) + ',' + str(int(ipt[1])) + ',')
                if self.dataset_name == 'cocotext_test':
                    outstr = str(min_x) + ',' + str(min_y) + ',' + str(max_x) + ',' + str(max_y) + ','
                outstr = outstr[:-1]
                pts = outstr
                if "ic15" in self.dataset_name:
                    outstr = outstr + ',' + rec
                elif self.dataset_name == 'cocotext_test':
                    outstr = outstr + f',{score},' + rec
                else:
                    outstr = outstr + ',####' + rec
                fout.writelines(outstr + '\n')
                if self.lexicon_type is None:
                    rec_full = rec
                else:
                    match_word, match_dist = find_match_word(rec, pairs, lexicon)
                    if match_dist < 1.5:
                        rec_full = match_word
                        if "ic15" in self.dataset_name:
                            pts = pts + ',' + rec_full
                        else:
                            pts = pts + ',####' + rec_full
                        fout_full.writelines(pts + '\n')
            fout.close()
            fout_full.close()

        if self.dataset_name == "hiertext":
            gt_hash = hashlib.sha256()
            with open(self._text_eval_gt_path, "rb") as gt_handle:
                for chunk in iter(lambda: gt_handle.read(1024 * 1024), b""):
                    gt_hash.update(chunk)
            geometry_report = {
                "dataset": self.dataset_name,
                "gt_path": self._text_eval_gt_path,
                "gt_sha256": gt_hash.hexdigest(),
                "polygon_mode": self._hiertext_polygon_mode,
                "counts": dict(sorted(geometry_counts.items())),
            }
            self._logger.info("HierText geometry post-process: %s", geometry_report)
            if self._output_dir:
                PathManager.mkdirs(self._output_dir)
                report_path = os.path.join(self._output_dir, "geometry_postprocess.json")
                with PathManager.open(report_path, "w") as report_handle:
                    json.dump(geometry_report, report_handle, indent=2, sort_keys=True)
                    report_handle.write("\n")

        def zipdir(path, ziph):
            for root, dirs, files in os.walk(path):
                for file in files:
                    full_path = os.path.join(root, file)
                    ziph.write(full_path, os.path.relpath(full_path, path))

        result_path = os.path.join(base, "det.zip")
        result_path_full = os.path.join(base, "det_full.zip")
        if "ic15" in self.dataset_name:
            with zipfile.ZipFile(result_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                zipdir(output_file, zipf)
            with zipfile.ZipFile(result_path_full, 'w', zipfile.ZIP_DEFLATED) as zipf_full:
                zipdir(output_file_full, zipf_full)
        else:
            with zipfile.ZipFile(result_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                zipdir(output_file, zipf)
            with zipfile.ZipFile(result_path_full, 'w', zipfile.ZIP_DEFLATED) as zipf_full:
                zipdir(output_file_full, zipf_full)

        shutil.rmtree(origin_file)
        shutil.rmtree(output_file)
        shutil.rmtree(output_file_full)
        return result_path, result_path_full

    def evaluate_with_official_code(self, result_path, gt_path):
        if "ic15" in self.dataset_name:
            return text_eval_script_ic15.text_eval_main_ic15(det_file=result_path, gt_file=gt_path,
                                                              is_word_spotting=self._word_spotting)
        elif "cocotext" in self.dataset_name:
            return text_eval_script_ct.text_eval_main_ct(det_file=result_path, gt_file=gt_path,
                                                          is_word_spotting=self._word_spotting)
        else:
            return text_eval_script.text_eval_main(det_file=result_path, gt_file=gt_path,
                                                    is_word_spotting=self._word_spotting)

    def evaluate(self):
        if self._distributed:
            comm.synchronize()
            predictions = comm.gather(self._predictions, dst=0)
            predictions = list(itertools.chain(*predictions))
            if not comm.is_main_process():
                return {}
        else:
            predictions = self._predictions

        if self._hiertext_tile_enabled and self.dataset_name == "hiertext":
            predictions = self._merge_hiertext_tiles(predictions)

        if len(predictions) == 0:
            self._logger.warning("[COCOEvaluator] Did not receive valid predictions.")
            return {}
        print(f'length of predictions{len(predictions)}')

        PathManager.mkdirs(self._output_dir)
        if self.submit:
            file_path = os.path.join(self._output_dir, self.dataset_name + "_submit.txt")
            self._logger.info("Saving results to {}".format(file_path))
            with PathManager.open(file_path, "w") as f:
                for prediction in predictions:
                    write_id = "{:06d}".format(prediction["image_id"] + 1)
                    write_img_name = "test_" + write_id + '.jpg\n'
                    f.write(write_img_name)
                    if len(prediction["instances"]) > 0:
                        for inst in prediction["instances"]:
                            write_poly, write_text = inst["polys"], inst["rec"]
                            if write_text == '':
                                continue
                            if not LinearRing(write_poly).is_ccw:
                                write_poly.reverse()
                            write_poly = np.array(write_poly).reshape(-1).tolist()
                            write_poly = ','.join(list(map(str, write_poly)))
                            f.write(write_poly + ',' + write_text + '\n')
                f.flush()
            self._logger.info("Ready to submit results from {}".format(file_path))
        else:
            coco_results = list(itertools.chain(*[x["instances"] for x in predictions]))
            file_path = os.path.join(self._output_dir, "text_results.json")
            self._logger.info("Saving results to {}".format(file_path))
            with PathManager.open(file_path, "w") as f:
                f.write(json.dumps(coco_results))
                f.flush()

        self._results = OrderedDict()
        if not self._text_eval_gt_path:
            return copy.deepcopy(self._results)
        if 'ic15' in self.dataset_name:
            single_train = (self.lexicon_type == 4)
            self.lexicon_type = 3
        if (not 'textocr' in self.dataset_name) and \
           (not 'ic15' in self.dataset_name or single_train) and \
           (not 'cocotext' in self.dataset_name) :
            i = 0
            temp_dir = f'temp_evaluate_dir_{i}'
            while os.path.exists(temp_dir):
                i += 1
                temp_dir = f'temp_evaluate_dir_{i}'
            temp_dir = os.path.join(temp_dir, "temp_det_results/")
            PathManager.mkdirs(temp_dir)
            self.to_eval_format(file_path, temp_dir)
            result_path, result_path_full = self.sort_detection(temp_dir)
            text_result = self.evaluate_with_official_code(result_path, self._text_eval_gt_path)
            text_result["e2e_method"] = "None-" + text_result["e2e_method"]
            text_result_full = None
            if self.lexicon_type is not None:
                dict_lexicon = {"1": "Generic", "2": "Weak", "3": "Strong"}
                text_result_full = self.evaluate_with_official_code(result_path_full, self._text_eval_gt_path)
                text_result_full["e2e_method"] = dict_lexicon[str(self.lexicon_type)] + "-" + text_result_full["e2e_method"]
            shutil.rmtree(temp_dir.split('/', 1)[0])

            template = "(\S+): (\S+): (\S+), (\S+): (\S+), (\S+): (\S+)"
            result = text_result["det_only_method"]
            groups = re.match(template, result).groups()
            self._results[groups[0]] = {groups[i * 2 + 1]: float(groups[(i + 1) * 2]) for i in range(3)}
            result = text_result["e2e_method"]
            groups = re.match(template, result).groups()
            self._results[groups[0]] = {groups[i * 2 + 1]: float(groups[(i + 1) * 2]) for i in range(3)}
            if text_result_full is not None:
                result = text_result_full["e2e_method"]
                groups = re.match(template, result).groups()
                self._results[groups[0]] = {groups[i * 2 + 1]: float(groups[(i + 1) * 2]) for i in range(3)}

            return copy.deepcopy(self._results)

        elif 'textocr' in self.dataset_name or 'cocotext' in self.dataset_name :
            i = 0
            temp_dir = f'temp_evaluate_dir_{i}'
            while os.path.exists(temp_dir):
                i += 1
                temp_dir = f'temp_evaluate_dir_{i}'
            temp_dir = os.path.join(temp_dir, "temp_det_results/")
            PathManager.mkdirs(temp_dir)
            self.to_eval_format(file_path, temp_dir)
            result_path, result_path_full = self.sort_detection(temp_dir)
            text_result = self.evaluate_with_official_code(result_path, self._text_eval_gt_path)
            text_result["e2e_method"] = "None-" + text_result["e2e_method"]
            shutil.rmtree(temp_dir.split('/', 1)[0])

            template = "(\S+): (\S+): (\S+), (\S+): (\S+), (\S+): (\S+)"
            result = text_result["det_only_method"]
            groups = re.match(template, result).groups()
            self._results[groups[0]] = {groups[i * 2 + 1]: float(groups[(i + 1) * 2]) for i in range(3)}
            result = text_result["e2e_method"]
            groups = re.match(template, result).groups()
            self._results[groups[0]] = {groups[i * 2 + 1]: float(groups[(i + 1) * 2]) for i in range(3)}

            return copy.deepcopy(self._results)

        else:
            word_spotting = [False, True]
            type = ['E2E', 'WORD_SPOTTING']
            lexicon_type = [3, 2, 1]
            for k in range(2):
                self._word_spotting = word_spotting[k]
                title = type[k]
                for j in range(3):
                    print(f'proceeding type : {type[k]} lexicon_type : {lexicon_type[j]}')
                    self.lexicon_type = lexicon_type[j]
                    i = 0
                    temp_dir = f'temp_evaluate_dir_{i}'
                    while os.path.exists(temp_dir):
                        i += 1
                        temp_dir = f'temp_evaluate_dir_{i}'
                    temp_dir = os.path.join(temp_dir, "temp_det_results/")
                    PathManager.mkdirs(temp_dir)
                    self.to_eval_format(file_path, temp_dir)
                    result_path, result_path_full = self.sort_detection(temp_dir)
                    text_result = self.evaluate_with_official_code(result_path, self._text_eval_gt_path)
                    text_result["e2e_method"] = "None-" + text_result["e2e_method"]
                    dict_lexicon = {"1": "Generic", "2": "Weak", "3": "Strong"}
                    text_result_full = self.evaluate_with_official_code(result_path_full, self._text_eval_gt_path)
                    text_result_full["e2e_method"] = f'{title}' + "-" + dict_lexicon[
                        str(self.lexicon_type)] + "-" + text_result_full["e2e_method"]
                    shutil.rmtree(temp_dir.split('/', 1)[0])

                    template = "(\S+): (\S+): (\S+), (\S+): (\S+), (\S+): (\S+)"
                    if j == 0 and k == 0:
                        result = text_result["det_only_method"]
                        groups = re.match(template, result).groups()
                        self._results[groups[0]] = {groups[i * 2 + 1]: float(groups[(i + 1) * 2]) for i in range(3)}
                    result = text_result_full["e2e_method"]
                    groups = re.match(template, result).groups()
                    self._results[groups[0]] = {groups[i * 2 + 1]: float(groups[(i + 1) * 2]) for i in range(3)}

            return copy.deepcopy(self._results)

    def instances_to_coco_json(self, instances, inputs):
        img_id = inputs["image_id"]
        width = inputs['width']
        height = inputs['height']
        num_instances = len(instances)
        if num_instances == 0:
            return []

        scores = instances.scores.tolist()
        pnts = instances.bd.numpy()
        recs = instances.recs.numpy()

        results = []
        for pnt, rec, score in zip(pnts, recs, scores):
            poly = self.pnt_to_polygon(pnt)
            if 'ic15' in self.dataset_name or 'rects' in self.dataset_name:
                poly = polygon2rbox(poly, height, width)
            s = self.ctc_decode(rec)
            result = {
                "image_id": img_id,
                "category_id": 1,
                "polys": poly,
                "rec": s,
                "score": score,
            }
            results.append(result)
        return results

    def pnt_to_polygon(self, ctrl_pnt):
        ctrl_pnt = np.hsplit(ctrl_pnt, 2)
        ctrl_pnt = np.vstack([ctrl_pnt[0], ctrl_pnt[1][::-1]])
        return ctrl_pnt.tolist()

    def ctc_decode(self, rec):
        last_char = '###'
        s = ''
        for c in rec:
            c = int(c)
            if c < self.voc_size - 1:
                if last_char != c:
                    if self.voc_size == 37 or self.voc_size == 96:
                        s += self.CTLABELS[c]
                        last_char = c
                    else:
                        s += str(chr(self.CTLABELS[c]))
                        last_char = c
            else:
                last_char = '###'
        return s


def polygon2rbox(polygon, image_height, image_width):
    poly = np.array(polygon).reshape((-1, 2)).astype(np.float32)
    rect = cv2.minAreaRect(poly)
    corners = cv2.boxPoints(rect)
    corners = np.array(corners, dtype="int")
    pts = get_tight_rect(corners, 0, 0, image_height, image_width, 1)
    pts = np.array(pts).reshape(-1, 2)
    pts = pts.tolist()
    return pts


def get_tight_rect(points, start_x, start_y, image_height, image_width, scale):
    points = list(points)
    ps = sorted(points, key=lambda x: x[0])
    if ps[1][1] > ps[0][1]:
        px1 = ps[0][0] * scale + start_x
        py1 = ps[0][1] * scale + start_y
        px4 = ps[1][0] * scale + start_x
        py4 = ps[1][1] * scale + start_y
    else:
        px1 = ps[1][0] * scale + start_x
        py1 = ps[1][1] * scale + start_y
        px4 = ps[0][0] * scale + start_x
        py4 = ps[0][1] * scale + start_y
    if ps[3][1] > ps[2][1]:
        px2 = ps[2][0] * scale + start_x
        py2 = ps[2][1] * scale + start_y
        px3 = ps[3][0] * scale + start_x
        py3 = ps[3][1] * scale + start_y
    else:
        px2 = ps[3][0] * scale + start_x
        py2 = ps[3][1] * scale + start_y
        px3 = ps[2][0] * scale + start_x
        py3 = ps[2][1] * scale + start_y
    px1 = min(max(px1, 1), image_width - 1)
    px2 = min(max(px2, 1), image_width - 1)
    px3 = min(max(px3, 1), image_width - 1)
    px4 = min(max(px4, 1), image_width - 1)
    py1 = min(max(py1, 1), image_height - 1)
    py2 = min(max(py2, 1), image_height - 1)
    py3 = min(max(py3, 1), image_height - 1)
    py4 = min(max(py4, 1), image_height - 1)
    return [px1, py1, px2, py2, px3, py3, px4, py4]

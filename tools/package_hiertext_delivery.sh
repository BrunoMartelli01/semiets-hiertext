#!/usr/bin/env bash
# Collect the delivery without copying the experiment checkout or its Git history.
set -euo pipefail

if [[ $# != 1 ]]; then
  echo "Usage: bash tools/package_hiertext_delivery.sh NEW_OUTPUT_DIR" >&2
  exit 2
fi

out=$(realpath -m -- "$1")
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$repo"
sha256sum --check docs/semiets_hiertext/METADATA.sha256
test -s docs/semiets_hiertext/consegna/relazione.pdf
test -s docs/semiets_hiertext/consegna/presentazione.pdf

mkdir -- "$out"
tar --exclude='__pycache__' --exclude='*.pyc' --exclude='*.so' \
  --exclude='*.egg-info' --exclude='build' \
  -czf "$out/semiets-hiertext-codice.tar.gz" \
  .gitignore LICENSE README.md setup.py requirements.txt AGENTS.md \
  adet/ configs/ tests/ figs/ docs/semiets_hiertext/ \
  datasets/hiertext/split_hiertext.py \
  tools/train_net.py tools/train_semi.py tools/reproduce_hiertext.sh \
  tools/convert_hiertext.py tools/create_image_only_coco.py \
  tools/create_gt_hiertext.py tools/create_gt_hiertext_fixed.py \
  tools/fix_hiertext_gt_safe.py tools/evaluate_saved_hiertext.py \
  tools/audit_hiertext_integration.py tools/audit_hiertext_predictions.py \
  tools/audit_hiertext_pseudo_quality.py tools/audit_hiertext_pseudo_ctc.py \
  tools/audit_hiertext_ctc_agreement.py tools/package_hiertext_delivery.sh

tar -czf "$out/semiets-hiertext-metadati.tar.gz" \
  docs/semiets_hiertext/METADATA.sha256 docs/semiets_hiertext/ATTRIBUZIONE_DATI.md \
  datasets/hiertext/LICENSE datasets/hiertext/train_96voc_0.5_labeled.json \
  datasets/hiertext/train_96voc_0.5_v2_unlabeled.json \
  datasets/hiertext/test_filtered.json datasets/evaluation/gt_hiertext_fixed.zip

(
  cd -- "$out"
  sha256sum semiets-hiertext-codice.tar.gz semiets-hiertext-metadati.tar.gz > SHA256SUMS
)

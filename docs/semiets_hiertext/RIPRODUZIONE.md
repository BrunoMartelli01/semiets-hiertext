# Guida alla riproduzione

## Struttura dei dati

Il codice di partenza è `DrLuo/SemiETS` al commit [fe1bf7e](https://github.com/DrLuo/SemiETS/tree/fe1bf7e57e4236b5ca1464c3be44eea86eb2ef57). Per ambiente e dipendenze CUDA/Detectron2 fare riferimento al [README](../../README.md).

Dalla radice del repository, preparare la directory `datasets/` con le immagini scaricate da [HierText](https://github.com/google-research-datasets/hiertext#dataset-downloading--processing) e i file JSON/GT del protocollo:

```text
datasets/
  hiertext/
    train_images/                     # 8.281 immagini JPG
    validation_images/                # 1.724 immagini JPG
    train_96voc_0.5_labeled.json      # 41 immagini, 4.082 annotazioni
    train_96voc_0.5_v2_unlabeled.json # 8.240 immagini, 0 annotazioni
    test_filtered.json                # 1.724 record della validation interna
  evaluation/
    gt_hiertext_fixed.zip             # 1.724 file, 177.313 care, 32.952 ignore
```

Se si usa l'archivio dei metadati (`semiets-hiertext-metadati.tar.gz`), estrarlo dalla radice del progetto e controllare gli hash:

```bash
tar -xzf /percorso/semiets-hiertext-metadati.tar.gz
sha256sum -c docs/semiets_hiertext/METADATA.sha256
```

In alternativa i JSON e lo ZIP di ground truth possono essere rigenerati a partire dai JSONL originali di HierText con `tools/convert_hiertext.py`, `datasets/hiertext/split_hiertext.py`, `tools/create_image_only_coco.py` e `tools/fix_hiertext_gt_safe.py`. Le condizioni di attribuzione delle annotazioni derivate sono in [ATTRIBUZIONE_DATI.md](ATTRIBUZIONE_DATI.md).

## Hash SHA-256 dei pesi e dei checkpoint

I pesi pre-addestrati e i checkpoint di fine training non sono tracciati in Git. Di seguito gli SHA-256 dei file usati negli esperimenti principali (controllabili con `sha256sum /percorso/checkpoint.pth`):

| Modello | File / run | SHA-256 |
|---|---|---|
| Pretrain Synth150K (96 classi) | `model_ts_96_final.pth` | `74f02dc241a2d0c157563367f1520ddc4c71cd44c989367f2d6e8ce61c691883` |
| Supervised @6k | `sup_0.5_tile_aware_seed42_6k_20261121/model_final.pth` | `c2c4ca45a2623c2ec6fd0b48c5a99ac18d400208f41358cef52941afb99acc1a` |
| Supervised @20k | `sup_0.5_tile_aware_seed42_20k_cont_from6k_20261121/model_final.pth` | `8311df5a54808807d1a78e8a765f873082be38b3d5456620cc9010f1b2bc4c69` |
| SemiETS T_D=0,6 @6k | `tile_aware_td06_seed42_6k_20261122/model_final.pth` | `76ef56949b8c3dba1cdff1802095627cc3c8c6338cb7731b42bd83dd28080f0b` |
| SemiETS 1:1 @20k | `tile_aware_td06_seed42_20k_cont_from6k_20261122/model_final.pth` | `3fa07a480065e28fe33705026fc337978aa1c6b8bb83941375e0fd3902d6c3dc` |
| SemiETS 1:2 @20k | `tile_aware_td06_ratio12_seed42_20k_from6k_20261125/model_final.pth` | `db5b7ffea87f15bb4e8cb062f2e7b5b670b1dc3502401fb2f3faf67355c554d0` |

## Comandi di esecuzione

### 1. Rivalutazione di un checkpoint

Valuta il ramo teacher con `--eval-only`, tile 448x448, overlap 25%, margine 8 px, NMS poligonale a IoU 0,5, soglia 0,40, `gt_hiertext_fixed.zip`, poligoni `float` e lessico disabilitato:

```bash
bash tools/reproduce_hiertext.sh eval /percorso/model_final.pth runs/teacher-eval
```

### 2. Continuazione 6k -> 20k (confronto 1:1 vs 1:2)

Riprende dallo stesso checkpoint a 6.000 iterazioni (pesi, teacher EMA, optimizer e scheduler) in directory di output separate. Su RTX 3070 la continuazione 1:2 richiede circa 18 h 25 min e la valutazione circa 53 min:

```bash
bash tools/reproduce_hiertext.sh train-td06-20k /percorso/semiets-6k.pth runs/td06-20k
bash tools/reproduce_hiertext.sh train-ratio12 /percorso/semiets-6k.pth runs/ratio12-20k
bash tools/reproduce_hiertext.sh eval runs/td06-20k/model_final.pth runs/td06-eval
bash tools/reproduce_hiertext.sh eval runs/ratio12-20k/model_final.pth runs/ratio12-eval
```

### 3. Training completo da pretrain Synth150K

Tutti i run partono con `SEED=42`. Nella fase 0 -> 6k lo script abilita `SSL.SPLIT_BACKWARD` e il reset della cache CUDA al warm-up per restare dentro gli 8 GB di VRAM. Per via del non-determinismo di CUDA/AMP e dell'ordine del sampler al resume, un training da zero può presentare lievi scostamenti rispetto al checkpoint originale; il confronto numerico esatto si ottiene rivalutando direttamente i pesi salvati.

```bash
pretrain=/percorso/model_ts_96_final.pth
bash tools/reproduce_hiertext.sh train-supervised-6k "$pretrain" runs/supervised-6k
bash tools/reproduce_hiertext.sh train-supervised-20k runs/supervised-6k/model_final.pth runs/supervised-20k
bash tools/reproduce_hiertext.sh train-td06-6k "$pretrain" runs/td06-6k
bash tools/reproduce_hiertext.sh train-ratio12 runs/td06-6k/model_final.pth runs/retrain-ratio12
bash tools/reproduce_hiertext.sh eval runs/supervised-20k/model_final.pth runs/supervised-eval
bash tools/reproduce_hiertext.sh eval runs/retrain-ratio12/model_final.pth runs/retrain-eval
```

## Compilazione di relazione e slide

Con TeX Live (`latex-base`, `latex-recommended`, `pictures`, `lmodern`, supporto italiano), dalla directory `docs/semiets_hiertext/consegna/`:

```bash
pdflatex -halt-on-error -interaction=nonstopmode relazione.tex
pdflatex -halt-on-error -interaction=nonstopmode relazione.tex
pdflatex -halt-on-error -interaction=nonstopmode presentazione.tex
pdflatex -halt-on-error -interaction=nonstopmode presentazione.tex
```

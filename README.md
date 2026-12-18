# SemiETS su HierText

Adattamento di [SemiETS](https://github.com/DrLuo/SemiETS/tree/fe1bf7e57e4236b5ca1464c3be44eea86eb2ef57) al text spotting word-level su HierText con lo 0,5% dei dati etichettati (41 immagini labeled e 8.240 unlabeled su 8.281 di training).

Le valutazioni riportate usano la validation di HierText (1.724 immagini, 177.313 parole leggibili) con l'evaluator word-level senza lessico (`None-E2E`), e non coincidono quindi con il benchmark gerarchico ufficiale di HierText.

## Risultati principali (teacher, protocollo a tile a 20k iterazioni)

| Configurazione | Det. H | None-E2E P | None-E2E R | None-E2E H |
|---|---:|---:|---:|---:|
| Supervised (controllo a tile) | 0,8148 | 0,6399 | 0,5194 | 0,5734 |
| SemiETS 1:1 (T_D = 0,4, T_R = 0,7) | 0,8147 | 0,5737 | 0,5476 | 0,5603 |
| SemiETS 1:1 (T_D = 0,6, T_R = 0,7) | 0,8040 | 0,7062 | 0,5225 | 0,6006 |
| SemiETS 1:2 (T_D = 0,6, T_R = 0,7) | 0,8021 | 0,7132 | 0,5236 | **0,6039** |

Con il protocollo a tile 448x448 e soglia di detection T_D = 0,6, il teacher SemiETS 1:2 guadagna **+3,05 punti** rispetto al controllo supervised a parità di budget nominale e **+0,33 punti** rispetto a SemiETS 1:1 (singolo seed 42). Il riepilogo completo di tutte le prove è in [docs/semiets_hiertext/RISULTATI.md](docs/semiets_hiertext/RISULTATI.md) e [docs/semiets_hiertext/risultati.csv](docs/semiets_hiertext/risultati.csv).

## Cosa cambia rispetto al repository originale

Questo repository parte direttamente dal commit `fe1bf7e` di `DrLuo/SemiETS`: per ispezionare il diff completo delle modifiche basta eseguire:

```bash
git diff fe1bf7e..HEAD --stat
```

L'architettura del detector (`TransformerPureDetectorV2` con ResNet-50, 100 query e vocabolario a 96 classi), il teacher EMA e le fasi O2M/O2O rimangono invariati per preservare la compatibilità con il pretrain Synth150K. Le modifiche riguardano cinque aree:

| Area | File aggiunti / modificati | Descrizione |
|---|---|---|
| Conversione e split HierText | `tools/convert_hiertext.py` *(nuovo)*, `datasets/hiertext/split_hiertext.py` *(nuovo)*, `tools/create_image_only_coco.py` *(nuovo)*, `adet/data/builtin.py`, `adet/data/datasets/text.py`, `adet/data/detection_utils.py` | Estrazione delle parole dal JSONL gerarchico con fit di due curve di Bézier cubiche per parola; registrazione degli split 96-voc; supporto allo split unlabeled privo di annotazioni (`annotations=[]`) e alla creazione di `Instances` vuote |
| Tiling e coerenza geometrica | `adet/data/hiertext_tiling.py` *(nuovo)*, `adet/data/dataset_mapper.py`, `adet/data/augmentation.py` | Ritaglio in tile 448x448 condiviso tra vista weak e strong, esclusione delle parole nella fascia di 8 px sui bordi tagliati, fix di `ResizeShortestEdgeWithRecord.matrix` sui rapporti effettivi `neww/w` e `newh/h` |
| Loss SSL e memoria (GPU 8 GB) | `adet/modeling/SemiETS.py`, `adet/modeling/model/losses.py`, `adet/utils/polygon_utils.py`, `tools/train_semi.py`, `adet/config/defaults.py`, `adet/config/semi_defaults.py` | Maschera `bd_valid` per escludere i contorni auto-intersecanti dalla sola loss di boundary e dal peso SCI, rampa lineare di `UNSUP_WEIGHT`, riduzione del peso no-object unlabeled, `SplitBackwardAMPTrainer` per eseguire il rapporto 1:2 con backward sequenziali su singola RTX 3070 |
| Valutazione e ground truth | `adet/evaluation/hiertext_geometry.py` *(nuovo)*, `adet/evaluation/text_evaluation_all.py`, `tools/fix_hiertext_gt_safe.py` *(nuovo)*, `tools/evaluate_saved_hiertext.py` *(nuovo)*, `tools/train_net.py` | Gestione corretta delle 32.952 regioni illeggibili (`###`), coordinate poligonali `float` senza cast a intero, valutazione None-E2E senza lessico, inferenza a tile con overlap del 25% e deduplicazione NMS poligonale a IoU 0,5 |
| Config, replica e test | `configs/R_50/HierText/SemiETS/*.yaml` *(nuovi)*, `configs/R_50/Base_det.yaml`, `requirements.txt`, `tools/reproduce_hiertext.sh` *(nuovo)*, `tests/test_*.py` *(9 suite)* | Configurazioni finali per supervised, SemiETS 1:1 e SemiETS 1:2 (6k e 20k), script di lancio unico e test unitari su resize, geometria, tiling, istanze vuote, evaluator, maschera boundary e split backward |

Sono stati inoltre rimossi gli split JSON e le configurazioni dei dataset originali (`TotalText`, `CTW1500`, `IC15`) e il materiale del README upstream, per mantenere il repository concentrato sul porting HierText.

## Ambiente e installazione

Ambiente usato negli esperimenti: Linux x86-64, Python 3.8, PyTorch 1.9.0+cu111, torchvision 0.10.0+cu111, Detectron2 0.6, CUDA 11.1, `ctcdecode`, GPU RTX 3070 (8 GB). Per compilare `adet._C` servono il toolkit CUDA (`nvcc`) e un compilatore host compatibile con CUDA 11.1.

```bash
conda create -n semiets-hiertext python=3.8
conda activate semiets-hiertext
python -m pip install 'pip<24' 'setuptools==59.5.0' wheel ninja
python -m pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 \
  -f https://download.pytorch.org/whl/torch_stable.html
python -m pip install detectron2==0.6 \
  -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu111/torch1.9/index.html
python -m pip install -r requirements.txt
python -m pip install 'git+https://github.com/parlance/ctcdecode.git'
python -m pip install -e . --no-build-isolation
python -m unittest discover -s tests -p 'test_*.py'
```

Se si compila senza una GPU attiva al momento del build, impostare `CUDA_HOME` sul toolkit CUDA 11.1 e `FORCE_CUDA=1`.

## Dati e pesi

1. Scaricare le immagini train e validation dal [repository ufficiale di HierText](https://github.com/google-research-datasets/hiertext) e posizionarle in `datasets/hiertext/train_images/` e `datasets/hiertext/validation_images/`.
2. Preparare i JSON di training/validation e il ground truth di valutazione `datasets/evaluation/gt_hiertext_fixed.zip` (tramite l'archivio dei metadati con `sha256sum -c docs/semiets_hiertext/METADATA.sha256`, oppure rigenerandoli con `tools/convert_hiertext.py`, `datasets/hiertext/split_hiertext.py`, `tools/create_image_only_coco.py` e `tools/fix_hiertext_gt_safe.py`). I dettagli e gli SHA-256 sono in [docs/semiets_hiertext/RIPRODUZIONE.md](docs/semiets_hiertext/RIPRODUZIONE.md).
3. Per addestrare da pretrain, scaricare `model_ts_96_final.pth` (pretrain Synth150K a 96 classi dai [pesi SemiETS originali](https://drive.google.com/drive/folders/1ix416PtjenJxvDm_2KlS6z1vo6z5gI1K?usp=drive_link)).

## Esecuzione di training e valutazione

Lo script `tools/reproduce_hiertext.sh` avvia ciascuna fase del protocollo salvando output e log in una nuova directory:

```bash
# Continuazione 1:2 dal checkpoint a 6k iterazioni (con stato optimizer/scheduler)
bash tools/reproduce_hiertext.sh train-ratio12 /percorso/semiets-6k.pth runs/ratio12

# Valutazione teacher tiled (output separato)
bash tools/reproduce_hiertext.sh eval runs/ratio12/model_final.pth runs/ratio12-eval
```

| Fase | Azione | Checkpoint di ingresso |
|---|---|---|
| Training iniziale 0 -> 6k | `train-td06-6k`, `train-supervised-6k` | `model_ts_96_final.pth` |
| Continuazione 6k -> 20k | `train-td06-20k`, `train-supervised-20k`, `train-ratio12` | `model_final.pth` del corrispondente run a 6k |
| Valutazione teacher | `eval` | Qualsiasi checkpoint del protocollo |

## Documentazione e relazione

- [docs/semiets_hiertext/RISULTATI.md](docs/semiets_hiertext/RISULTATI.md) e [docs/semiets_hiertext/risultati.csv](docs/semiets_hiertext/risultati.csv) - riepilogo degli esperimenti
- [docs/semiets_hiertext/RIPRODUZIONE.md](docs/semiets_hiertext/RIPRODUZIONE.md) - struttura delle directory, hash SHA-256 dei metadati/checkpoint e comandi completi
- Relazione: [PDF](docs/semiets_hiertext/consegna/relazione.pdf) e [sorgente LaTeX](docs/semiets_hiertext/consegna/relazione.tex)
- Presentazione: [PDF](docs/semiets_hiertext/consegna/presentazione.pdf), [sorgente LaTeX](docs/semiets_hiertext/consegna/presentazione.tex) e [scaletta](docs/semiets_hiertext/consegna/scaletta.md)

## Riferimenti e licenza

Codice derivato da [SemiETS](https://github.com/DrLuo/SemiETS) (D. Luo et al., CVPR 2025, [arXiv:2504.09966](https://arxiv.org/abs/2504.09966)), a sua volta basato su DeepSolo e AdelaiDet, distribuito con licenza BSD 2-clause ([LICENSE](LICENSE)).

Il dataset HierText (S. Long et al., CVPR 2022, [arXiv:2203.15143](https://arxiv.org/abs/2203.15143)) segue le condizioni di licenza indicate nel [repository del dataset](https://github.com/google-research-datasets/hiertext#license); vedi [docs/semiets_hiertext/ATTRIBUZIONE_DATI.md](docs/semiets_hiertext/ATTRIBUZIONE_DATI.md).

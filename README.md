# SemiETS su HierText

Adattamento di SemiETS al riconoscimento di parole in scene dense, con **41 immagini labeled su 8.281** (0,5%) e 8.240 unlabeled. Il miglior teacher ottiene **0,6039 None-E2E H** a 20k iterazioni, contro **0,5734** del supervised tiled. Le misure usano la validation HierText con l'evaluator word-level di SemiETS. Il confronto con il benchmark gerarchico ufficiale richiede il suo protocollo.

| Teacher, protocollo tiled a 20k | H detection | Precis. E2E | Recall E2E | H E2E |
|---|---:|---:|---:|---:|
| Supervised | 0,8148 | 0,6399 | 0,5194 | 0,5734 |
| SemiETS 1:1, soglie 0,6/0,7 | 0,8040 | 0,7062 | 0,5225 | 0,6006 |
| SemiETS 1:2, soglie 0,6/0,7 | 0,8021 | 0,7132 | 0,5236 | **0,6039** |

### Cosa cambia rispetto a SemiETS

Il riferimento è [DrLuo/SemiETS a `fe1bf7e`](https://github.com/DrLuo/SemiETS/tree/fe1bf7e57e4236b5ca1464c3be44eea86eb2ef57). Il porting conserva il detector R50, 100 query, teacher EMA e le fasi O2M/O2O. Aggiunge la conversione dei poligoni HierText in due Bézier per parola, supporta il ramo unlabeled image-only, ritaglia lo stesso tile da 448 px per le viste weak e strong e registra le trasformazioni effettive. Il criterio maschera le pseudo-boundary invalide e riduce il peso dei negativi incerti. In inferenza i tile sovrapposti sono ricomposti in coordinate pagina e deduplicati. Il rapporto 1:2 compare già in configurazioni upstream. L'estensione qui è il backward sequenziale per tile, con la media della loss SSL per singolo aggiornamento.

### Ambiente

Ambiente verificato per gli esperimenti: Linux x86-64, Python 3.8, PyTorch 1.9.0+cu111, torchvision 0.10.0+cu111, Detectron2 0.6, CUDA 11.1, `ctcdecode`, RTX 3070 da 8 GiB. La compilazione di `adet._C` richiede il toolkit CUDA con `nvcc` e un compilatore host compatibile con CUDA 11.1. Usare un driver NVIDIA funzionante e controllare `nvidia-smi` prima del training.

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

Le ruote CUDA storiche hanno vincoli di piattaforma. Se il build avviene senza una GPU visibile, impostare `CUDA_HOME` sul toolkit CUDA 11.1 e `FORCE_CUDA=1`. I test unitari esercitano contratti e geometrie senza un training.

### Dati e pesi

1. Scaricare le immagini train e validation seguendo il [progetto HierText](https://github.com/google-research-datasets/hiertext). Disporre i file sotto `datasets/hiertext/train_images/` e `datasets/hiertext/validation_images/`.
2. Estrarre **semiets-hiertext-metadati.tar.gz** dalla radice del codice. Contiene i tre JSON esatti usati negli esperimenti e il GT ZIP corretto. Verificare con `sha256sum -c docs/semiets_hiertext/METADATA.sha256`. Il manifest, la struttura delle directory e gli hash dei pesi sono nel [protocollo di riproduzione](docs/semiets_hiertext/RIPRODUZIONE.md).
3. Per un training da inizializzazione, ottenere il peso sintetico `model_ts_96_final.pth` dai [pesi upstream](https://drive.google.com/drive/folders/1ix416PtjenJxvDm_2KlS6z5gI1K?usp=drive_link) e verificarne l'hash nel protocollo. Per la sola valutazione serve il checkpoint finale del run scelto. Per riprodurre la continuazione 1:2 dal punto di partenza storico serve il checkpoint 6k completo di optimizer e scheduler.

### Ripetere gli esperimenti

Ogni comando usa un output nuovo. Il runner portabile usa il Python dell'ambiente attivo. I percorsi sotto `runs/` sono esempi.

```bash
# Continuazione dall'esatto checkpoint 6k, con stato ottimizzatore.
bash tools/reproduce_hiertext.sh train-ratio12 /percorso/semiets-6k.pth runs/ratio12

# Teacher evaluation, in una directory separata.
bash tools/reproduce_hiertext.sh eval runs/ratio12/model_final.pth runs/ratio12-eval
```

| Obiettivo | Azione del runner | Input |
|---|---|---|
| Warm-start da pesi sintetici, fino a 6k | `train-td06-6k`, `train-supervised-6k` | `model_ts_96_final.pth` |
| Continuazione fino a 20k | `train-td06-20k`, `train-supervised-20k`, `train-ratio12` | rispettivo `model_final.pth` a 6k |
| Rivalutazione di un teacher | `eval` | checkpoint completo supervisionato o SSL di questa pipeline |

La riproduzione da inizializzazione usa il backward separato per evitare il picco CUDA. La sequenza storica include una ripresa dopo interruzione. Il checkpoint conserva pesi, optimizer e scheduler, mentre la sequenza del sampler riparte dal nuovo processo. Il [protocollo](docs/semiets_hiertext/RIPRODUZIONE.md) distingue verifica sul checkpoint originale e replica da zero.

### Consegna e riferimenti

- [Confronti e risultati](docs/semiets_hiertext/EXPERIMENTS.md) · [Tabella CSV](docs/semiets_hiertext/risultati.csv) · [Diario](docs/semiets_hiertext/CHANGELOG.md)
- Relazione [PDF](docs/semiets_hiertext/consegna/relazione.pdf) e [LaTeX](docs/semiets_hiertext/consegna/relazione.tex) · Presentazione [PDF](docs/semiets_hiertext/consegna/presentazione.pdf), [LaTeX](docs/semiets_hiertext/consegna/presentazione.tex) e [scaletta da 15 minuti](docs/semiets_hiertext/consegna/scaletta.md)
- Codice derivato da SemiETS, DeepSolo e AdelaiDet. Vedere [LICENSE](LICENSE). Immagini e annotazioni HierText hanno condizioni proprie, consultabili nel [repository del dataset](https://github.com/google-research-datasets/hiertext#license).

<details>
<summary>Istruzioni upstream per gli altri dataset</summary>

Istruzioni del progetto originale [SemiETS: Integrating Spatial and Content Consistencies for Semi-Supervised End-to-end Text Spotting](https://arxiv.org/abs/2504.09966) (CVPR 2025).

This work explored semi-supervised text spotting (SSTS) to reduce the expensive annotation costs for text spotting. We observe two challenges in SSTS: 1) inconsistent pseudo labels between detection and recognition tasks, and 2) sub-optimal supervisions caused by inconsistency between teacher/student. Addressing them, we proposed SemiETS. It gradually generates reliable hierarchical pseudo labels for each task, thereby reducing noisy labels. Meanwhile, it extracts important information in text locations and transcriptions from bidirectional flows to improve consistency.

<div align="center">
  <img src="figs/framework.jpg" width=85%/>
</div>


## 📖 Usage

### 🛠️ Dependencies and Installation

* **Environment**

```
Python 3.8 + Pytorch 1.9.0 + CUDA 11.1 + Detectron2 (v0.6) + ctcdecode
```

1. **Install SemiETS**

```
# 1. Clone depository
git clone git@github.com:DrLuo/SemiETS.git
cd SemiETS

# 2. Create conda environment
conda create -n semiets python=3.8 -y
conda activate semiets

# 3. Install PyTorch and other dependencies using conda
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
pip install -r requirements.txt
python -m pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu111/torch1.9/index.html
python setup.py build develop
```

2. **Install ctcdecode** from [source](https://github.com/parlance/ctcdecode)

```
git clone --recursive https://github.com/parlance/ctcdecode.git
cd ctcdecode
pip install .
```


### 🧱 Preparation

1. **Download datasets** from [here](https://github.com/ViTAE-Transformer/DeepSolo/blob/main/DeepSolo/README.md#preparation). Data splits are in ```SemiETS/datasets```.

<details>
<summary>Dataset Orgnization</summary>

*Some image files need to be renamed.* Organize them as follows (lexicon files are not listed here):

```
|- ./datasets
   |- syntext1
   |  |- train_images
   |  └  annotations
   |       |- train_37voc.json
   |       └  train_96voc.json   
   |- syntext2
   |  |- train_images
   |  └  annotations
   |       |- train_37voc.json
   |       └  train_96voc.json
   |- totaltext
   |  |- train_images
   |  |- test_images
   |  |- train_37voc.json
   |  |- train_96voc.json
   |  |- train_37voc_0.5_labeled.json
   |  |- train_37voc_0.5_unlabeled.json
   |  |- train_37voc_1_labeled.json
   |  |- train_37voc_1_unlabeled.json
   |  |- train_37voc_2_labeled.json
   |  |- train_37voc_2_unlabeled.json
   |  |- train_37voc_5_labeled.json
   |  |- train_37voc_5_unlabeled.json
   |  |- train_37voc_10_labeled.json
   |  |- train_37voc_10_unlabeled.json  
   |  └  test.json
   |- ic15
   |  |- train_images
   |  |- test_images
   |  |- train_37voc.json
   |  |- train_96voc.json
   |  |- train_37voc_0.5_labeled.json
   |  |- train_37voc_0.5_unlabeled.json
   |  |- train_37voc_1_labeled.json
   |  |- train_37voc_1_unlabeled.json
   |  |- train_37voc_2_labeled.json
   |  |- train_37voc_2_unlabeled.json
   |  |- train_37voc_5_labeled.json
   |  |- train_37voc_5_unlabeled.json
   |  |- train_37voc_10_labeled.json
   |  |- train_37voc_10_unlabeled.json  
   |  └  test.json
   |- ctw1500
   |  |- train_images
   |  |- test_images
   |  |- train_96voc.json
   |  |- train_96voc_0.5_labeled.json
   |  |- train_96voc_0.5_unlabeled.json
   |  |- train_96voc_1_labeled.json
   |  |- train_96voc_1_unlabeled.json
   |  |- train_96voc_2_labeled.json
   |  |- train_96voc_2_unlabeled.json
   |  |- train_96voc_5_labeled.json
   |  |- train_96voc_5_unlabeled.json
   |  |- train_96voc_10_labeled.json
   |  |- train_96voc_10_unlabeled.json  
   |  └  test.json
   |- evaluation
   |  |- gt_*.zip
```
</details>



2. **Download pretrained weights** to for initialization from [Google Drive](https://drive.google.com/drive/folders/1ix416PtjenJxvDm_2KlS6z1vo6z5gI1K?usp=drive_link)

The checkpoints were pretrained using only Synth150K.
Place them under the folder ```./output/R50/150k_tt/pretrain/```.




### 🚀 Training

```
python tools/train_semi.py --config-file ${CONFIG_FILE} --num-gpus 4  --dist-url 'auto'
```

For example:
```
python tools/train_semi.py --config-file configs/R_50/TotalText/SemiETS/SemiETS_2s.yaml --num-gpus 4  --dist-url 'auto'
```

The configuration files are named following the format: ```SemiETS_{DATA_PROPORTION}s.yaml```



### 📈 Evaluation

```
python tools/train_semi.py --config-file ${CONFIG_FILE} --eval-only MODEL.WEIGHTS ${MODEL_PATH}
```


## 🔗 Citation
If you find [SemiETS](https://arxiv.org/abs/2504.09966) useful for your research and applications, please cite using this BibTeX:

```
@article{luo2025semiets,
  title={SemiETS: Integrating Spatial and Content Consistencies for Semi-Supervised End-to-end Text Spotting},
  author={Luo, Dongliang and Zhu, Hanshen and Zhang, Ziyang and Liang, Dingkang and Xie, Xudong and Liu, Yuliang and Bai, Xiang},
  journal={CVPR},
  year={2025}
}
```

## Acknowledgement
This project is based on [DeepSolo](https://github.com/ViTAE-Transformer/DeepSolo) and [Adelaidet](https://github.com/aim-uofa/AdelaiDet). We appreciate their wonderful codebase. For academic use, this project is licensed under the 2-clause BSD License.

</details>


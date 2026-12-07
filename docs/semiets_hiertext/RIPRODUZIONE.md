# Riproduzione di SemiETS su HierText

## Riferimento e prerequisiti

Usare l'archivio di codice della consegna. L'originale SemiETS di riferimento è il commit [fe1bf7e](https://github.com/DrLuo/SemiETS/tree/fe1bf7e57e4236b5ca1464c3be44eea86eb2ef57). Per i requisiti del runtime e l'installazione di CUDA e delle estensioni, seguire il [README](../../README.md).

Partendo dalla radice del progetto, estrarre l'archivio **semiets-hiertext-metadati.tar.gz** e scaricare separatamente le immagini usando le istruzioni [HierText](https://github.com/google-research-datasets/hiertext#dataset-downloading--processing). I nomi dei file nelle sottodirectory devono coincidere con il campo `file_name` dei JSON. Il code bundle contiene gli script di conversione e verifica per audit e riuso. I metadati congelati evitano di ricampionare lo split o rigenerare il GT con un'altra versione della conversione.

```text
datasets/
  hiertext/
    train_images/                         # 8.281 JPG
    validation_images/                    # 1.724 JPG
    train_96voc_0.5_labeled.json           # 41 immagini, 4.082 annotazioni
    train_96voc_0.5_v2_unlabeled.json      # 8.240 immagini, 0 annotazioni
    test_filtered.json                    # 1.724 record della validation interna
  evaluation/
    gt_hiertext_fixed.zip                  # 1.724 file, 177.313 care, 32.952 ignore
```

```bash
tar -xzf /percorso/semiets-hiertext-metadati.tar.gz
sha256sum -c docs/semiets_hiertext/METADATA.sha256
```

Il pacchetto di metadati contiene annotazioni e manifest derivati da HierText. Le annotazioni originali e il riferimento alla licenza sono nel [progetto HierText](https://github.com/google-research-datasets/hiertext#license). Il pacchetto include l'attribuzione e la licenza del dataset. Immagini e pesi vanno procurati separatamente. Per replicare l'audit dello ZIP storico servono anche il GT legacy e gli input originali indicati in [STATUS.md](STATUS.md).

## Identità dei checkpoint originali

Verificare il file con `sha256sum /percorso/checkpoint.pth`. I checkpoint di fine training restano separati dal codice. I log completi e i file `config.yaml` dei run sono nel workspace sperimentale e i riferimenti si trovano in [EXPERIMENTS.md](EXPERIMENTS.md).

| Peso o stato | File o esperimento | SHA-256 |
|---|---|---|
| Pretrain Synth150K 96-voc | `model_ts_96_final.pth` dai pesi upstream | `74f02dc241a2d0c157563367f1520ddc4c71cd44c989367f2d6e8ce61c691883` |
| Supervised @6k | `sup_0.5_tile_aware_seed42_6k_20261121/model_final.pth` | `c2c4ca45a2623c2ec6fd0b48c5a99ac18d400208f41358cef52941afb99acc1a` |
| Supervised @20k | `sup_0.5_tile_aware_seed42_20k_cont_from6k_20261121/model_final.pth` | `8311df5a54808807d1a78e8a765f873082be38b3d5456620cc9010f1b2bc4c69` |
| SemiETS @6k, soglia 0,6 | `tile_aware_td06_seed42_6k_20261122/model_final.pth` | `76ef56949b8c3dba1cdff1802095627cc3c8c6338cb7731b42bd83dd28080f0b` |
| SemiETS 1:1 @20k | `tile_aware_td06_seed42_20k_cont_from6k_20261122/model_final.pth` | `3fa07a480065e28fe33705026fc337978aa1c6b8bb83941375e0fd3902d6c3dc` |
| SemiETS 1:2 @20k | `tile_aware_td06_ratio12_seed42_20k_from6k_20261125/model_final.pth` | `db5b7ffea87f15bb4e8cb062f2e7b5b670b1dc3502401fb2f3faf67355c554d0` |

## Tre percorsi di replica

**Rivalutazione.** Usare lo stesso checkpoint finale per ripetere l'inferenza teacher e confrontare il risultato con il CSV. Il runner esegue `--eval-only` con il peso esplicito, tile 448, overlap 0,25, filtro di bordo 8 px, NMS IoU 0,5, soglia 0,40, GT fixed, poligoni float e lessico spento. Detection richiede IoU >0,5. None-E2E richiede anche il testo secondo le regole del valutatore.

```bash
bash tools/reproduce_hiertext.sh eval /percorso/model_final.pth runs/teacher-eval
```

**Continuazione controllata.** Usare lo stesso stato @6k SemiETS per confrontare 1:1 e 1:2. Ciascun resume parte a 6.001 e il checkpoint finale registra l'indice 20.000. Il secondo ramo valuta due tile unlabeled di pagine distinte per iterazione. Il runner separa il training dalla valutazione. Il run 1:2 originale ha richiesto circa 18 h 25 min di training e 53 min di valutazione su RTX 3070.

```bash
bash tools/reproduce_hiertext.sh train-td06-20k /percorso/semiets-6k.pth runs/td06-20k
bash tools/reproduce_hiertext.sh train-ratio12 /percorso/semiets-6k.pth runs/ratio12-20k
bash tools/reproduce_hiertext.sh eval runs/td06-20k/model_final.pth runs/td06-eval
bash tools/reproduce_hiertext.sh eval runs/ratio12-20k/model_final.pth runs/ratio12-eval
```

**Riaddestramento da pretrain.** Si parte con seed 42. Al 6k SSL, il runner abilita il backward separato e il reset una tantum della cache intorno al warm-up. La traiettoria dipende da ordine dei dati, backend CUDA e operazioni in precisione mista. La replica da pretrain è una ripetizione del protocollo, mentre il confronto numerico esatto si verifica sul checkpoint originale.

```bash
pretrain=/percorso/model_ts_96_final.pth
bash tools/reproduce_hiertext.sh train-supervised-6k "$pretrain" runs/supervised-6k
bash tools/reproduce_hiertext.sh train-supervised-20k runs/supervised-6k/model_final.pth runs/supervised-20k
bash tools/reproduce_hiertext.sh train-td06-6k "$pretrain" runs/td06-6k
bash tools/reproduce_hiertext.sh train-ratio12 runs/td06-6k/model_final.pth runs/retrain-ratio12
bash tools/reproduce_hiertext.sh eval runs/supervised-20k/model_final.pth runs/supervised-eval
bash tools/reproduce_hiertext.sh eval runs/retrain-ratio12/model_final.pth runs/retrain-eval
```

## Lettura dei risultati

Il [CSV](risultati.csv) riporta i risultati dei teacher nel protocollo indicato. Il salto tra baseline full-image e tiled combina cambi di preprocessing e inferenza. Il confronto supervised/SSL usa stesso budget nominale e protocollo tiled. L'esperimento 1:2 include il backward separato, la media per tile e un diverso ordine dei campioni. Un singolo seed sulla validation misura un guadagno osservato, con generalizzazione e significatività da verificare.

Per compilare i due documenti, installare TeX Live con `latex-base`, `latex-recommended`, `pictures`, `lmodern` e lingua italiana. Nella directory `docs/semiets_hiertext/consegna` eseguire due passaggi di `pdflatex -halt-on-error -interaction=nonstopmode relazione.tex` e due di `pdflatex -halt-on-error -interaction=nonstopmode presentazione.tex`.

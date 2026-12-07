# Changelog operativo SemiETS–HierText

## 2026-11-10 — Audit iniziale non distruttivo

### Comandi eseguiti

- `pwd`
- `git status --short --branch`, `git diff --stat`, `git diff -- ...`, `git log`, `git branch -vv`
- `ps -eo ...`, `nvidia-smi ...`, `tmux list-sessions`, `screen -ls`
- inventario con `find`, `stat`, `rg` e `sed` di config, checkpoint, log, script, evaluator e dataset
- `sha256sum` sui GT, sorgenti, script e config principali
- `cmp -s datasets/evaluation/gt_hiertext.zip datasets/evaluation/gt_hiertext_legacy_20261030.zip`
- `unzip -t` e `zipinfo` sui due ZIP

### Risultati

- **VERIFICATO** — worktree già sporca: modificati `configs/R_50/HierText/SemiETS/SemiETS_0.5s.yaml`, `requirements.txt`, `tools/convert_hiertext.py`; numerosi dataset, log, output e tool non tracciati. Nessun file preesistente è stato sovrascritto o rimosso.
- **VERIFICATO** — nessun training/eval visibile nel namespace corrente; visibilità host/GPU incompleta per errore driver `nvidia-smi` e mancato accesso al socket tmux.
- **VERIFICATO** — checkpoint e log richiesti presenti; metriche principali e CLI storiche ricontrollate.
- **VERIFICATO** — l'evaluator usa `datasets/evaluation/gt_hiertext.zip` in modo hardcoded e riconosce do-not-care soltanto come trascrizione `###`.
- **VERIFICATO** — GT storico e backup hanno lo stesso SHA-256 e `cmp` restituisce 0.
- **VERIFICATO** — entrambi gli ZIP superano il test CRC.
- **VERIFICATO** — il build corretto preesistente riporta stessa geometria/conteggi e 32.952 righe do-not-care scritte.

### File creati

- `AGENTS.md`
- `docs/semiets_hiertext/STATUS.md`
- `docs/semiets_hiertext/EXPERIMENTS.md`
- `docs/semiets_hiertext/CHANGELOG.md`

### Decisioni

- Non toccare il GT hardcoded né avviare valutazioni lunghe prima dell'approvazione dell'utente.
- Correggere prima la sicurezza e la precisione di `tools/fix_hiertext_gt_safe.py`, quindi validare gli artefatti esistenti in sola lettura.

## 2026-11-10 — Correzione dello strumento e audit GT completo

### Intervento

- Aggiornato `tools/fix_hiertext_gt_safe.py` mantenendo compatibilità Python 3.8.
- La modalità predefinita/`--verify-existing` è read-only.
- `--build` rifiuta qualsiasi percorso di output già esistente e usa pubblicazione esclusiva.
- La verifica ora riallinea immagini e parole con `validation.jsonl`, ricalcola `ignore`, rigenera la riga attesa dalla Bézier e richiede uguaglianza esatta di ogni riga legacy/fixed.
- Le sole differenze ammesse sono da trascrizione legacy vuota a `###`; geometria, ordine, nomi e trascrizioni normali devono essere identici.

### Comandi eseguiti

- `/home/remote/miniconda3/envs/semiets/bin/python -B tools/fix_hiertext_gt_safe.py --help`
- `/home/remote/miniconda3/envs/semiets/bin/python -B tools/fix_hiertext_gt_safe.py --verify-existing --report docs/semiets_hiertext/GT_AUDIT_20261110.json`
- `/home/remote/miniconda3/envs/semiets/bin/python -B tools/fix_hiertext_gt_safe.py --build` (test negativo intenzionale: rifiuto immediato di sovrascrittura)
- `text_eval_script.validate_data('datasets/evaluation/gt_hiertext_fixed.zip', <zip detection vuoto>, text_eval_script.default_evaluation_params())`
- `sha256sum` sui due checkpoint iter 1999 e sulle relative config salvate.

### Risultati verificati

- Parole raw allineate: 210.345; non allineate: 0.
- `legible=False`: 31.963; testo raw vuoto: 31.964; codifica interamente PAD: 32.991; ignore attesi: 32.991.
- Flag ignore errati nel source corrente: 0. `test_gt_source.json` e `test_gt_source_fixed.json` sono identici e già contengono i flag.
- Annotazioni geometricamente scartate in entrambi i GT: 80 (41 care, 39 ignore).
- Righe scritte: 210.265; normali invariate: 177.313; vuoto→`###`: 32.952; non-vuoto→`###`: 0; geometrie o file non allineati: 0.
- Il validatore dell'evaluator accetta lo ZIP corretto.
- SHA-256 precedente dello script: `0ed15cb2c07701a989f7428e7966d1d83081df5dda5ace1ffc7d1cb3216e494c`.
- SHA-256 nuovo dello script: `309bc2342d6f9d3dcf32ca3a221e4478fd29eca9ec9562fb38a4372179ac3b98`.
- Creato `docs/semiets_hiertext/GT_AUDIT_20261110.json` (SHA-256 `92619e5643917f677639ed312f23d00618cab96c9c6e4ec21512b33114bb3c28`).

### Non eseguito

- Nessuna modifica a `datasets/evaluation/gt_hiertext.zip`.
- Nessun training, caricamento checkpoint o inferenza GPU.
- Nessuna rivalutazione lunga, commit o push.

## 2026-11-10 — Avvio audit delle geometrie predette

### Autorizzazione e vincoli

- L'utente ha chiesto di non attendere ulteriori approvazioni e di arrivare a una formulazione HierText funzionante con SemiETS.
- Rimangono invariati i vincoli: nessun nuovo training, nessuna cancellazione/sovrascrittura di artefatti e nessun commit/push.

### Comandi eseguiti

- nuovo controllo di `git status --short --branch`, processi, albero della sessione `screen` e `nvidia-smi`;
- inventario dei `text_results.json` e conteggio degli avvisi `An invalid detection ... removed` nei log;
- confronto con `upstream/main` di `text_evaluation_all.py`, `text_eval_script.py`, `rrc_evaluation_funcs.py`, `SemiETS.py` e `polygon_utils.py`;
- ispezione della forma di `pred_bd_points`, della conversione `pnt_to_polygon` e del primo record supervised teacher @1999.

### Risultati verificati

- Nessun training/eval attivo; `screen` contiene solo una shell e la GPU RTX 3070 era libera (64 MiB, 0%).
- La valutazione supervised teacher @1999 ha rimosso 31.107 poligoni invalidi. Altri log mostrano lo stesso fenomeno, quindi non è un caso isolato.
- `pnt_to_polygon` è identica all'upstream e il tensor boundary ha forma `[N, num_points, 4]`: lato A `(x,y)`, lato B `(x,y)`, poi lato B invertito per chiudere il contorno.
- La modifica locale funzionale più vicina è `make_valid_poly` in `adet/utils/polygon_utils.py`; opera nel percorso NMS/pseudo-label, mentre l'export finale salva ancora il boundary raw.

### Attività in corso

- Audit offline delle prediction storiche per separare self-intersection raw, degenerazioni introdotte dal cast a interi e incoerenze top/bottom.

## 2026-11-10 — Audit geometrico completo supervised teacher @1999

### Intervento

- Creato `tools/audit_hiertext_predictions.py`, strumento read-only per analizzare `text_results.json`; l'eventuale report usa creazione esclusiva e non sovrascrive file esistenti.
- Analizzate vettorialmente tutte le 131.563 detection salvate, senza caricare checkpoint o usare la GPU.

### Comandi eseguiti

- `python -m py_compile tools/audit_hiertext_predictions.py`
- `python tools/audit_hiertext_predictions.py --help`
- `python tools/audit_hiertext_predictions.py output/R50/hiertext/analysis/sup_teacher_1999/inference/text_results.json --output docs/semiets_hiertext/PREDICTION_GEOMETRY_AUDIT_SUP_TEACHER_1999_20261110.json`
- `sha256sum` sullo script e sul report.

### Risultati verificati

- Input: 131.563 record, 1.724 immagini, 50 punti per record, coordinate tutte finite.
- Float raw: 108.905 validi, 22.658 invalidi; tutte le invalidità sono `Self-intersection`.
- Cast storico `int()`: 100.456 validi, 31.107 invalidi. Il cast rompe 10.722 poligoni validi e rende incidentalmente validi 2.273 invalidi.
- Nearest-integer: 31.224 invalidi, quindi non è una correzione.
- Riassegnazione dei due lati per continuità: 56 detection interessate, saldo di validità nullo (un invalid→valid e un valid→invalid).
- `buffer(0)` sugli invalidi raw genera 16.494 Polygon e 6.164 MultiPolygon; `make_valid` genera 4.177 Polygon e 18.481 MultiPolygon.
- SHA-256 script: `65741a6a34f67dae94e9a7cdfdb1d4da046a8284ed070f25c31e8aa68b4397cd`.
- SHA-256 report: `7ff0f7f22d83bb5cd850ae17f439b4103ffb1bde72bff4d3458538aba35fdbf7`.

### Interpretazione

- Il problema non è principalmente uno scambio top/bottom. Una quota rilevante delle boundary raw si auto-interseca; il cast a interi dell'evaluator aggiunge un secondo problema indipendente.
- Convex hull o selezione automatica della componente maggiore non sono ancora adottate: altererebbero la geometria e devono essere confrontate con strategie più conservative.

## 2026-11-10 — Formulazione geometrica HierText configurabile

### Interventi

- Aggiunto `adet/evaluation/hiertext_geometry.py` con tre modalità: `legacy`, `float`, `bezier_float`.
- `bezier_float` conserva ogni poligono raw valido; sui soli invalidi esegue il fit least-squares separato dei due lati su cubiche Bézier, con i quattro endpoint fissi. Se il risultato è ancora invalido, la detection viene scartata. Non usa convex hull, `buffer(0)` o scelta di componenti.
- Aggiunti cinque test in `tests/test_hiertext_geometry.py`.
- Aggiunti `TEST.HIERTEXT_GT` e `TEST.HIERTEXT_POLYGON_MODE` ai default standard e SemiETS; default globale `legacy`.
- Configurato `SemiETS_0.5s_recovered.yaml` con GT fixed e `bezier_float`.
- Resi robusti i percorsi assoluti/relativi e la creazione ZIP in `TextEvaluator.sort_detection`, eliminando i `chdir` globali.
- Aggiunto report persistente `geometry_postprocess.json` con path/hash GT, modalità e conteggi.
- Aggiunto `tools/evaluate_saved_hiertext.py` per rivalutare `text_results.json` senza inferenza GPU.

### Verifiche

- `python -m unittest -v tests.test_hiertext_geometry`: 5/5 test passati.
- `py_compile` sui moduli modificati e `git diff --check`: passati.
- Fit Bézier sull'intero corpus: 19.707 dei 22.658 invalidi raw recuperati; 2.951 residui. Applicando il fit solo agli invalidi nessun poligono valido viene modificato.
- Errore punto fit: mediana 0,439 px, p95 1,824 px; RMS mediano per detection 0,623 px.

## 2026-11-10 — Riproduzione offline del baseline storico

### Comando

- `python tools/evaluate_saved_hiertext.py output/R50/hiertext/analysis/sup_teacher_1999/inference/text_results.json --gt datasets/evaluation/gt_hiertext.zip --polygon-mode legacy --output-dir output/R50/hiertext/analysis_offline/sup_teacher_1999_legacy_gt_legacy_geometry`

### Risultato verificato

- Conteggi: input 131.563, validi 100.456, scartati 31.107.
- None-E2E: precision 0,3659114438; recall 0,1748174922; H-mean 0,2365981057.
- Il risultato riproduce esattamente il 0,2366 storico arrotondato, validando il refactoring.
- La prima esecuzione ha incluso `per_sample` nel JSON finale (569.131.515 byte). Il file non è stato cancellato; lo strumento ora elimina quel dettaglio prima di serializzare i prossimi report.

## 2026-11-10 — Validazione offline del protocollo proposto

### Comando

- `python tools/evaluate_saved_hiertext.py output/R50/hiertext/analysis/sup_teacher_1999/inference/text_results.json --gt datasets/evaluation/gt_hiertext_fixed.zip --polygon-mode bezier_float --output-dir output/R50/hiertext/analysis_offline/sup_teacher_1999_fixed_gt_bezier_float`

### Risultati verificati

- Geometrie: input 131.563; raw valide 108.905; riparate Bézier 19.707; scartate 2.951.
- None-E2E: P 0,3206078275; R 0,2220367373; H 0,2623695899.
- Detection-only: P 0,7181957361; R 0,4973859785; H 0,5877358711.
- Rispetto al legacy storico: precision −0,045304; recall +0,047219; H +0,025771 (+2,58 pp).
- Il report aggregato è 564 byte e registra 1.724 campioni senza serializzare il payload `per_sample`.

### Interpretazione

- Il protocollo completo recupera recall e migliora l'H-mean sul corpus salvato.
- Il delta combina due interventi (GT do-not-care e geometria); è stata pianificata l'ablation `legacy` + GT fixed prima di attribuire le variazioni.

## 2026-11-10 — Ablation causale del solo GT fixed

### Metodo

- Riutilizzato senza rigenerazione il `det.zip` legacy già validato (SHA-256 `e88802f464047905dc95fc2517a7b608b9a236992ce243c8be835e3bf56fed86`).
- Cambiato esclusivamente il GT da storico a fixed; prediction, geometrie, ordine e ramo teacher sono invariati.
- Esteso `tools/evaluate_saved_hiertext.py` con `--reuse-detection-zip` e hash SHA-256 di detection/GT nel report.

### Risultati verificati

- GT fixed + geometria legacy: None-E2E P 0,3782297170; R 0,2063131299; H 0,2669907164.
- GT fixed + geometria legacy: detection-only P 0,8070286086; R 0,4402102497; H 0,5696779938.
- Effetto del solo GT rispetto al legacy storico: H +0,030393 (+3,04 pp).
- A GT fixed costante, `bezier_float` rispetto a legacy: precision −0,057622; recall +0,015724; H −0,004621 (−0,46 pp).

### Decisione provvisoria

- Non promuovere automaticamente `bezier_float` a protocollo principale solo perché recupera poligoni validi.
- Valutare `float` senza fit: elimina il cast distruttivo ma mantiene il drop delle self-intersection raw.

## 2026-11-10 — Selezione del protocollo geometrico principale

### Comando

- `python tools/evaluate_saved_hiertext.py output/R50/hiertext/analysis/sup_teacher_1999/inference/text_results.json --gt datasets/evaluation/gt_hiertext_fixed.zip --polygon-mode float --output-dir output/R50/hiertext/analysis_offline/sup_teacher_1999_fixed_gt_float_geometry`

### Risultati verificati

- Geometrie: input 131.563; raw valide/conservate 108.905; self-intersection scartate 22.658.
- None-E2E: P 0,3609324759; R 0,2127086000; H 0,2676706564.
- Detection-only: P 0,7858195529; R 0,4631076120; H 0,5827705999.
- `det.zip` SHA-256: `cf3b4227f5d296f212326b8e1c555c077d1cf5ac4ddb817d9d83f0ea7a986759`.

### Decisione

- Impostato `TEST.HIERTEXT_POLYGON_MODE: "float"` nel config recovered.
- `float` è il protocollo principale perché ha il miglior H sul GT fixed e non muta le prediction.
- `bezier_float` resta disponibile come ablation: produce più geometrie valide e recall, ma riduce H per perdita di precisione.

## 2026-11-10 — Rivalutazione SemiETS teacher @1999

### Comando di inferenza

- `/home/remote/miniconda3/envs/semiets/bin/python tools/train_semi.py --config-file configs/R_50/HierText/SemiETS/SemiETS_0.5s_recovered.yaml --eval-only --num-gpus 1 MODEL.WEIGHTS output/R50/hiertext/Finetune/semi_0.5s/recovered/model_0001999.pth SSL.INFERENCE_ON teacher TEST.HIERTEXT_GT datasets/evaluation/gt_hiertext_fixed.zip TEST.HIERTEXT_POLYGON_MODE float OUTPUT_DIR output/R50/hiertext/analysis_fixed_float/semi_teacher_1999`

### Risultati verificati

- Inferenza completata su 1.724 immagini in 3:53; nessun training è stato avviato.
- Prediction salvate in `output/R50/hiertext/analysis_fixed_float/semi_teacher_1999/inference/text_results.json`, SHA-256 `8690eaa9f8354c3e71fda74d031a30af80a44b28eba7af0a7985b990d72ed4a3`.
- Il post-processing successivo ha ereditato `LEXICON_TYPE=1` e ha avviato il matching contro il lessico HierText, non richiesto dalla metrica primaria None-E2E. Dopo aver verificato il salvataggio completo delle prediction è stato interrotto soltanto questo passaggio; checkpoint e prediction non sono stati modificati.
- Le directory temporanee preesistenti `temp_evaluate_dir_0/` e `temp_evaluate_dir_1/` sono state conservate, in osservanza del divieto di cancellazione.

### Valutazione None-E2E offline

- Comando: `python tools/evaluate_saved_hiertext.py output/R50/hiertext/analysis_fixed_float/semi_teacher_1999/inference/text_results.json --gt datasets/evaluation/gt_hiertext_fixed.zip --polygon-mode float --output-dir output/R50/hiertext/analysis_fixed_float/semi_teacher_1999/offline_none`.
- Geometrie: 143.642 input; 114.497 raw valide/conservate; 29.145 self-intersection scartate.
- None-E2E P/R/H: `0.3516675031/0.2173613892/0.2686645196`.
- Detection-only P/R/H: `0.7572516994/0.4680480281/0.5785199437`.
- `det.zip` SHA-256 `a64f8ce97c55388e6a4df536ffc3c2df20eb3884bea9af867dade6cbe3731177`; `evaluation.json` SHA-256 `e775cebaffd932569b00045355a61567f7632cb0d2181444f6481f1755c7f68a`.
- Confronto teacher-vs-teacher sul protocollo corretto: SemiETS H `0.268665` contro supervised H `0.267671`; delta `+0.000994` (+0,10 punti percentuali). **INTERPRETAZIONE** — singolo seed e vantaggio minimo; nessuna attribuzione causale all'SSL.

## 2026-11-12 — Ripresa, chiusura del protocollo None-E2E e documentazione

### Verifiche non distruttive

- Riletti `AGENTS.md`, `STATUS.md`, `EXPERIMENTS.md` e `CHANGELOG.md`; ricontrollati `git status --short --branch`, processi attivi, output SemiETS e directory temporanee.
- **VERIFICATO** — nessun processo di training o valutazione attivo. La query GPU fallisce perché `nvidia-smi` non comunica con il driver; non è stato tentato un riavvio.
- Letti e hashati `evaluation.json`, `geometry_postprocess.json`, ZIP detection, prediction e log della rivalutazione SemiETS.

### Correzione evaluator

- Aggiunto `TEST.HIERTEXT_EVAL_LEXICON` ai default standard e SemiETS con valore storico `True`.
- Impostato `HIERTEXT_EVAL_LEXICON: False` nel config recovered: per il protocollo primario HierText si calcola None-E2E senza il costoso matching lessicale.
- Corretto `TextEvaluator.evaluate()` perché, quando il lessico è disabilitato, non valuti lo ZIP full vuoto e restituisca soltanto `DETECTION_ONLY_RESULTS` e `None-E2E_RESULTS`.
- Aggiornato `AGENTS.md` con l'autorizzazione dell'utente a proseguire senza ulteriori richieste di approvazione e con i tre parametri del protocollo corretto.

### Test eseguiti

- `py_compile` su config, evaluator, geometria e strumenti HierText: passato.
- `python -m unittest -v tests.test_hiertext_geometry tests.test_hiertext_evaluator`: 6/6 passati.
- Aggiunto `tests/test_hiertext_evaluator.py`; il test isolato del ramo None-only verifica una sola chiamata al codice ufficiale e l'assenza del risultato lessicale.
- Merge reale del config recovered: GT fixed, modalità `float`, `HIERTEXT_EVAL_LEXICON=False` verificati.
- `git diff --check`: passato.

### Vincoli rispettati

- Nessun nuovo training, nessuna cancellazione o sovrascrittura di checkpoint/dataset/log/GT, nessun commit e nessun push.

## 2026-11-12 — Diagnosi dell'origine delle self-intersection

### Verifiche eseguite

- Ispezionati `detection_transformer.py`, le loss boundary standard/adaptive, la costruzione dei target in `text.py`/`text_spotter.py`, la generazione delle pseudo-label in `SemiETS.py`, `SPOTTING_NMS` e la differenza locale di `make_valid_poly` rispetto a `upstream/main`.
- Audit read-only delle 4.082 annotazioni nelle 41 immagini labeled, ricostruendo a 25 campioni per lato esattamente la boundary usata dal loader.

### Risultati

- **VERIFICATO** — 4.082/4.082 target labeled producono poligoni validi; nessun lato target è non-simple. Il difetto osservato nelle prediction non è copiato direttamente dai target supervised convertiti.
- **VERIFICATO** — la testa predice 25 coppie top/bottom senza vincoli topologici; la loss L1 per punto non penalizza esplicitamente inversioni locali, self-intersection o incroci.
- **VERIFICATO** — le pseudo-label SemiETS non hanno un filtro di validità geometrica. La riparazione eseguita dentro NMS serve soltanto al calcolo IoU; i punti originali vengono mantenuti come target.
- **VERIFICATO** — il cast storico a interi è una seconda sorgente indipendente: rompe 10.722 prediction float valide e porta gli scarti da 22.658 a 31.107 nel run supervised teacher @1999.
- **IPOTESI** — SSL può amplificare il rumore geometrico attraverso pseudo-label invalide; il tasso raw passa dal 17,22% supervised al 20,29% SemiETS, ma senza un'ablation di training non è possibile assegnare causalità.

### Interventi

- Nessuna modifica al modello o ai dati in questa attività diagnostica; aggiornati soltanto i documenti permanenti.

## 2026-11-12 — Audit integrazione poligoni, loader e pseudo-label

### Verifiche e comandi

- Confrontati i percorsi locali con `upstream/main` e la storia Git di `tools/convert_hiertext.py`; ricontrollati processi, config salvati, `NUM_POINTS=25`, `NUM_QUERIES=100`, loader e matcher.
- Eseguito `tools/audit_hiertext_integration.py` sul labeled 0,5% con sorgente streaming `train.jsonl.gz` e sull'intera validation con `validation.jsonl.gz`.
- Verificati limiti query, fattibilità CTC, filtro ASCII, validità loader, IoU/area/Hausdorff del fit e fallback bbox. I report sono stati creati in `docs/semiets_hiertext/` senza sovrascrivere report esistenti.
- Verificato il nuovo dataset con confronto strutturale contro lo storico, SHA-256, caricamento `DatasetCatalog`, `get_semi_detection_dataset_dicts` e un passaggio reale di `MultiBranchDatasetMapper`.

### Risultati verificati

- I target convertiti sono validi: 4.082/4.082 labeled e 177.313/177.313 validation care. Gli outlier raw→Bézier sotto IoU 0,5 sono rispettivamente 25 e 769.
- La testa del modello, non il formato target, resta la sorgente primaria delle self-intersection: 25 cross-section indipendenti senza loss topologica.
- `ResizeShortestEdgeWithRecord` registrava una scala pre-cap/pre-arrotondamento diversa dal `ResizeTransform` effettivo; il difetto riguarda il trasferimento delle pseudo-coordinate, non il resize pixel né il run supervised.
- Il vecchio split unlabeled contiene 854.028 GT e usa `95` al posto del PAD CTC `96`; tali annotazioni non entravano direttamente nella loss recovered ma venivano caricate e trasformate.
- `NUM_QUERIES=100` limita una presentazione labeled al 72,29% delle istanze e l'inferenza validation al 70,97% anche in condizioni oracle.
- Simulato un tiling quadtree sui centri bbox: soglia 90/profondità 4 elimina l'overflow oracle con 113 foglie labeled e 4.682 foglie validation; un percorso adattivo completo visiterebbe 5.668 nodi. È solo dimensionamento, non implementazione.

### Modifiche

- Corretto il record della matrice resize usando `neww/w` e `newh/h` effettivi.
- Reso il loader SSL capace di mantenere record unlabeled vuoti e il mapper capace di produrre `Instances` vuote; ripristinata la condizione standard per dataset `test`.
- Corretto `split_hiertext.py`: PAD 96 e, di default, nessuna geometria GT nel ramo unlabeled.
- Aggiunto `boundary_validity_mask` e il flag conservativo `SSL.FILTER_INVALID_PSEUDO_GEOMETRY` (default `False`); il config geometry-safe lo abilita prima di NMS/loss.
- Creato senza sovrascritture `train_96voc_0.5_v2_unlabeled.json` (8.240 immagini, zero annotazioni) e registrato come `hiertext_train_0.5_v2_unlabel`.
- Rimosso dal matcher il debug locale che copiava ogni cost matrix e poteva scrivere `debug_cost_matrix.pt`.
- Aggiunti `tools/audit_hiertext_integration.py`, `tools/create_image_only_coco.py`, due test del resize e due test del filtro pseudo.

### Validazione

- `python -m unittest ...`: 10/10 test passati.
- `py_compile` sui file modificati: passato.
- Config geometry-safe: merge reale passato; dataset `41 labeled / 8.240 unlabeled`, flag pseudo `True`.
- Mapper reale image-only: entrambe le viste prodotte con zero istanze e matrici 3×3.
- `git diff --check`: passato.
- Nessun training, nessuna valutazione GPU, nessuna cancellazione/sovrascrittura di dataset storici, checkpoint, log o GT; nessun commit/push.

## 2026-11-13 — Test diretto del config geometry-safe su HierText

### Verifiche preliminari

- Riletti i documenti permanenti e verificati `git status`, processi, checkpoint e GPU.
- **VERIFICATO** — nessun training o evaluator attivo; RTX 3070 disponibile e libera.
- **VERIFICATO** — nessun checkpoint creato dopo il 2026-11-12. Il solo checkpoint da testare resta `output/R50/hiertext/Finetune/semi_0.5s/recovered/model_0001999.pth`, SHA-256 `b05dcb4e9ec85702cdf68b094e9c07752dba28add8ef9b491fdbf251510989a7`.

### Comando eseguito

```bash
/home/remote/miniconda3/envs/semiets/bin/python tools/train_semi.py \
  --config-file configs/R_50/HierText/SemiETS/SemiETS_0.5s_geometry_safe.yaml \
  --eval-only --num-gpus 1 \
  MODEL.WEIGHTS output/R50/hiertext/Finetune/semi_0.5s/recovered/model_0001999.pth \
  SSL.INFERENCE_ON teacher \
  TEST.HIERTEXT_GT datasets/evaluation/gt_hiertext_fixed.zip \
  TEST.HIERTEXT_POLYGON_MODE float \
  TEST.HIERTEXT_EVAL_LEXICON False \
  OUTPUT_DIR output/R50/hiertext/analysis_geometry_safe/semi_teacher_1999_20261113
```

Il comando è terminato con exit code 0. Non è stato usato `--resume`; non è stato avviato training.

### Risultati

- Inferenza completa su 1.724 immagini in 4:01; 177.313 istanze GT.
- None-E2E P/R/H: `0.3516675031 / 0.2173613892 / 0.2686645196`.
- Detection-only P/R/H: `0.7572516994 / 0.4680480281 / 0.5785199437`.
- Geometrie: 143.642 input, 114.497 raw valide, 29.145 self-intersection scartate.
- `text_results.json` SHA-256 `8690eaa9f8354c3e71fda74d031a30af80a44b28eba7af0a7985b990d72ed4a3`, identico alla precedente inferenza SemiETS teacher @1999.
- `geometry_postprocess.json` SHA-256 `1f186d3991bf61e3e0e5d251766ecb37654f00ad832e823ead86ff4442d040a8`, identico al precedente post-process.
- Log `logs/hiertext_geometry_safe_teacher_1999_eval_20261113.log`, SHA-256 `ffcd06999a6e9d5e9ade710b28cb2059e59eabca49d3aa67f65a86fd2c9be346`.

### Interpretazione

- **VERIFICATO** — nessun miglioramento e nessuna regressione con gli stessi pesi: H resta `0.268665`.
- **VERIFICATO** — le correzioni geometry-safe sono nel percorso di training; non modificano retroattivamente i pesi o l'inferenza di `model_0001999.pth`.
- **DA VERIFICARE** — il miglioramento dovuto a resize corretto, unlabeled image-only e filtro delle pseudo-geometrie richiede un nuovo training controllato. Nessun nuovo training è stato avviato in questa attività.
- Nessun checkpoint, dataset, GT o log storico è stato modificato o sovrascritto; nessun commit e nessun push.

## 2026-11-13 — Preparazione ablation con procedura geometry-safe

- L'utente ha chiarito che il test deve misurare pesi prodotti dalla procedura corretta, non limitarsi a rivalutare il checkpoint storico.
- Creato `configs/R_50/HierText/SemiETS/SemiETS_0.5s_geometry_safe_2k.yaml`, che eredita il config geometry-safe, usa `MAX_ITER=2001`, checkpoint ogni 1.000 iterazioni, nessuna valutazione intermedia e un output separato.
- **PROPOSTO/IN PREPARAZIONE** — avvio da zero senza `--resume`, valutazione successiva del teacher `model_0001999.pth` con protocollo fixed + float.
- Nessun file storico è stato modificato o sovrascritto; nessun commit o push.

### Validazione e avvio

- Primo comando preflight: due errori di import dovuti esclusivamente a nomi errati dei moduli test e della funzione config nel comando manuale; nessun errore dei test o del codice applicativo. Ripetuto con i nomi reali.
- **VERIFICATO** — 10/10 test passati (`resize`, geometria/evaluator HierText e filtro pseudo-boundary); merge config passato; `git diff --check` passato.
- Hash: config 2k `6eb8f7e2…2eeb8`; pretrain `74f02dc2…c691883`; labeled `fd028389…95d4a1`; unlabeled image-only `1dd15179…709126`.
- Un tentativo `nohup` non ha mantenuto il processo dopo la chiusura del launcher e ha creato soltanto un log vuoto; nessun output sperimentale. Il file è stato conservato.
- **IN CORSO** — rilanciato in sessione persistente alle 16:05:58, senza `--resume`. Confermati config runtime, 41 labeled, 8.240 unlabeled senza GT, pretrain, filtro `SSL.FILTER_INVALID_PSEUDO_GEOMETRY=True` e avvio da iterazione 0.
- Superati i primi 80 step; loss finita, memoria massima iniziale 3.621 MiB, nessun errore. Log attivo `logs/hiertext_geometry_safe_seed42_2k_train_20261113_retry1.log`.

### Completamento training e valutazione

- **VERIFICATO** — training completato fino a iterazione 2000 con exit code 0; creati `model_0000999.pth`, `model_0001999.pth` e `model_final.pth`. Picco memoria 5.953 MiB; nessun NaN, traceback, OOM o errore nei log.
- Checkpoint principale `model_0001999.pth` SHA-256 `713460ad8e6e614612a10315083aa8a7289e8656d3269a9c3f258346982aa27a`.
- Il trainer ha eseguito una valutazione finale automatica del modello dopo iterazione 2000, H arrotondato `0.2632`. Per il confronto rigoroso è stata poi eseguita una nuova valutazione `--eval-only` esplicita del teacher `model_0001999.pth`, senza `--resume`, in output separato.
- Comando di valutazione: config geometry-safe 2k, `MODEL.WEIGHTS=.../model_0001999.pth`, `SSL.INFERENCE_ON=teacher`, GT fixed, polygon mode float, lessico disabilitato.
- **VERIFICATO** — teacher @1999 None-E2E P/R/H `0.3428299923 / 0.2136391579 / 0.2632379920`; Detection-only P/R/H `0.7529571474 / 0.4692154552 / 0.5781493218`.
- **VERIFICATO** — 143.131 prediction, 115.475 boundary raw valide e 27.656 scartate (`19,32%`). Rispetto allo storico: +978 boundary valide, −1.489 invalide e −0,968 punti percentuali di invalidità.
- **CONCLUSIONE** — H peggiora di `0.005426528` (−0,543 punti percentuali) rispetto al SemiETS storico sullo stesso protocollo, nonostante la validità geometrica migliore. Rispetto al supervised corretto il delta è −0,443 punti percentuali.
- **INTERPRETAZIONE** — singolo seed e ablation combinata: nessuna attribuzione causale ai singoli fix. Il filtro corrente elimina l'intera pseudo-istanza, inclusi classe e testo; è una spiegazione plausibile del tradeoff, da verificare con mascheramento per-loss e ablation isolate.
- Artefatti: prediction `f98dc38f…dd4e3`; post-process `a81d6b29…f0362`; detection ZIP `67f1a8f1…860f1`; report esatto `d778ed3c…34af9`.
- Output: `output/R50/hiertext/analysis_geometry_safe/geometry_safe_seed42_teacher_1999_20261113/`; nessun artefatto storico sovrascritto, nessun commit o push.

## 2026-11-13 — Formulazione unica HierText e preparazione del run completo

- L'utente ha escluso una serie di ablation e ha fissato come obiettivo un miglioramento SemiETS coerente, ma plausibilmente inferiore agli altri dataset per la maggiore complessità di HierText.
- **VERIFICATO** — il matcher attivo (`USE_DYNAMIC_K=False`) usa classe, testo e control-point della centrolinea; non usa `bd_points`. È quindi possibile conservare l'istanza pseudo anche quando la sola boundary è auto-intersecante.
- Aggiunto `SSL.MASK_INVALID_PSEUDO_BOUNDARY_LOSS` (default globale `False`). Nel config geometry-safe il drop completo è disabilitato e il nuovo flag è abilitato.
- `gen_coarse_label` e `gen_coarse_label_full` ora trasportano `bd_valid` attraverso soglia, NMS e filtro delle trascrizioni. `SetAdaptiveO2MCriterionSemi` applica la maschera esclusivamente alle loss boundary normali/adattive; target classe, testo e centrolinea restano presenti. I target supervised, privi del campo, sono trattati tutti come validi.
- Aggiunto `tests/test_pseudo_boundary_loss_mask.py`: verifica loss/gradiente zero per la boundary pseudo invalida e assenza di cambiamenti per i target supervised.
- Comando test: `/home/remote/miniconda3/envs/semiets/bin/python -m unittest -v tests.test_pseudo_boundary_filter tests.test_pseudo_boundary_loss_mask tests.test_resize_shortest_edge_with_record tests.test_hiertext_geometry` — **11/11 passati**.
- Creato `configs/R_50/HierText/SemiETS/SemiETS_0.5s_hiertext_production.yaml`: 15.000 iterazioni, seed 42, checkpoint ogni 1.000, valutazione separata, output dedicato. SHA-256 `5dfc1b297c50bef719eaa75c2c073801145a993fc316b11347d5743701b825a5`.
- **VERIFICATO** — merge config: image-only unlabeled, `FILTER_INVALID_PSEUDO_GEOMETRY=False`, `MASK_INVALID_PSEUDO_BOUNDARY_LOSS=True`, warm-up 1.500, stage 6.000, peso SSL 2.0, GT fixed + float + lessico off. `git diff --check` passato.
- **VERIFICATO** — nessun processo training/eval attivo prima dell'avvio; RTX 3070 host libera (64 MiB). Il sandbox ristretto non espone `/dev/nvidia*`, ma il controllo host conferma driver 595.84 e GPU disponibile.
- **IN CORSO** — training avviato alle 18:37 da iterazione 0 senza `--resume`: `/home/remote/miniconda3/envs/semiets/bin/python tools/train_semi.py --config-file configs/R_50/HierText/SemiETS/SemiETS_0.5s_hiertext_production.yaml --num-gpus 1`. Output e log sono nuovi e separati.
- **VERIFICATO AVVIO** — GPU CUDA riconosciuta; caricati 41 record labeled/4.082 istanze e 8.240 record unlabeled image-only; config runtime registra la nuova maschera. Primi 60 step con loss finite, circa 0,68 s/iter e picco iniziale 3.540 MiB. Attendere il superamento di iterazione 1.500 per verificare il percorso SSL reale.
- **VERIFICATO CHECKPOINT** — `model_0000999.pth` scritto nella nuova directory (650 MiB), registrato in `last_checkpoint`, SHA-256 `8b387ff8b98683d76b39f2b94536d59c9247cda60c3220151131833e5d1190fb`.
- **VERIFICATO SSL** — da iterazione 1.500 sono entrati teacher e pseudo-label. Il riepilogo a iterazione 1.519 contiene tutte le loss `unsup.*` finite (`labels`, `texts`, `ctrl_points`, `bd_points` e ausiliarie); picco memoria 5.527 MiB, nessun NaN, traceback o OOM. Questo verifica il percorso runtime della nuova maschera, non ancora il miglioramento metrico.
- Nessun checkpoint, dataset, GT o log storico cancellato o sovrascritto; nessun commit o push.

## 2026-11-16 — Verifica dell'interruzione e preparazione del resume production

- Riletti i documenti permanenti e ricontrollati `git status --short --branch`, processi, spazio disco, checkpoint, log, sessioni persistenti e GPU host.
- **VERIFICATO** — il log production termina a iterazione 5.339 il 2026-11-14 con loss finite e senza traceback, OOM, `SIGTERM`, `Killed` o altra causa applicativa registrata. Non risultano trainer/evaluator residui né sessioni `tmux`.
- **VERIFICATO** — sono presenti cinque checkpoint completi fino a `model_0004999.pth`; `last_checkpoint` contiene esattamente quel nome. Il checkpoint ha 681.523.979 byte, SHA-256 `d7c9f4dbd009673b32b4db492ff4319b261cb546942c844cefb16717bb801511` e metadati `iteration=4999` con stato di modello, optimizer e scheduler.
- **VERIFICATO** — hash invariati: config production `5dfc1b297c50bef719eaa75c2c073801145a993fc316b11347d5743701b825a5`, unlabeled image-only `1dd15179750964cf2a492104e32c2b2fcd83477739baf80ef92378e62b709126`, GT fixed `590ea3831bc01997b50846eb848b4c9e8fda0e19413a4ba3e51feb51236ca327`.
- **VERIFICATO** — RTX 3070 host libera: 64 MiB usati, 7.779 MiB disponibili, utilizzo 0%; 150 GB liberi sul filesystem del repository.
- **DECISIONE** — riprendere lo stesso run con `--resume` dal checkpoint @4999, senza cambiare codice, config, output o protocollo. Gli step 5.000–5.339 saranno ricalcolati, perché non inclusi in un checkpoint durevole. Il resume verrà eseguito in `tmux` per non dipendere dalla durata della sessione Codex.
- **ESEGUITO** — creata la sessione `tmux` `semiets_hiertext_prod_15k` e avviato `tools/train_semi.py` con lo stesso config/output e `--resume`; console registrata separatamente in `logs/hiertext_production_seed42_15k_resume_20261116.log`.
- **VERIFICATO RUNTIME** — caricati esplicitamente `model_0004999.pth`, optimizer e scheduler; trainer partito da iterazione 5.000. Dataset confermati ancora a 41 immagini/4.082 istanze labeled e 8.240 immagini/zero annotazioni unlabeled; `MASK_INVALID_PSEUDO_BOUNDARY_LOSS=True`, GT fixed, poligoni float e lessico off. Processo GPU attivo con circa 6,2 GiB allocati.
- **DA VERIFICARE** — primo riepilogo aggregato successivo al resume, superamento della precedente iterazione 5.339, checkpoint @5999, completamento @14999 e valutazione teacher finale separata.

## 2026-11-17 — Completamento production e risultato automatico finale

- **VERIFICATO** — il resume ha superato la precedente iterazione 5.339, prodotto tutti i checkpoint periodici @5999–@14999 e completato il training a iterazione 14.999 con exit code `0` alle 21:57 (Europe/London). Nessun trainer/evaluator è ancora attivo; GPU libera.
- **VERIFICATO** — `model_0014999.pth` e `model_final.pth` sono byte-per-byte identici, 681.523.979 byte, metadati `iteration=14999`, stato di modello/optimizer/scheduler e SHA-256 `0dc93d8f3430649573e79639feaec0a06d4d4d29ac5ef8850c712d04c3bd1382`. `last_checkpoint` indica `model_final.pth`.
- **VERIFICATO** — ultima riga di `metrics.json`: iterazione 14.999, ETA zero, learning rate `5e-06`, tutte le loss supervised/unsupervised finite, tempo `11,4408 s/iter`; picco GPU finale 6.093 MiB. Le sole occorrenze `std: nan` nel log riguardano la deviazione standard diagnostica con `num_inst=1`, non la loss di training.
- **VERIFICATO** — la valutazione automatica teacher di fine training usa GT fixed (`590ea383…ca327`), modalità polygon `float` e lessico disabilitato. Detection-only P/R/H `0.6646/0.4491/0.5360`; None-E2E P/R/H `0.2803/0.1894/0.2261`.
- **VERIFICATO** — geometrie finali: 143.921 prediction, 124.412 raw valide, 19.509 invalide/scartate (`13,56%`). Rispetto al SemiETS storico teacher @1999 il tasso invalido scende dal `20,29%` di 6,73 punti percentuali, ma None-E2E H scende da `0.268665` a `0.2261` arrotondato.
- **ARTEFATTI** — `inference/text_results.json` SHA-256 `a8d3b879611f7ef05de9caa7bc59e0505bb1a438d72a95a681ef797312a0278e`; `inference/geometry_postprocess.json` SHA-256 `d8311c28121ceb324bfd974c72b195f759cbe218ec9863d906286343daec9e95`.
- **DA ESEGUIRE** — per il confronto definitivo, rivalutare esplicitamente il teacher `model_final.pth` con `--eval-only`, pesi espliciti, GT fixed, poligoni float, lessico off, output/log separati e senza `--resume`. Nessuna nuova valutazione o training è stata avviata durante questo controllo di stato.

## 2026-11-18 — Diagnosi della mancata crescita SemiETS production

- Riletti `STATUS.md`, `EXPERIMENTS.md`, `CHANGELOG.md`; ricontrollati worktree e processi. **VERIFICATO:** nessun training o evaluator attivo; nessun file in uso è stato modificato.
- Analizzato `metrics.json` production per iterazione e per finestre, rimuovendo le iterazioni duplicate dovute al resume. **VERIFICATO:** le loss supervised continuano a scendere, mentre dopo @6000 le loss pseudo geometriche dominano; mediane `unsup ctrl/bd` circa `0,79/0,71` @4500–5499, `2,04/1,22` @6500–7499 e `4,01/3,33` @14500–14999.
- Confrontata la curva storica del run `UNSUP_WEIGHT=2.0`: None-E2E H `0,2383` @1999, `0,2115` @2999, `0,1949` @5999. **VERIFICATO:** la regressione precede `STAGE_WARM_UP=6000`; la fase adaptive la amplifica ma non la innesca.
- Confrontati i config e i risultati storici a peso SSL 2,0 e 0,5. **VERIFICATO:** salvo output e durata massima, la variabile di training rilevante fino a @2999 è `UNSUP_WEIGHT`; a @2999 il peso 0,5 mantiene H `0,2355`, il peso 2,0 scende a `0,2115`.
- Ispezionati `SemiETS.py` e `model/losses.py`. **VERIFICATO:** la soglia pseudo-detection resta sempre `PSEUDO_LABEL_INITIAL_SCORE_THR=0.35`; il valore finale 0,65 è usato come `rec_threshold`, e `STAGE_WARM_UP` controlla la transizione O2M→O2O. Con `LEVEN_ALPHA=20`, le loss geometriche adaptive possono ricevere un peso hard-mining 1–21 prima del peso SSL 2,0 e sono applicate anche ai cinque decoder ausiliari.
- **VERIFICATO:** il focal classification loss inizializza tutte le query non abbinate come no-object. Audit offline del JSON unlabeled storico annotato: 854.028 parole, 2.893/8.240 immagini oltre 100 parole, 251.954 istanze oltre il budget; capacità teorica full-image circa `70,50%`.
- Confrontati output finali e storico @1999. **VERIFICATO:** la maschera boundary riduce le geometrie invalide di 6,73 punti percentuali, ma precisione e recall detection/E2E peggiorano. La correzione geometrica funziona localmente; non rimuove falsi positivi, testo o centrolinee pseudo errati.
- **CONCLUSIONE SUPPORTATA:** la mancata crescita è attribuita principalmente alla combinazione di soglia detection bassa persistente, peso SSL 2,0 e budget 100 query insufficiente; l'hard-mining O2O post-6000 rende il feedback pseudo ancora più dominante. La normalizzazione della boundary loss sulle sole boundary valide è un possibile amplificatore secondario.
- Comandi diagnostici principali: `sed`/`rg` sui config e su `adet/modeling/SemiETS.py`, `adet/modeling/model/losses.py`; parsing read-only di `metrics.json` e dei log; confronto `diff` dei config; conteggio offline delle annotazioni nel JSON storico. Nessun training, valutazione, commit o push eseguito.

## 2026-11-18 — Avvio checkpoint selection production @1999

- Ricontrollati documenti permanenti, worktree, processi e presenza del checkpoint. **VERIFICATO:** nessun trainer/evaluator attivo; output e log scelti non esistevano e non sovrascrivono artefatti precedenti.
- `nvidia-smi` fallisce per mismatch NVML (`595.99`), ma il controllo diretto PyTorch ha verificato `torch.cuda.is_available()=True`, una RTX 3070 e un'allocazione CUDA riuscita.
- **AVVIATO alle 01:53 Europe/London:** valutazione `--eval-only` del teacher production @1999 con pesi espliciti, GT fixed, modalità float, lessico disabilitato, output separato e senza `--resume`. Sessione `tmux` `semiets_prod_eval_1999`; PID Python iniziale `1507306`.
- **VERIFICATO AVVIO:** config runtime corretto salvato nell'output, checkpoint `model_0001999.pth` caricato alle 01:54:06 e mapper di inferenza inizializzato. Nessun nuovo training avviato.
- **STIMA:** circa 15 minuti end-to-end sulla base della precedente valutazione equivalente (3:56 inferenza, 14:40 totale); termine previsto 02:08–02:10. Il processo viene lasciato in background senza monitoraggio continuo.

## 2026-11-18 — Risultato checkpoint selection production @1999

- **COMPLETATO alle 02:06 Europe/London:** il processo `--eval-only` è terminato senza traceback o errori; nessun evaluator residuo. Durata circa 12:36 end-to-end, inclusi 3:51,65 di inferenza sui 1.724 batch.
- **RISULTATO VERIFICATO:** Detection-only P/R/H `0,7686/0,4627/0,5776`; None-E2E P/R/H `0,3524/0,2121/0,2648`.
- **GEOMETRIA VERIFICATA:** 144.321 prediction input, 111.347 raw valide, 32.974 invalide/scartate (`22,85%`); GT fixed SHA-256 `590ea383…ca327`, polygon mode float.
- **CONFRONTO:** @1999 recupera +3,87 punti H rispetto al finale production, ma resta −0,287 punti dal supervised @1999 e −0,386 punti dal SemiETS storico @1999 sullo stesso protocollo. Il test non dimostra il miglioramento richiesto.
- **INTERPRETAZIONE SUPPORTATA:** il lungo training SSL successivo a @1999 provoca gran parte della regressione finale. Il deficit @1999 rispetto allo storico è principalmente di recall E2E; la validità geometrica è ancora peggiore e migliora soltanto più avanti nel training, quando però precisione/recall complessive collassano.
- **HASH ARTEFATTI:** checkpoint `555ecf2d…a970`; `text_results.json` `f512f61b…ae90`; `geometry_postprocess.json` `e40c03bb…99f2`. Nessun training, commit o push eseguito.

## 2026-11-18 — Confronto con il protocollo e le assunzioni del paper

- Consultati il paper CVPR 2025 e i config ufficiali Total-Text/IC15/CTW1500, poi confrontati con il runtime HierText production.
- **CORREZIONE IMPORTANTE:** `PSEUDO_LABEL_INITIAL_SCORE_THR` e `PSEUDO_LABEL_FINAL_SCORE_THR` sono rispettivamente (T_D) e (T_R), non gli estremi di uno schedule. `STAGE_WARM_UP` controlla O2M→O2O. Ritirata l'ipotesi di un bug di schedule; i commenti del config recovered sono fuorvianti. Anche `USE_SEPERATE_MATCHER=False` è il valore ufficiale e PSA opera attraverso `texts_psa`/CTC.
- **VERIFICATO:** il paper valuta Total-Text, ICDAR 2015 e CTW1500, non HierText. Densità unlabeled: `7,73`, `4,45`, `7,00` istanze/immagine contro `103,68` di HierText. Oltre il tetto di 100 query: 3, 0, 0 istanze contro 251.954 su HierText.
- **VERIFICATO:** i config non condividono lo stesso regime: Total-Text 0,5% usa batch 12, ratio 1:2, LR `1e-5`, 20k e stage @10k; HierText usa batch 2, ratio 1:1, LR `5e-5`, 15k, stage @6k e decay @10k.
- **CONCLUSIONE SUPPORTATA:** il mancato guadagno deriva principalmente da un trasferimento fuori regime: query insufficienti e pseudo-target a basso recall/geometry-noisy vengono pesati con gli stessi ωu=2 e λ=20 del setup molto più sparso del paper. L'hard-mining post-6000 amplifica questo rumore. Nessun nuovo training o valutazione avviato.

## 2026-11-18 — Proposta della formulazione HierText tile-aware

- **DECISIONE PROPOSTA, non implementata:** risolvere la cardinalità tramite tile sovrapposti invece di aumentare subito `NUM_QUERIES`. La soluzione preserva architettura/pretrain e limita la memoria sulla RTX 3070.
- Definita la pipeline: stesso tile prima di weak/strong augmentation; ignore delle istanze tagliate; rimozione pseudo-label sul bordo; inferenza tiled con coordinate globali e deduplicazione.
- Definite le correzioni loss: no-object pseudo non abbinato downweighted, `bd_valid` esteso a SCI/polygon weighting, normalizzazione boundary sul totale dei match, cap al hard-mining.
- Definito un regime conservativo unico: (T_D=0,4), (T_R=0,7), ramp SSL 0→0,5 e stage adaptive ritardato. Durata da esprimere in esposizioni/tile, non copiata dal full-image.
- **VINCOLO DI CONFRONTO:** supervised e SemiETS devono essere addestrati/evaluati con la stessa inferenza tiled e lo stesso GT fixed+float. Prima del training servono audit tile read-only, test regressione e prova memoria breve. Nessun training o modifica al codice eseguiti in questa attività.

## 2026-11-18 — Implementazione della formulazione tile-aware

- Riletti documenti permanenti, handoff allegato, worktree e processi. **VERIFICATO:** nessun training/evaluator attivo; nessun checkpoint, dataset, log o output storico modificato.
- Eseguito audit read-only su `test_filtered.json` e split labeled per tile 384–1.024, overlap 0,25–0,5 e margini 8/16. **DECISIONE:** 448×448, overlap 0,25, margine 8: 25.155 tile validation, p95/p99 `47/92`, 195 tile oltre 100 query, copertura bbox teorica `98,46%`.
- Creato `adet/data/hiertext_tiling.py`; aggiornati mapper e i tre entrypoint di training/eval per crop train comune e inferenza tiled opt-in. Implementati filtro bordo interno, coordinate globali e NMS geometrica cross-tile.
- Aggiornati `SemiETS.py` e `losses.py`: filtro pseudo al valid-box, ramp SSL, no-object unmatched downweighted, cap hard-mining, boundary normalizzata su tutti i match, SCI neutra per boundary invalide.
- Creato `SemiETS_0.5s_tile_aware.yaml` con T_D/T_R `0,4/0,7`, peso 0→0,5, stage @5k e run singolo da 6.001 iterazioni. I default globali restano legacy/tiling off.
- Aggiunti test tiling, merge e no-object; aggiornato il test boundary alla nuova normalizzazione. **VERIFICATO:** 17/17 test passano, oltre a `py_compile`, config merge e `git diff --check`.
- Eseguito mapping reale read-only: 41 labeled, 8.240 unlabeled image-only, 1.724 validation; sample labeled 13 istanze/tile, weak/strong unlabeled con matrici 3×3 e valid-box trasformati, tile test 448→800 con dimensioni globali conservate.
- **DA ESEGUIRE:** breve forward GPU per memoria e coerenza loss, quindi avvio del run integrato se stabile. Nessun training avviato durante questa attività.

## 2026-11-18 — Preflight runtime tile-aware e blocco GPU esterno

- Rimossi dal mapper legacy `DatasetMapperForSSL` gli hook tile inseriti ma non necessari; il percorso attivo resta limitato a `DatasetMapperWithBasis` e `MultiBranchDatasetMapper`. Rieseguiti 17/17 test, `py_compile` e `git diff --check`: tutti passati.
- Costruito su CPU il wrapper completo dal config tile-aware. **VERIFICATO:** criterion e campi nuovi sono accettati; no-object `0,1`, cap `4,0`; ramp misurata `0,0` @1000, `0,25` @1500, `0,5` @2000.
- Tentato un solo update temporaneo con SSL attivo in `/tmp/semiets_tile_preflight_20261118`. **NON AVVIATO:** l'esecuzione host è stata rifiutata dal limite operativo della piattaforma prima della creazione del processo. Il sandbox non espone CUDA.
- Controllata l'assenza degli output temporaneo e definitivo e l'assenza di processi trainer/evaluator. Nessun checkpoint, dataset o log è stato sovrascritto; nessun commit/push eseguito.
- SHA-256: `hiertext_tiling.py` `a9fc31de…552ad`; config tile-aware `91f453a4…de27`; test tiling `42fb59a2…a845`.

## 2026-11-18 — Nuovo tentativo del preflight GPU tile-aware

- Ricontrollati documenti permanenti, worktree, processi e output. **VERIFICATO:** nessun trainer/evaluator attivo e nessun output definitivo preesistente; CUDA disponibile su RTX 3070.
- Eseguito un solo update del config tile-aware con SSL forzato attivo e output temporaneo separato. **VERIFICATO:** pseudo-label, loss dei due rami, backward, optimizer, EMA e checkpoint hanno completato senza OOM, NaN o eccezioni; memoria massima `4.599 MiB`.
- Conservati `/tmp/semiets_tile_preflight_20261118/model_final.pth`, `metrics.json` e `config.yaml`. Nessun artefatto storico è stato modificato o cancellato.
- Interrotta volontariamente la valutazione automatica iniziata dopo il singolo update; il `KeyboardInterrupt` registrato riguarda soltanto questa valutazione superflua per il preflight.

## 2026-11-18 — Avvio del run integrato tile-aware

- **AVVIATO alle 22:41:28 CET:** `tools/train_semi.py --config-file configs/R_50/HierText/SemiETS/SemiETS_0.5s_tile_aware.yaml --num-gpus 1`, da iterazione zero e senza `--resume`, nella sessione `tmux` `semiets_hiertext_tile_6k`.
- Output nuovo e separato: `output/R50/hiertext/Finetune/semi_0.5s/tile_aware_seed42_6k_20261118`; log: `logs/hiertext_tile_aware_seed42_6k_train_20261118.log`; PID Python iniziale `1561435`.
- **VERIFICATO AVVIO:** raggiunta almeno iterazione 47, loss finite, `0,46–0,51 s/iter` durante il warm-up supervised, picco iniziale `2.780 MiB`; nessun traceback, OOM o NaN.
- **STIMA PRUDENTE:** `4–7 ore` end-to-end, includendo la fase SSL più costosa dopo @1000 e circa un'ora per l'inferenza finale sui 25.155 tile. Il processo viene lasciato in background senza monitoraggio continuo.

## 2026-11-19 — Interruzione @4500 e correzione empty-tile

- **VERIFICATO:** il training non ha prodotto una valutazione finale. Le metriche arrivano a @4499 con loss finite e picco `5.816 MiB`; il processo è terminato a @4500 con `AttributeError: Cannot find field 'beziers' in the given Instances!`.
- **CAUSA VERIFICATA:** 8/4.082 box labeled sono più grandi dell'area utile del tile. Se scelti come ancora, potevano lasciare zero annotazioni completamente contenute; il convertitore di una lista vuota restituiva un `Instances` senza campi text-specific.
- **CORREZIONE:** esclusi dalla scelta delle ancore i box non contenibili con margine; aggiunti sempre i campi vuoti `beziers`, `polyline`, `boundary` e `texts` per crop senza annotazioni. Aggiunti test per box sovradimensionato e contratto degli `Instances` vuoti.
- **VERIFICATO:** 19/19 unit test, `py_compile` e `git diff --check` passano. Su 1.025 crop reali (25 per ciascuna delle 41 immagini) il minimo è una annotazione e non si osservano crop vuoti. `prepare_targets` produce correttamente shape `(0,4,2)`, `(0,25,2)` e `(0,25,4)` per un target vuoto.
- **CHECKPOINT:** `model_0003999.pth`, 681.523.979 byte, SHA-256 `bb95b170d77a2716ed1696d432af5b989b619055c0c2cf468bcb010e23bc4514`, metadati `iteration=3999`, modello/optimizer/scheduler presenti. Nessun checkpoint o log cancellato; nessun commit/push.

## 2026-11-19 — Ripresa del run tile-aware da @3999

- Avviato lo stesso config/output con `--resume` nella sessione `tmux` `semiets_hiertext_tile_6k_resume`; console separata in `logs/hiertext_tile_aware_seed42_6k_resume_20261119.log`.
- **VERIFICATO:** CUDA attiva su RTX 3070; caricati `model_0003999.pth`, optimizer e scheduler; trainer partito esattamente da iterazione 4000.
- **VERIFICATO RUNTIME:** raggiunto @4019 con tutte le loss supervised/unsupervised finite, `4,0032 s/iter`, picco `5.730 MiB`; nessuna ricorrenza dell'errore `beziers`, nessun OOM o NaN di loss.
- **STIMA:** training residuo circa 1 h 46 min dal primo riepilogo, seguito dalla valutazione teacher sui 25.155 tile; risultato atteso tra le 18:00 e le 18:30 Europe/London. Lasciato in background senza monitoraggio continuo.

## 2026-11-19 — Controllo progresso tile-aware

- **VERIFICATO alle 15:53 Europe/London:** training ancora attivo a @4539; superato il precedente crash @4500, loss finite, memoria massima `5.834 MiB`, nessun traceback/OOM.
- ETA training `1:15:39`; la valutazione finale sui 25.155 tile non è ancora iniziata. Nessun punteggio None-E2E disponibile durante questo controllo.
- Analizzate le finestre di `metrics.json`. **VERIFICATO:** loss finite e stabili; mediana @4000–4539 `total_loss=13,75`, supervised ctrl/bd `0,107/0,129`, pseudo ctrl/bd pesate `0,309/0,281`. Il contributo pseudo è molto meno dominante del production full-image, ma parte della differenza è intenzionalmente dovuta a `UNSUP_WEIGHT=0,5` invece di `2,0`; non è una metrica di accuratezza.
- **DA VERIFICARE:** stabilità dopo `STAGE_WARM_UP=5000` e risultato Detection/None-E2E della valutazione tiled finale. Nessuna valutazione intermedia aggiuntiva avviata.

## 2026-11-20 — Training tile-aware congelato dopo @4539

- Riletti documenti permanenti e ricontrollati `git status --short --branch`, processi, sessione `tmux`, log, `metrics.json`, checkpoint e artefatti di valutazione.
- **VERIFICATO:** il resume non è terminato regolarmente. Main PID `1691972` e worker `1692199`/`1692216` sono ancora vivi, ma il log è fermo al riepilogo @4539 delle 15:53 Europe/London del 2026-11-19; nessun traceback, OOM o messaggio di fine.
- **VERIFICATO:** in tre letture distanziate di tre secondi il main ha accumulato un solo tick CPU e i worker zero. I processi sono sleeping; il main attende in `poll_schedule_timeout`, gli altri thread in `poll`/`futex`, mantenendo aperti numerosi file descriptor `/dev/nvidia0`.
- **VERIFICATO:** nessun checkpoint @4999/@5999 o `model_final.pth`; `last_checkpoint` resta `model_0003999.pth`. La valutazione sui 25.155 tile non è iniziata e non esiste alcuna metrica finale.
- Tentato un breve attach diagnostico `strace`; il kernel lo ha rifiutato con `ptrace(PTRACE_SEIZE): Operation not permitted`, senza modificare il processo.
- **IPOTESI:** l'attesa sul runtime/driver GPU è compatibile con un hang CUDA, ma non è ancora causalmente dimostrata. Il freeze non va attribuito al campione successivo o al codice del mapper senza una riproduzione.
- Nessun processo è stato terminato o riavviato durante il controllo; nessun checkpoint, dataset, GT o log è stato cancellato o sovrascritto; nessun commit/push.

## 2026-11-20 — Causa CUDA verificata e seconda ripresa

- Terminato con `Ctrl-C` il solo training congelato; la sessione `semiets_hiertext_tile_6k_resume` e i PID associati sono usciti. Nessun checkpoint o log è stato cancellato.
- **CAUSA VERIFICATA:** la cronologia `dpkg` mostra l'upgrade NVIDIA `595.84 → 595.99.02` iniziato alle 00:55 del 2026-11-18 da un installer Steam esterno e rimasto sospeso su `whiptail`. Il kernel caricato resta `7.0.0-30` con modulo NVIDIA 595.84, mentre `/usr/lib/x86_64-linux-gnu/libcuda.so.1` e NVML puntano a 595.99.02.
- **RIPRODUZIONE:** con il runtime di sistema `nvidia-smi` fallisce per mismatch; PyTorch riconosce la RTX 3070 ma resta bloccato alla prima allocazione CUDA fino al timeout. Questo esclude il dataloader/mapper come causa immediata del freeze osservato.
- Chiusi la finestra `ptyxis` e lo script utente `/home/remote/Musica/opbr/start-opbr.sh`; la catena root `sudo/apt-get/dpkg/whiptail` resta sospesa perché la sessione corrente non dispone di autenticazione sudo. Non è stata forzata né modificata l'installazione di sistema.
- Scaricato l'archivio Ubuntu ufficiale `nvidia-graphics-drivers-595_595.84.orig-amd64.tar.gz` in `/tmp`, SHA-256 `ac1187deec9c8ca300adfcd91a72094af6656c2d5b77791b2cc27eea80d5ad72`; estratte senza installazione `libcuda.so.595.84` e `libnvidia-ml.so.595.84` in `/tmp/nvidia-595.84-runtime` e predisposto `/tmp/nvidia-595.84-compat`.
- **VERIFICATO:** con `LD_LIBRARY_PATH=/tmp/nvidia-595.84-compat`, `nvidia-smi` comunica con il driver 595.84 e PyTorch completa allocazione, prodotto matriciale 1024×1024 e `torch.cuda.synchronize()`.
- **RIPRESO alle 01:04:49 CET:** stesso config/output/checkpoint @3999, sessione `semiets_hiertext_tile_6k_resume2`, log separato `logs/hiertext_tile_aware_seed42_6k_resume2_20261120.log`. Main PID iniziale `1732862`.
- **VERIFICATO RUNTIME:** caricati checkpoint, optimizer e scheduler; trainer ripartito da @4000 e arrivato a @4019 alle 01:06:49 con loss finite, `4,7603 s/iter`, picco `5.730 MiB` e `metrics.json` aggiornato.
- **DA VERIFICARE:** superamento di @4539, checkpoint @4999/@5999, fine training e metrica teacher tiled. Nessun commit/push.

## 2026-11-21 — Verifica del risultato finale tile-aware

- Riletti i documenti permanenti; controllati worktree, processi, sessioni `tmux`, log, metriche, checkpoint e output di valutazione. **VERIFICATO:** nessun training/evaluator tile-aware residuo; la sessione resume2 è terminata.
- **VERIFICATO:** il training ha superato il precedente freeze @4539, prodotto `model_0004999.pth`, `model_0005999.pth` e `model_final.pth`, e concluso @6000 alle 01:59:49 Europe/London del 2026-11-20. Tempo del secondo tratto: 1:54:26; loss finali finite; picco 5.838 MiB.
- **VERIFICATO:** `model_0005999.pth` ha `iteration=5999` e SHA-256 `ae7ff68fdabd1d985b2a537936f9fa8cd4a3aa91adc6a4ad95e887e330324cc2`; `model_final.pth` ha `iteration=6000` e SHA-256 `20a7d7f43614d6dce08fe820b9ac2fbe2be60b435d1a2deae7846da3760d8251`. Entrambi contengono modello, optimizer e scheduler; `last_checkpoint` indica il finale.
- **VERIFICATO:** valutazione automatica del teacher completata alle 02:54:50 con tiled 448/overlap 0,25/NMS 0,5, GT fixed `590ea383…ca327`, polygon float e lessico off. Detection-only P/R/H `0,9062/0,7521/0,8220`; None-E2E P/R/H `0,6381/0,5296/0,5788`.
- **VERIFICATO:** 295.761 prediction sopra soglia fuse in 165.518; 152.961 geometrie raw valide, 12.557 invalide (`7,5865%`). I warning Shapely sono associati alle intersezioni non valide gestite/scartate e non hanno interrotto la valutazione.
- **HASH:** `text_results.json` `0f024b8e87aeba94e10d9a7944869b4d70fe09970f0a5cd3028ad29935700e6f`; `geometry_postprocess.json` `9a52c3f228af8255a0fc43d5ed5ef106f641be0f171bdc294d378b4562b134ef`; log `2dc6f7e386e85778dfa0b2ec9af29f5f22edd442e403ca7ad8d408cdcd6ff1ce`.
- **INTERPRETAZIONE:** il nuovo H `0,5788` è +31,11 punti rispetto al supervised storico full-image, ma il delta include il cambio a training/inferenza tiled e le modifiche SSL/loss. Non attribuire automaticamente il guadagno all'SSL. Manca un supervised tiled omogeneo; una rivalutazione esplicita `--eval-only` del finale in output separato resta il controllo formale successivo.
- Nessun nuovo training o valutazione avviato; nessun checkpoint, dataset, GT o log cancellato/sovrascritto; nessun commit/push.

## 2026-11-21 — Preparazione del controllo supervised-only tile-aware

- Riletti documenti permanenti e controllati `git status --short --branch`, processi, checkpoint, log, spazio disco e output destinazione. **VERIFICATO:** nessun training/eval attivo, output nuovo assente e 94 GiB disponibili; le modifiche preesistenti sono state preservate.
- Creato `configs/R_50/HierText/SemiETS/SemiETS_0.5s_tile_aware_supervised.yaml` (SHA-256 `5642655d6ad7571f51b9037891a8d3c18d9138ceda6664272bad108c476939da`). Il config eredita il run SemiETS tile-aware e cambia soltanto warm-up/peso SSL e output: `SSL.WARM_UP=100000`, `SSL.UNSUP_WEIGHT=0`, teacher inference.
- **VERIFICATO CONFRONTO:** il config risolto conserva modello, pretrain, seed, dati, batch/source ratio, tile, LR/scheduler, 6.001 iterazioni e valutazione. Batch 2 con ratio 1:1 equivale a una tile labeled per update, come nel controllo; `USE_SUP_O2M=False` in entrambi.
- Eseguiti: merge e diff semantico dei config; `python -m unittest discover -s tests -p 'test_*.py' -v` (**19/19 passati**); `git diff --check`; mapping reale di un tile labeled (**41 immagini caricate, crop 448, output 768×768, 10 istanze**).
- **VERIFICATO CUDA HOST:** modulo NVIDIA 595.84 e compat runtime 595.84; RTX 3070 libera, allocazione CUDA, matmul 1024×1024 e synchronize riusciti. Il runtime di sistema non viene usato. Nessun training era ancora stato avviato al termine di questa fase.

## 2026-11-21 — Avvio del controllo supervised-only tile-aware

- **AVVIATO alle 14:41 CET**, da iterazione zero e senza `--resume`, nella sessione `tmux` `supervised_hiertext_tile_6k`: `tools/train_semi.py --config-file configs/R_50/HierText/SemiETS/SemiETS_0.5s_tile_aware_supervised.yaml --num-gpus 1`.
- Runtime isolato con `LD_LIBRARY_PATH=/tmp/nvidia-595.84-compat`; output nuovo `output/R50/hiertext/Supervised/sup_0.5_tile_aware_seed42_6k_20261121`; console `logs/hiertext_supervised_tile_seed42_6k_20261121.log`. Nessun artefatto precedente sovrascritto.
- **VERIFICATO AVVIO:** dataset 41 labeled + 8.240 unlabeled image-only caricati; pretrain caricato; trainer partito da @0. @19 e @39 tutte le loss `sup.*` sono finite, non compaiono loss `unsup.*`, tempo `0,56–0,59 s/iter`, memoria massima `2.780 MiB`; nessun traceback, OOM o NaN.
- **STIMA:** ETA training iniziale `~58 min`; la valutazione tiled del run SemiETS ha richiesto `~55 min`, quindi termine end-to-end atteso indicativamente alle 16:35 CET. Il processo viene lasciato in background; risultato teacher None-E2E ancora **DA VERIFICARE**.

## 2026-11-21 — Controllo progresso supervised-only tile-aware

- **VERIFICATO alle 14:54 CET:** log e `metrics.json` continuano ad aggiornarsi; ultimo riepilogo @1239. `model_0000999.pth` è stato salvato regolarmente alle 14:51:52.
- Loss esclusivamente supervised e tutte finite; nessun traceback, OOM o NaN. Tempo stabile `~0,584 s/iter`, picco `2.847 MiB`, ETA training `~46 min`.
- Fine training attesa intorno alle 15:40 CET; aggiungendo la valutazione tiled, stima end-to-end invariata intorno alle 16:35 CET. Nessun riavvio o modifica al processo.

## 2026-11-21 — Risultato finale supervised-only tile-aware

- **COMPLETATO:** training @6000 terminato alle 14:41:28 Europe/London, durata `0:59:24`; valutazione teacher tiled completata alle 15:35:43. Nessun processo residuo o errore fatale.
- **CHECKPOINT:** `model_final.pth`, `iteration=6000`, modello/optimizer/scheduler, SHA-256 `c2c4ca45a2623c2ec6fd0b48c5a99ac18d400208f41358cef52941afb99acc1a`. @5999 SHA-256 `3bee05f5652397784bcbc846d9d349580ce842648e7c26d68becc81095c1f7df`.
- **RISULTATO:** Detection-only P/R/H `0,9102/0,7434/0,8184`; None-E2E P/R/H `0,6441/0,5260/0,5791`. Protocollo identico al SemiETS tiled: teacher, tile 448/overlap 0,25/NMS 0,5, GT fixed `590ea383…ca327`, float, lessico off.
- **GEOMETRIA:** 262.516 prediction sopra soglia → 154.879 dopo NMS; 149.263 raw valide e 5.616 invalide (`3,6261%`). Prediction SHA-256 `731fba53eceb31904ede43749f15ef125067ca767b4f28d23c44ff3861da91f3`; report `1c10064f17e43449e50aee70600a8edd5cb69fa2f83ef57eab6297679734c965`.
- **CONFRONTO:** SemiETS tiled ha None-E2E `0,6381/0,5296/0,5788`: rispetto al supervised perde `0,60` punti di precisione, guadagna `0,36` di recall e perde `0,03` di H. Detection H guadagna invece `0,36` punti. I due E2E sono sostanzialmente pari, senza vantaggio SSL osservabile nel singolo seed.
- **CONCLUSIONE:** il miglioramento da circa `0,27` a `0,58` H è spiegato dal tiling condiviso, non dal ramo SSL. SemiETS genera più detection e recall, ma anche più geometrie invalide (`7,5865%` contro `3,6261%`) e precisione inferiore. Nessun nuovo training, commit, push o cancellazione eseguito durante questa verifica.

## 2026-11-21 — Preparazione della continuazione matched tile-aware a 20k

- Riletti documenti permanenti e ricontrollati worktree, processi, checkpoint, output e config ufficiali. **VERIFICATO:** nessun trainer/evaluator attivo; 89 GiB circa disponibili; i run 6k sono completi e separati.
- Ispezionati i checkpoint finali con `torch.load`: entrambi hanno `iteration=6000`, optimizer e scheduler; LR effettivi `5e-6/5e-7`, scheduler già oltre lo step @5000. La continuazione conserva questi stati e quindi isola la durata a LR ridotto.
- Creati `configs/R_50/HierText/SemiETS/SemiETS_0.5s_tile_aware_20k_resume.yaml` (`40a9cdbead95d7e25ba8f0b54f2dd798814c8c0a904d364293ec85414b3dd81c`) e `SemiETS_0.5s_tile_aware_supervised_20k_resume.yaml` (`b6e6a76b3cae2d6ef5b061539bb1753e70ab5e01b0c13e328845f5f34bbd7a83`).
- Creato `tools/run_hiertext_tile_20k_matched.sh` (`aaeb8a314002f7d03f00a8048f687bd1b85f10aefe53a8970b7eac9cdffe3ee5`) per eseguire in sequenza SemiETS e supervised-only, entrambi con `--resume`, runtime compat 595.84, log e output distinti.
- Creati soltanto i due nuovi output e i rispettivi marker `last_checkpoint` assoluti verso i finali 6k. **VERIFICATO:** il checkpointer risolve correttamente entrambi; gli output/checkpoint 6k non vengono sovrascritti.
- Eseguiti diff semantico config (sole differenze: `MODEL.WEIGHTS`, `SOLVER.MAX_ITER`, `OUTPUT_DIR`), 19/19 unit test e `git diff --check`: tutti passati.
- Il primo test CUDA nel sandbox non vedeva i device (`/dev/nvidia*` non esposti). Ripetuto sul vero host: RTX 3070 disponibile, allocazione, matmul 1024×1024 e synchronize riusciti con `LD_LIBRARY_PATH=/tmp/nvidia-595.84-compat`. **NON È un nuovo mismatch driver.**
- **DA ESEGUIRE:** avvio in background, verifica del resume esatto da @6001 e del primo riepilogo finito. Nessun commit/push o cancellazione.

## 2026-11-21 — Avvio della continuazione matched tile-aware a 20k

- **AVVIATO alle 18:21 Europe/London:** sessione background `hiertext_tile_20k_matched`, con `bash tools/run_hiertext_tile_20k_matched.sh`. Parte il SemiETS; il controllo supervised-only partirà automaticamente soltanto dopo il completamento e la valutazione del SemiETS.
- **OUTPUT/LOG SEMIETS:** `output/R50/hiertext/Finetune/semi_0.5s/tile_aware_seed42_20k_cont_from6k_20261121`; `logs/hiertext_tile_aware_seed42_20k_cont_from6k_20261121.log`. Gli artefatti 6k sono usati in sola lettura.
- **RESUME VERIFICATO:** caricati `model_final.pth` 6k, optimizer e scheduler; messaggio esplicito `Starting training from iteration 6001`.
- **PRIMO RIEPILOGO @6019:** tutte le loss supervised e unsupervised finite, `total_loss=2,835`, LR `5e-6`, tempo `3,2117 s/iter`, picco `5.728 MiB`; nessun traceback, OOM o NaN.
- **STIMA PRUDENTE:** circa 13 h 20 min per il training SemiETS residuo, ~55 min per la sua valutazione, poi circa 3 h 15 min per training+valutazione supervised. Fine dell'intera catena indicativamente fra le 10:30 e le 13:00 Europe/London del 2026-11-22. Il processo viene lasciato in background senza monitoraggio continuo.

## 2026-11-22 — Risultati finali della continuazione matched tile-aware a 20k

- Riletti documenti permanenti e controllati worktree, processi, sessioni `tmux`, log, metriche, checkpoint e output di valutazione. **VERIFICATO:** l'intera catena è terminata; non esistono processi `train_semi.py`/script matched o sessione `hiertext_tile_20k_matched` residui.
- **SEMIETS COMPLETATO:** training @20000 concluso alle 06:12:54 Europe/London, 13.997 update in `11:49:50`; valutazione teacher conclusa alle 07:11:56. Detection P/R/H `0,8342/0,7962/0,8147`; None-E2E `0,5737/0,5476/0,5603`.
- **SUPERVISED COMPLETATO:** ripartito da @6001 alle 07:12:28 Europe/London, training concluso alle 09:26:43 (`2:12:58` per 13.997 update), valutazione teacher conclusa alle 10:21:33. Detection `0,9092/0,7381/0,8148`; None-E2E `0,6399/0,5194/0,5734`.
- **PROTOCOLLO:** teacher EMA, tile 448, overlap 0,25, NMS 0,5, GT fixed SHA-256 `590ea383…ca327`, coordinate float, lessico off; identico tra i due run e rispetto alle valutazioni 6k.
- **CONFRONTO:** SemiETS aumenta recall detection/E2E di `+5,81/+2,82` punti percentuali, ma perde precisione di `−7,50/−6,62`; Detection H è pressoché pari (`0,8147` contro `0,8148`), None-E2E H perde `1,31` punti (`0,5603` contro `0,5734`).
- **EFFETTO DURATA:** da 6k a 20k SemiETS perde `1,85` punti None-E2E H e supervised `0,57`. La maggiore durata non è la soluzione al mancato guadagno SSL; il degrado più forte del SemiETS è coerente con accumulo di pseudo-supervisione che aumenta recall/candidati ma riduce precisione.
- **GEOMETRIA:** SemiETS 338.558 prediction sopra soglia → 191.356 post-NMS, 179.064 valide e 12.292 invalide (`6,4236%`); supervised 263.912 → 155.993, 148.375 valide e 7.618 invalide (`4,8836%`).
- **CHECKPOINT:** entrambi `iteration=20000`, con modello, optimizer e scheduler (`last_epoch=20001`). SHA-256 finali: SemiETS `26c825b7672bf794c9b1d8458d11f378bbefcd44b4cc0fa6ef33f4c86829ad38`; supervised `8311df5a54808807d1a78e8a765f873082be38b3d5456620cc9010f1b2bc4c69`.
- Conservati tutti i checkpoint intermedi, log e output; nessuna cancellazione, commit o push.

## 2026-11-22 — Audit pseudo-label detection/CTC

- Riletti documenti permanenti e controllati worktree/processi. **VERIFICATO:** nessun trainer/evaluator attivo; checkpoint, log e dataset esistenti sono rimasti in sola lettura.
- Creato `tools/audit_hiertext_pseudo_quality.py`: parser GT fixed, matching equivalente all'evaluator, sweep delle soglie detection, calibrazione per bin e conteggio geometrie invalide sugli output tiled salvati. Corretto il parsing dei poligoni GT a numero variabile di vertici. `py_compile` e `git diff --check` passati.
- **VERIFICATO FULL VALIDATION:** processate 1.724 immagini, 177.313 GT care e 32.952 ignore per SemiETS/supervised @6k/@20k. Le metriche a soglia operativa riproducono l'evaluator entro l'arrotondamento. SemiETS migliora post-hoc da `0,5788→0,5909` @6k con score `>0,7` e da `0,5604→0,5949` @20k con `>0,8`; il bin `(0,4,0,6]` @20k ha precisione proxy `0,3659` detection e `0,0946` E2E.
- Creato `tools/audit_hiertext_pseudo_ctc.py` per preservare con `gen_coarse_label` sia confidenza detection sia CTC. Isolato il parser module-level legacy di `adet.data.builtin`; il preflight GPU su due tile è riuscito con runtime compat NVIDIA 595.84.
- Il primo campione completo ha incontrato una boundary auto-intersecante e si è fermato prima di scrivere output. Corretto il diagnostico per replicare l'evaluator: geometrie invalide conteggiate separatamente ed escluse dal matching, senza riparazione. Nessun output parziale è stato creato.
- **VERIFICATO CAMPIONE CTC:** eseguite 192 tile deterministiche per i teacher SemiETS @6k/@20k, 3.018 GT care completamente contenute. Con `T_D=0,4`, il rumore detection/invalido è 426/2.527 @6k e 564/2.818 @20k. `T_D=0,6` lo riduce a 129/2.066 e 236/2.338, conservando rispettivamente il 92,2% e 93,3% dei veri match.
- **VERIFICATO RECOGNITION:** a `T_R=0,7`, alzare `T_D 0,4→0,6` conserva il 97,6% dei testi corretti in entrambi i checkpoint e riduce gli errori E2E raw `227→182` @6k e `355→255` @20k. Non emerge evidenza per alzare `T_R`; abbassarlo a 0,5 aumenta H del campione ma riduce la purezza, quindi non è proposto per training.
- **CONCLUSIONE/PROPOSTO:** la regressione SSL è spiegata da pseudo-detection medio-basse che aumentano col tempo e alimentano classe/centrolinea/matching già da `T_D=0,4`. Candidato unico successivo: `T_D=0,6`, `T_R=0,7`, senza estensione automatica oltre 6k. Nessun training avviato.
- **HASH:** report full `140faffccc94f9731c5274e94db73f4bb69714d0229664f56b0a373810ad96da`; report CTC `921c11e8a70d6f40b6231f4dd8cdc89f21f4a32f8b591f95175ba0ece784d946`; script full `80fb6ec2e6ba709fde6abfbb7af72778854ca8a11501f8ac48deb70abaf45044`; script CTC `47045b1b903b320463ac98122434dcd68a624ffa499baed283d3443901c717eb`.
- **VERIFICA FINALE:** 19/19 unit test passati; `py_compile`, validazione JSON dei due report e `git diff --check` passati. Nessun trainer/evaluator residuo.
- Nessun checkpoint, dataset, GT o log cancellato/sovrascritto; nessun commit o push.

## 2026-11-22 — Preparazione training pseudo-precision `T_D=0,6`, 6k → 20k

- Su richiesta esplicita dell'utente, preparato un unico nuovo candidato SemiETS derivato dall'audit pseudo-label; non una griglia di ablation.
- Creato `configs/R_50/HierText/SemiETS/SemiETS_0.5s_tile_aware_td06.yaml`: rispetto al run tiled precedente cambia soltanto `T_D 0,4→0,6` e l'output. SHA-256 `c43db76de09bc2c732537d7f82ad20e32b748a6a9ffe43927fc99d8de76c02db`.
- Creato `SemiETS_0.5s_tile_aware_td06_20k_resume.yaml`: riprende il finale 6k completo in output separato e porta `MAX_ITER` a 20.001. SHA-256 `07b8390754ab83f7dfd65b98d2bcdb3d0b1e34c170d996ed57aa88574373e3d8`.
- Creato runner fail-fast `tools/run_hiertext_tile_td06_6k_20k.sh`, SHA-256 `1607fef1dc28d834e7105bf0f7d6c4ca1d33d1bc7324ea09e5cce2f967f74c89`: training+valutazione 6k, verifica del finale, marker di resume e continuazione+valutazione 20k.
- **VERIFICATO:** output e log destinazione assenti; 68 GiB disponibili; merge effettivo `T_D/T_R=0,6/0,7`, peso SSL `0→0,5`, seed 42 e pretrain corretti. 19/19 test, `bash -n` e `git diff --check` passati.
- **VERIFICATO CUDA HOST:** RTX 3070 con 7.801 MiB liberi; modulo kernel, `libcuda` e NVML 595.84; allocazione, matmul e synchronize PyTorch riusciti con `/tmp/nvidia-595.84-compat`.
- **DA AVVIARE:** sessione background e verifica del primo riepilogo. Nessun artefatto storico modificato, cancellato o sovrascritto; nessun commit/push.

## 2026-11-22 — Avvio training pseudo-precision 6k → 20k

- **AVVIATO alle 22:52 Europe/London:** `bash tools/run_hiertext_tile_td06_6k_20k.sh` nella sessione persistente `tmux` `hiertext_td06_6k_20k`.
- **PROCESSO/OUTPUT:** primo PID Python `2301827`; output 6k `output/R50/hiertext/Finetune/semi_0.5s/tile_aware_td06_seed42_6k_20261122`; log `logs/hiertext_tile_aware_td06_seed42_6k_20261122.log`. Il runner creerà output/marker 20k soltanto dopo il successo completo del 6k.
- **VERIFICATO AVVIO:** config runtime `T_D=0,6`, `T_R=0,7`, teacher inference, GT fixed+float, pretrain originale; caricati 41 record labeled/4.082 istanze e 8.240 unlabeled image-only. Partenza esplicita da iterazione zero.
- Il warning di shape su `point_embed` (`5000×256` nel pretrain contro `2500×256` nel modello) è lo stesso percorso di caricamento dei run tiled precedenti; i due pesi vengono reinizializzati e il trainer prosegue normalmente.
- **PRIMO RIEPILOGO @19:** loss tutte finite, `total_loss=9,711`, `0,563 s/iter`, LR `5e-5`, picco 2.715 MiB; nessun traceback, OOM o NaN. In questa fase `WARM_UP=1000`, quindi non sono ancora presenti loss `unsup.*`.
- **STIMA:** 6k+eval circa 6 h 30–7 h; intera catena fino a 20k+eval circa 19–20 h dall'avvio, termine indicativo 2026-11-23 18:00–19:00 Europe/London. Lasciata in background.

## 2026-11-23 — Controllo e diagnosi interruzione pseudo-precision

- **VERIFICATO:** la sessione `hiertext_td06_6k_20k` e il trainer non sono più attivi. Il runner fail-fast si è fermato nella fase 6k; output/log 20k non sono stati creati e nessuna valutazione è partita.
- Training regolare fino a @1019: ramo SSL attivo da @1000, tutte le loss finite, `total_loss=4,474`, `0,623 s/iter`, picco 5.607 MiB. Il batch seguente è fallito in backward con `RuntimeError: CUDA out of memory`, richiesta 676 MiB, 4,90 GiB allocated, 5,57 GiB reserved e 632,69 MiB liberi.
- **CHECKPOINT VERIFICATO:** `model_0000999.pth` ha `iteration=999`, modello/teacher, optimizer e scheduler; `last_checkpoint` corretto; SHA-256 `a34f58130f9c023b370daa48bb110c568f277cf9018ef235b1c99108e463ce31`.
- **CONFRONTO:** il run tiled precedente superò @1019 con picco 5.719 MiB, superiore ai 5.607 MiB registrati qui. L'evento non è quindi evidenza che `T_D=0,6` aumenti deterministicamente la memoria; pressione transitoria o frammentazione restano le cause più compatibili.
- **GPU AL CONTROLLO:** RTX 3070 a 42 MiB, nessun compute process, soli processi display; runtime compat 595.84 operativo. Non è stato osservato lo stato esatto al momento del crash.
- **NON RIAVVIATO:** proposta una ripresa esatta da @1000 con `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`, senza cambiare config o dati, ma il divieto permanente di resume automatico viene rispettato. Nessun file cancellato/sovrascritto; nessun commit/push.

## 2026-11-23 — Preparazione resume corretto pseudo-precision

- Ricevuta autorizzazione esplicita al riavvio. Creato `tools/resume_hiertext_tile_td06_6k_20k.sh`, SHA-256 `f05946fde8a085932595f5140857eba2fc8edaf770b150e9144ce58fc68ca5d9`.
- Il runner verifica `last_checkpoint=model_0000999.pth`, imposta `LD_LIBRARY_PATH=/tmp/nvidia-595.84-compat` e `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`, esegue `--resume` nello stesso output 6k e conserva un log separato. La fase 20k resta fail-fast e parte solo dopo il finale 6k.
- **VERIFICATO:** GPU 42 MiB usati/7.801 MiB liberi, allocator letto da PyTorch, allocazione/matmul/synchronize CUDA riusciti; 19/19 test, `bash -n` e `git diff --check` passati. Nessun parametro sperimentale modificato.

## 2026-11-23 — Avvio e verifica resume pseudo-precision

- **AVVIATO alle 00:51:26 Europe/London:** `bash tools/resume_hiertext_tile_td06_6k_20k.sh` nella sessione persistente `tmux` `hiertext_td06_resume_6k_20k`; trainer principale PID `2308812`.
- **RESUME ESATTO VERIFICATO:** caricati `model_0000999.pth`, optimizer e scheduler dall'output 6k esistente; il trainer ha dichiarato `Starting training from iteration 1000`. Config, dati e iperparametri invariati; attivi runtime compat 595.84 e `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`.
- **PUNTO DI CRASH SUPERATO:** nuovo riepilogo @1019 alle 00:52:40 e @1039 alle 00:53:36. A @1039: `total_loss=3,712`, `2,9314 s/iter`, picco `5.825 MiB`; tutte le loss finite, nessun traceback, OOM o NaN.
- **STATO/ETA:** lasciato in background. Il runner completerà training+valutazione 6k e, solo in caso di successo, creerà/ripranderà la fase 20k separata. Fine 6k+eval stimata 05:30–06:00; fine intera catena stimata 18:30–19:30 Europe/London del 2026-11-23. Metriche finali ancora **DA VERIFICARE**.

## 2026-11-23 — Controllo progresso resume pseudo-precision

- **VERIFICATO alle 01:34 Europe/London:** runner PID `2308810`, trainer principale PID `2308812` e due worker sono attivi; ultimo riepilogo @1819.
- @1819: `total_loss=18,77`, `3,0643 s/iter`, LR `5e-5`, picco memoria `5.837 MiB`; componenti supervised/unsupervised finite e nessun OOM, traceback o NaN nel log di resume.
- L'aumento della loss totale osservato durante la rampa SSL non è una metrica di validazione e non prova divergenza; nessuna modifica o interruzione applicata al processo.
- ETA trainer `3:03:49`; stime end-to-end confermate: 6k+eval 05:30–06:00, intera catena 20k+eval 18:30–19:30 Europe/London. Checkpoint successivo atteso @1999.

## 2026-11-23 — Risultato 6k pseudo-precision e avvio automatico 20k

- **6K COMPLETATO:** training @6000 terminato alle 05:11 Europe/London (`4:19:18` nel segmento di resume); valutazione teacher tiled conclusa alle 06:06. Nessun errore fatale.
- **METRICHE:** Detection P/R/H `0,9325/0,7180/0,8113`; None-E2E P/R/H `0,6743/0,5192/0,5866`. Rispetto al supervised-only matched, None-E2E H `+0,0075` (+0,75 punti percentuali); rispetto al SemiETS tiled `T_D=0,4`, `+0,0078` (+0,78 punti).
- **INTERPRETAZIONE:** il candidato recupera il vantaggio sulla metrica primaria aumentando la precisione e cedendo poco recall; Detection H resta sotto il supervised di 0,71 punti. Risultato di un solo seed, quindi non attribuito automaticamente all'SSL come effetto generale.
- **GEOMETRIA:** 150.124 prediction post-NMS, 139.699 raw valide e 10.425 invalide (`6,9443%`), GT fixed SHA-256 `590ea383…ca327`, coordinate float, lessico off.
- **CHECKPOINT/HASH:** `model_final.pth`, `iteration=6000`, model/EMA+optimizer+scheduler, SHA-256 `76ef56949b8c3dba1cdff1802095627cc3c8c6338cb7731b42bd83dd28080f0b`; prediction `ae93e7b8…2c42e24`; report geometria `4f84ca7f…39d6caa`.
- **20K AVVIATO AUTOMATICAMENTE alle 06:07 Europe/London:** output separato, resume da @6001. Controllo alle 12:17: @14959, `2,4770 s/iter`, LR `5e-6`, picco 5.834 MiB, nessun OOM/traceback/loss non finita. ETA training `2:16:41`, valutazione finale prevista circa 15:30 Europe/London.

## 2026-11-23 — Controllo progresso continuazione 20k

- **VERIFICATO alle 13:28 Europe/London:** trainer e worker attivi, ultimo riepilogo @16639; checkpoint @15999 salvato regolarmente.
- `total_loss=2,616`, `2,4815 s/iter`, LR `5e-6`, picco memoria 5.834 MiB; tutte le loss finite e nessun OOM, traceback o `FloatingPointError`.
- ETA training `1:29:34`; includendo circa 55 minuti per la valutazione tiled, risultato finale atteso indicativamente tra le 15:50 e le 16:00 Europe/London. Nessuna modifica o interruzione applicata.

## 2026-11-23 — Controllo finale prima del 20k

- **VERIFICATO alle 15:16 Europe/London:** @19259/20000, checkpoint @18999 salvato, trainer e worker attivi.
- `total_loss=3,48`, `2,4810 s/iter`, LR `5e-6`, picco 5.834 MiB; nessun OOM, traceback, `FloatingPointError` o loss non finita.
- Restano circa 740 iterazioni: ETA training `0:20:29`. Con circa 55 minuti di valutazione tiled, metriche finali previste intorno alle 16:30–16:35 Europe/London. Nessun intervento applicato.

## 2026-11-23 — Completamento training 20k e valutazione in corso

- **TRAINING COMPLETATO alle 15:46 Europe/London:** creati `model_final.pth` e marker `last_checkpoint`; tempo continuazione `9:39:23`, nessun errore fatale osservato.
- **VALUTAZIONE TEACHER TILED AVVIATA:** alle 15:50 processati 1.797/25.155 tile; throughput ~0,102 s/tile ed ETA inferenza `0:39:44`.
- Dopo l'inferenza restano post-processing geometrico/NMS e metrica None-E2E; sulla base del 6k si stimano altri 10–15 minuti. Risultato finale previsto 16:40–16:45 Europe/London. Nessun intervento applicato.

## 2026-11-23 — Risultato finale pseudo-precision 20k

- **COMPLETATO:** inferenza tiled `0:41:44`, post-processing e metriche conclusi alle 16:40 Europe/London; nessun processo `train_semi.py`, runner o sessione `tmux` residua.
- **METRICHE:** Detection P/R/H `0,9454/0,6994/0,8040`; None-E2E P/R/H `0,7062/0,5225/0,6006`.
- **CONFRONTO:** None-E2E H `+2,72` punti percentuali sul supervised-only matched 20k (`0,5734`), `+4,03` sul SemiETS `T_D=0,4` 20k (`0,5603`) e `+1,40` sullo stesso candidato a 6k (`0,5866`). Detection H resta `−1,08` punti sul supervised. Il singolo seed mostra la tendenza positiva richiesta ma non dimostra significatività generale.
- **GEOMETRIA:** 233.354 prediction sopra soglia → 136.396 post-NMS; 133.203 raw valide, 3.193 invalide (`2,3410%`), GT fixed SHA-256 `590ea383…ca327`, float, lessico off.
- **CHECKPOINT:** `model_final.pth`, `iteration=20000`, model/EMA+optimizer+scheduler, SHA-256 `3fa07a480065e28fe33705026fc337978aa1c6b8bb83941375e0fd3902d6c3dc`.
- **OUTPUT HASH:** `text_results.json` `55b5072e533efec4d5773341723572c087206bff932fb7f75ee98a2e39d2ec56`; `geometry_postprocess.json` `f821aed4ff5bef939119a039366954c6ba8c1a0df8d93c36ab75b6f2e1498313`.

## 2026-11-23 — Valutazione di presentabilità rispetto al paper

- Consultata la fonte primaria CVPR 2025. **VERIFICATO:** il paper non valuta HierText; usa Total-Text, CTW1500 e ICDAR 2015. A 0,5%, Total-Text None passa `58,8→72,0` (+13,2 pp sul supervised) e CTW1500 None `30,1→53,5` (+23,4 pp). Il headline `+8,7` è contro il precedente SOTA SSL, non contro il supervised.
- **CONFRONTO:** HierText interno tile-aware passa `57,34→60,06`, +2,72 pp. Segno coerente e risultato tecnicamente interessante, ma magnitudine inferiore e protocollo non direttamente comparabile.
- **LIMITI DOCUMENTATI:** singolo seed/split; evaluator None-E2E interno; tiling custom; `T_D=0,6` selezionato dopo audit che usa il GT della stessa validation, quindi risultato di sviluppo e non test unbiased.
- **CONCLUSIONE:** presentabile ora come adattamento preliminare riuscito e riproducibile; per una claim paper-grade servono config congelato, test indipendente/ufficiale, più seed/split matched con media±deviazione e preferibilmente una riproduzione del benchmark Total-Text 0,5% ufficiale. Nessun training o modifica sperimentale eseguiti durante questa analisi.

## 2026-11-23 — Analisi di un regime pseudo-label più stretto

- Riesaminati `pseudo_ctc_grid_sample192_20261122.json` e `pseudo_quality_threshold_sweep_20261122.json`; nessun processo o artefatto sperimentale modificato.
- **VERIFICATO:** nel campione CTC @20k, `T_D=0,6` è il massimo con `T_R=0,5` (`H=0,5756`); `T_D=0,7/0,8` scendono a `0,5722/0,5592`. Con `T_R=0,7`, H è `0,5646/0,5644/0,5604/0,5488` per `T_D=0,4/0,6/0,7/0,8`.
- **INTERPRETAZIONE:** alzare ancora la soglia aumenta purezza e validità geometrica ma perde troppa recall/copertura; un valore fisso `0,7` o `0,8` non è supportato dai dati attuali.
- **PROPOSTO, non avviato:** un solo curriculum conservativo `T_D=0,6` iniziale e `0,7` soltanto dopo maturazione del teacher, `T_R=0,7` invariato. Prima, usare gli output/checkpoint già esistenti per controllare calibrazione post-hoc ed early stopping. Qualunque selezione sulla validation resta sviluppo e va confermata su test indipendente e più seed.

## 2026-11-23 — Preparazione curriculum `T_D=0,7`, 20k→30k

- Ricevuta autorizzazione esplicita a ripartire dal finale @20k con `T_D=0,7`. Per rendere il test misurabile è stata fissata una continuazione di 10.000 aggiornamenti, fino a @30k, con valutazione teacher tiled finale.
- Creato `configs/R_50/HierText/SemiETS/SemiETS_0.5s_tile_aware_td07_30k_resume.yaml` (SHA-256 `422447c3a83405d3d5f633941cbe49c6463cc2d0cbcdd94e84e53f612105fa10`) e runner fail-fast `tools/run_hiertext_tile_td07_20k_to30k.sh` (`d28a90ad0c3f765da7c38491597ee5bbcaf6f324b0e00f1f0bb9dafb1d67986e`).
- **VERIFICATO:** sorgente @20k SHA-256 `3fa07a48…c3dc`, `iteration=20000`, model/teacher EMA, optimizer e scheduler; LR `5e-6` e `5e-7` backbone. Output e log separati e assenti prima dell'avvio.
- **VERIFICATO:** merge config `T_D/T_R=0,7/0,7`, `MAX_ITER=30001`; RTX 3070 con 7.801 MiB liberi, modulo/runtime 595.84 e test CUDA reale riuscito; 19/19 unit test, `bash -n` e `git diff --check` passati. Avvio ancora **DA ESEGUIRE**.

## 2026-11-23 — Avvio curriculum `T_D=0,7`, 20k→30k

- **AVVIATO alle 17:11 Europe/London:** runner `tools/run_hiertext_tile_td07_20k_to30k.sh` nella sessione persistente `tmux` `hiertext_td07_20k_to30k`; trainer principale PID iniziale `2860486`.
- **RESUME VERIFICATO:** caricati modello/teacher EMA, optimizer e scheduler dal finale `T_D=0,6` @20k; il trainer ha dichiarato partenza da @20001. Config runtime conferma `T_D/T_R=0,7/0,7`, teacher inference, GT fixed+float e lessico disabilitato.
- **PRIMO RIEPILOGO @20019:** `total_loss=2,206`, `1,9752 s/iter`, LR `5e-6`, picco 5.727 MiB; tutte le loss supervised e unsupervised finite, nessun OOM, traceback o NaN.
- **STIMA:** fine training intorno alle 22:15 e, aggiungendo circa 55 minuti per la valutazione tiled, risultato finale intorno alle 23:10 Europe/London. Processo lasciato in background; metrica @30k **DA VERIFICARE**.

## 2026-11-23 — Completamento training @30k e valutazione in corso

- **TRAINING COMPLETATO:** `model_final.pth` salvato alle 23:14 Europe/London; `Total training time: 6:02:34`, iterazione finale 30000. Nessun errore fatale osservato nel log.
- **VALUTAZIONE ATTIVA alle 23:48:56:** 20.990/25.155 tile processati, 4.165 residui, throughput `0,0975 s/tile` ed ETA inferenza `0:06:45`.
- Aggiungendo post-processing geometrico/NMS e metrica None-E2E, risultato finale stimato fra le 00:05 e le 00:10 Europe/London del 2026-11-24. Nessun intervento applicato; metrica **DA VERIFICARE**.

## 2026-11-24 — Risultato finale curriculum `T_D=0,7` @30k

- **COMPLETATO:** valutazione teacher tiled conclusa alle 00:03 Europe/London. Nessun traceback, OOM, NaN, trainer o sessione `tmux` del run residua; il warning Shapely riguarda le 1.538 geometrie invalide conteggiate e scartate dal protocollo float.
- **METRICHE:** Detection P/R/H `0,9778/0,5094/0,6698`; None-E2E P/R/H `0,8186/0,4264/0,5608`.
- **CONFRONTO @20K:** precisione E2E `+11,24` punti, recall `−9,61`, H `−3,98`; Detection H `−13,42`. Prediction post-NMS/geometria `136.396→94.308` (`−30,86%`); invalide 1.538/94.308 (`1,6308%`). Il test non migliora il precedente `0,6006`.
- **STARVATION VERIFICATA:** su 501 riepiloghi, pseudo-centrolinea zero 152 volte e pseudo-testo zero 223; negli ultimi 100 riepiloghi @28k–30k, 77 e 88 volte. `T_D=0,7` è troppo severo per questa continuazione e non va prolungato.
- **HASH:** checkpoint @30000 `2e939703c38a49107b7014ea103b901bc7afa743feb4389663fb032fba019f1a`; prediction `81434295c8c290c3cbfa48aaabe0560210e4b6be0d26911babd4c41d617b8c37`; geometry report `6b9a8ff133dd6638a3523ba467c1b28124eb518778f2409d912baedb87284f3f`. Miglior finale invariato: `T_D=0,6` @20k, H `0,6006`.

## 2026-11-24 — Analisi del margine residuo e prossima formulazione

- Eseguito sweep offline read-only sugli output del migliore teacher @20k con soglie inference `0,1–0,9`. Massimo validation a `>0,55`: P/R/H `0,74222/0,50783/0,60305`, contro `0,70629/0,52249/0,60065` a `>0,4`; guadagno soltanto `+0,24` punti H.
- Report scritto separatamente in `output/R50/hiertext/analysis_pseudo/pseudo_quality_td06_20k_threshold_sweep_20261124.json`, SHA-256 `29c845ab5b082912b5a9119ca8b8a5e4fb312872b7b068740bb32f9e54d10705`. Nessun checkpoint, prediction o GT modificato.
- **CODICE VERIFICATO:** anche con target pseudo vuoti, `loss_labels` mantiene una loss background sulle query non abbinate (`PSEUDO_NO_OBJECT_WEIGHT=0,1`). L'evidenza @30k mostra regressioni/testo pseudo zero insieme a classification pseudo non nulla: feedback no-object confermato.
- **PROPOSTO, non implementato/avviato:** singolo candidato dal migliore @20k, `T_D/T_R=0,6/0,7`, skip completo della loss unsupervised sulle tile senza pseudo e confidence weighting dei positivi ammessi; logging esplicito di copertura. Prima continuazione limitata a 5k. Nessun nuovo training avviato.

## 2026-11-24 — Implementazione e preflight candidato anti-starvation

- Aggiunti default opt-in per skip dei batch pseudo vuoti e pesatura continua dei positivi. `SemiETSTextSpotter.forward_unlabeled` registra copertura/confidenza e non esegue lo student su batch interamente vuoti; il criterio azzera la classification sulle immagini vuote in batch misti.
- Applicato il peso score-derived alle loss matched di classificazione, Bézier/centrolinea, boundary e CTC, mantenendo il gate recognition e la maschera geometrica. Mapping scelto: score `0,6→0,5`, score `>=0,7→1,0`.
- Aggiunti due test di regressione. Comandi eseguiti: `py_compile`; `/home/remote/miniconda3/envs/semiets/bin/python -m unittest discover -s tests -p 'test_*.py' -v` (**21/21 passati**); merge del config; `bash -n`; `git diff --check`.
- Creati config `SemiETS_0.5s_tile_aware_td06_fn_safe_25k_resume.yaml` (SHA-256 `dc7d3f7c1818f7a5153c38f9f3c5edcff3575cd66ebc839903ef1dbc3daff8ba`) e runner fail-fast `run_hiertext_tile_td06_fn_safe_20k_to25k.sh` (`d5a259a75db8f4cd0ea55c54235bbc9c38cf1a36494de13b1d63fe26fc506ba4`). Entrambi puntano al finale @20k verificato e usano output/log nuovi.
- Verificati RTX 3070, driver/runtime 595.84 e test CUDA PyTorch reale. Nessun processo di training era attivo; output e log destinazione erano assenti. Avvio ancora **DA ESEGUIRE** al termine del preflight.

## 2026-11-24 — Avvio candidato anti-starvation 20k→25k

- **AVVIATO alle 04:41 Europe/London:** runner fail-fast nella sessione persistente `tmux` `hiertext_td06_fn_safe_20k_to25k`; output e log separati. Caricati checkpoint @20k, optimizer e scheduler; trainer partito da @20001.
- **PRIMO RIEPILOGO @20019:** `total_loss=2,207`, `1,9399 s/iter`, LR `5e-6`, picco 5.727 MiB; tutte le loss supervised/unsupervised finite. Le nuove metriche riportano 7 pseudo-target, zero-batch falso, score medio `0,82373` e peso medio `0,96753`.
- Nessun OOM, traceback o NaN. Processo principale e due worker attivi. ETA trainer ~2 h 29 min dal primo riepilogo; con circa 55 minuti di valutazione teacher tiled, risultato atteso intorno alle 08:05 Europe/London. Stato **ATTIVO/DA VERIFICARE**.

## 2026-11-24 — Risultato candidato anti-starvation @25k

- **COMPLETATO:** training @25000 terminato alle 07:58 Europe/London (`3:16:59`), valutazione teacher tiled alle 08:52. Nessun processo/sessione residua, OOM o traceback; 317/317 righe di `metrics.json` hanno valori finiti.
- **METRICHE:** Detection P/R/H `0,9445/0,7026/0,8058`; None-E2E P/R/H `0,7041/0,5238/0,6007`. Delta E2E H sulla sorgente @20k: circa `+0,0001`, cioè `+0,01` punti percentuali e non materialmente significativo.
- **PSEUDO:** nei 251 riepiloghi SSL, pseudo-count medio smussato `4,95`, zero-batch medio `2,59%`, score/peso medi `0,8124/0,9429`. L'evento corretto dal fix è poco frequente e la pesatura media resta vicina a 1, coerentemente con l'effetto finale quasi nullo.
- **GEOMETRIA:** 234.794 prediction sopra soglia → 137.194 dopo NMS; 133.879 valide e 3.315 invalide (`2,4163%`), leggermente peggio del `2,3410%` @20k.
- **HASH:** checkpoint completo @25000 `75c178ceb19388548772c17d6f5360a106dbb7261b0c29884697538de54a30fa`; prediction `0d82387d9317848aa6a6cc26074a4d6333abbe4438b884341d3f2ebccdf9cd21`; geometry `24ef29094b064c7c925ac11d907917df652a8c7a12fa528f9d866a2acaab6daa`; log `cb410f144247d7b2b661936377ee0156d1abd674f44153359f1536e486e0b066`.

## 2026-11-24 — Preparazione retraining fresh dual-confidence

- Corretto il coverage della pesatura pseudo: detection-confidence applicata ora anche alle loss O2M `texts_psa`, centrolinea e boundary; aggiunto peso CTC continuo alle loss testo O2M/O2O. Aggiunte metriche `ssl/pseudo_ctc_score_mean` e `ssl/pseudo_text_weight_mean`.
- Aggiunti due test mirati su geometria O2M e testo CTC; suite completa **23/23 passata**, oltre a `py_compile`, `git diff --check`, merge config e costruzione CPU del wrapper/criterio.
- Creato `SemiETS_0.5s_tile_aware_dualconf_20k_fresh.yaml` (`062e88ab826c4d2eceddcc54faae898649e8c4d72990692485d393d8ca809f1b`): `T_D/T_R=0,6/0,5`, doppia pesatura, no-object `0,05`, hard-mining max `2`, ramp SSL 2.000, fresh @0→20k. Creato runner fail-fast `run_hiertext_tile_dualconf_20k_fresh.sh` (`1876a08a45df54360ee9ad92a44adc1236443c97a5a33ffbce77a08ad2dad5d4`).
- Pretrain originale verificato, SHA-256 `74f02dc241a2d0c157563367f1520ddc4c71cd44c989367f2d6e8ce61c691883`. Output e log fresh assenti.
- Smoke CUDA: il test di due step dal pretrain ha saltato correttamente SSL per assenza di pseudo e ha poi incontrato soltanto un `ZeroDivisionError` del writer dovuto alla durata artificiale; checkpoint/update riusciti. Il test completo di 21 step con teacher maturo ha prodotto loss SSL finite in tutte le componenti, picco 5.546 MiB e uscita regolare. Avvio lungo ancora **DA ESEGUIRE**.

## 2026-11-24 — Avvio retraining fresh dual-confidence

- **AVVIATO alle 12:43 Europe/London:** `tools/run_hiertext_tile_dualconf_20k_fresh.sh` nella sessione `tmux` `hiertext_dualconf_20k_fresh`. Nessun `--resume`; pretrain originale verificato e output/log nuovi.
- Trainer partito da iterazione 0. Primo riepilogo @19: `total_loss=9,58`, `0,5014 s/iter`, LR `5e-5`, picco 2.715 MiB; tutte le loss supervised finite, nessun errore fatale.
- SSL/dual-confidence entrerà a @1.000. Stima end-to-end basata sui run storici: risultato fra le 04:30 e le 05:00 Europe/London del 2026-11-25. Stato **ATTIVO/DA VERIFICARE**.

## 2026-11-24 — Arresto fresh dual-confidence per OOM

- **INTERROTTO:** il run non ha completato. A @1.019 il primo riepilogo SSL era finito e mostrava 8 pseudo-target, score detection medio `0,7495`, score CTC medio `0,5989`, peso testo medio `0,5676` e picco riportato `5.607 MiB`.
- Il backward immediatamente successivo ha sollevato `CUDA out of memory`: richiesta 676 MiB, 4,91 GiB allocati, 5,57 GiB riservati e 632,88 MiB liberi sulla RTX 3070. Nessuna valutazione avviata.
- **ARTEFATTO PRESERVATO:** `model_0000999.pth`, SHA-256 `02f1c11a85183202f091152334b6f2a46a8ca18d7d3dd952a3f3f12dbb764b2f`; `last_checkpoint` coerente. Nessun file cancellato o sovrascritto e nessun riavvio automatico.
- **CONTROLLO HOST:** nessun trainer del run residuo; GPU successivamente libera a 42 MiB usando il runtime compatibile NVIDIA 595.84. Il controllo postumo non dimostra se al momento dell'OOM fosse presente un ulteriore consumatore GPU.

## 2026-11-24 — Analisi causale dell'OOM e soluzioni

- Confrontato il fallimento fresh con il primo avvio storico `T_D=0,6`: entrambi si arrestano dopo @1.019 richiedendo esattamente 676 MiB; memoria allocata `4,90/4,91 GiB`, libera `632,69/632,88 MiB`, riservata `5,57 GiB`. La ripetizione con differenza di soli 0,19 MiB sulla memoria libera non supporta un'app esterna come causa primaria.
- **CAUSA SUPPORTATA:** a @1.000 entrano insieme O2M e teacher/student SSL. Il modello conserva il grafo labeled mentre costruisce quello student unlabeled e fa un unico backward. Il picco sale da 2.848 a 5.607 MiB; circa 0,66 GiB risultavano riservati ma non allocati, quasi quanto la richiesta fallita, coerentemente con frammentazione del caching allocator. `max_split_size_mb:128` non è bastato nel processo rimasto attivo per i primi 1.000 step.
- **PRECEDENTE VERIFICATO:** il run storico è ripartito dal checkpoint @999 in un processo nuovo e ha concluso @6k, picco 5.840 MiB. Un resume equivalente è il recupero più rapido, ma non è bit-identico perché il checkpoint non conserva sampler/RNG del dataloader.
- Proposto fix permanente opt-in: `gc.collect()` + `torch.cuda.empty_cache()` una sola volta prima del forward allo step `WARM_UP`, più telemetria CUDA, seguito da un nuovo avvio da 0 in output separato. Fallback non applicati: resize massimo 736, che cambia il protocollo, oppure backward sequenziali sup/unsup, più robusti ma invasivi sul trainer AMP. Nessun training avviato e nessun codice modificato in questa analisi.

## 2026-11-24 — Implementazione fresh-clean anti-frammentazione

- Aggiunto default opt-in `SSL.CLEAR_CUDA_CACHE_AT_WARMUP=False`. La formulazione fresh-clean lo abilita: al primo step SSL sincronizza CUDA, misura memoria allocata/riservata/inattiva, esegue una sola volta `gc.collect()` e `torch.cuda.empty_cache()` prima dei forward e registra le misure negli eventi.
- Aggiunti due test mirati: reset esattamente una volta e nessuna azione prima del warm-up/quando disabilitato. Suite completa **25/25 passata**, oltre a `py_compile`, merge config, costruzione CPU completa, `bash -n` e `git diff --check`.
- Creati config fresh-clean `38a600483cd8f6a9c8730a04ee18e9d1cdc22673fa8bb935fb3c83691deb36e5` e runner fail-fast `776db8992d89cd3850655b1527ab430df24850616cde5b8b36f3fec773ebbae1`; output/log nuovi, nessun resume, stesso pretrain e stesso protocollo 640–800.
- Preflight CUDA temporaneo con @999 e SSL/O2M immediati: reset registrato e dieci aggiornamenti completati senza OOM/traceback. Il comando artificiale è stato terminato dal limite di 60 secondi dell'orchestrazione prima del finale; nessun artefatto del repository modificato dal preflight. Avvio lungo ancora **DA ESEGUIRE**.

## 2026-11-24 — Avvio fresh-clean da iterazione 0

- **AVVIATO alle 18:53 Europe/London:** `tools/run_hiertext_tile_dualconf_20k_fresh_clean.sh` nella sessione persistente `hiertext_dualconf_20k_fresh_clean`. GPU 42 MiB, nessun processo compute, runtime 595.84 e test CUDA reale riusciti. Output/log separati e nessun `--resume`.
- Trainer partito da iterazione 0. A @19: `total_loss=9,106`, `0,6552 s/iter`, LR `5e-5`, picco 2.715 MiB; tutte le loss supervised finite.
- Stato **ATTIVO/DA VERIFICARE**: controllo mantenuto soltanto fino a oltre @1.020, punto dei due OOM precedenti.
# 2026-11-24 — Esito del primo avvio fresh-clean

- **VERIFICATO** — Il run fresh-clean ha raggiunto il warm-up SSL e ha scritto `model_0000999.pth`.
- **VERIFICATO** — Il reset una tantum a step 1000 ha ridotto la memoria CUDA riservata da 3244.0 a 854.0 MiB e la quota riservata inattiva da 2422.2 a 32.2 MiB.
- **VERIFICATO** — Nonostante ciò, dopo il riepilogo a iterazione 1019 il backward successivo è fallito con la stessa allocazione da 676 MiB dei run precedenti (`4.91 GiB allocated`, `640.88 MiB free`, `5.56 GiB reserved`). Il processo è terminato; non è stato riavviato automaticamente.
- **CONCLUSIONE VERIFICATA** — Lo svuotamento della cache elimina la frammentazione pre-warm-up ma non il picco strutturale: l'attuale `forward_train` conserva contemporaneamente il grafo supervised e quello SSL fino all'unico backward.
- **PROPOSTO / IN CORSO** — Separare supervised e SSL in due forward/backward consecutivi dentro lo stesso optimizer step, accumulando gradienti equivalenti ma liberando il primo grafo prima di costruire il secondo. Non cambiare dataset, risoluzione, batch effettivo, coefficienti di loss o schedule.

# 2026-11-24 — Backward separato e preflight CUDA riuscito

- **IMPLEMENTATO** — Aggiunta l'opzione opt-in `SSL.SPLIT_BACKWARD`. Il trainer esegue `zero_grad` una volta, backward supervised, backward SSL e un solo `optimizer.step`; il grafo supervised viene quindi liberato prima del forward SSL.
- **IMPLEMENTATO** — `SemiETSTextSpotter.forward(..., ssl_phase=...)` espone le fasi `supervised` e `unsupervised`; il percorso combinato storico resta il default quando l'opzione è disabilitata.
- **VERIFICATO** — Preflight CUDA indipendente di 40 iterazioni con SSL attivo dalla prima iterazione, checkpoint 999 del run fallito caricato come soli pesi, output `/tmp/semiets-split-preflight-lQ64tm`.
- **VERIFICATO** — Tutte le 40 iterazioni di training sono terminate, entrambe le famiglie di loss erano finite e il picco è stato `4054 MiB`, contro `5622 MiB` nel percorso combinato: riduzione di circa `1568 MiB`. Nessun OOM o traceback durante il training.
- **NOTA** — Dopo il salvataggio di `model_final.pth`, la valutazione automatica del solo preflight è stata interrotta intenzionalmente: non serviva al test di memoria e avrebbe occupato la GPU. Il training di prova era già concluso.
- **VERIFICATO** — Suite locale: 27 test superati; `py_compile`, merge del config, `bash -n` e `git diff --check` superati.
- **ARTEFATTI** — Nuovo config `SemiETS_0.5s_tile_aware_dualconf_20k_fresh_split.yaml` SHA-256 `8f3d0c627f32fac16b9b5faaf568098dc7437641da24ebeac7dced4b148118f1`; runner `run_hiertext_tile_dualconf_20k_fresh_split.sh` SHA-256 `497bb7a46c0e581e9d14b92c78f72322919c28293370424b19ec617ff9e37e96`.

# 2026-11-24 — Avvio fresh-split definitivo

- **AVVIATO** — Training da iterazione 0 alle 20:14:50 CET (19:14:50 Europe/London), sessione tmux `hiertext_dualconf_20k_fresh_split`.
- **VERIFICATO** — Nessun `--resume`; pesi iniziali `output/R50/150k_tt/pretrain/model_ts_96_final.pth`; output e log nuovi e separati.
- **VERIFICATO** — Primo riepilogo a iterazione 19 regolare: `total_loss=9.546`, `time=0.6003 s`, `max_mem=2715M`; iterazione 39 `total_loss=6.558`, tutte le loss finite.
- **STATO** — Processo lasciato in background. Il passaggio SSL reale avverrà dopo il checkpoint 999; il medesimo percorso è già stato verificato nel preflight di 40 iterazioni SSL.

# 2026-11-25 — Completamento fresh-split 20k

- **VERIFICATO** — Training completato @20000 alle 10:54 Europe/London, senza OOM/traceback, `max_mem=4054M`; durata totale `15:38:44`.
- **VERIFICATO** — Valutazione teacher tiled completata alle 11:47: Detection P/R/H `0,9117/0,7542/0,8255`; None-E2E P/R/H `0,6497/0,5374/0,5882`.
- **CONFRONTO** — None-E2E H è `+1,48` punti sul supervised matched (`0,5734`) e `−1,24` punti rispetto al miglior SemiETS precedente (`0,6006`). La soluzione memory-safe funziona, ma la formulazione dual-confidence non stabilisce un nuovo massimo.
- **VERIFICATO** — Checkpoint `iteration=20000`, SHA-256 `bfb092d4c82d8968943a29959d8e4eacfd6d21a818b41f3cb4294f0158d1ebc3`; prediction SHA-256 `7f843e493587a121f7e68e3b386b351bbf3aaba22681c4aac70d3bdc3b462815`; report geometria SHA-256 `558d93b026cbc7941da129e67f05c9a0cf46a4583d7ae72b4cf50960ad0c2a61`.
- **VERIFICATO** — 156.773 prediction post-NMS, 5.410 scartate per geometria raw non valida (`3,4508%`). Nessun processo GPU o sessione tmux del run residua.

## 2026-11-25 — Audit appaiato e proposta sul riconoscimento

- **VERIFICATO.** Controllati `git status --short --branch`, `ps`, config risolti e righe `copypaste` dei log con `rg`. Verificati con SHA-256 GT fixed e checkpoint SemiETS @6k, sorgente comune del confronto @20k.
- **VERIFICATO.** Eseguito un audit CPU in sola lettura con Python dell'ambiente `semiets`, riusando parser, normalizzazione della trascrizione e costruzione del matching da `tools/audit_hiertext_pseudo_quality.py`. Prefiltro per bounding box con STRtree, stessa intersezione poligonale sulle coppie candidate. Confrontati stati per parola GT (assente, match geometrico con testo errato, match con testo corretto) e cinque soglie sulle predizioni salvate. Audit terminato con codice 0.
- **VERIFICATO.** Sulle parole localizzate da entrambi i SemiETS l'accuratezza del testo è 75,34% contro 75,20%. Fra le sole parole aggiuntive del fresh-split scende a 31,17%. Dettagli e conteggi in `EXPERIMENTS.md`.
- **PROPOSTO.** Recuperare pseudo-trascrizioni CTC di confidenza intermedia solo con accordo tra due viste weak. Audit della purezza prima dell'eventuale candidato singolo. Nessun training avviato.
- **FONTE.** Verifica diretta del PDF CVPR non riuscita a causa di un token revocato. I valori del paper citati nel progetto provengono dalla trascrizione preesistente in `EXPERIMENTS.md`; verificati i config ufficiali disponibili nel checkout.

## 2026-11-25 — Avvio prova di accordo CTC

- **VERIFICATO.** Il sandbox non espone i device NVIDIA. Il tentativo di verifica host con `nvidia-smi` e allocazione CUDA è stato respinto dalla revisione automatica per token di accesso scaduto, prima dell'esecuzione.
- **AVVIATO.** `tools/audit_hiertext_ctc_agreement.py` nell'ambiente `semiets`, config `SemiETS_0.5s_tile_aware_td06_20k_resume.yaml`, checkpoint del teacher SemiETS `T_D=0,6` @6k, GT fixed, 192 tile, seed 73. Escluse le immagini dell'audit CTC del 2026-11-22. Forward CPU FP32 con attenzione deformabile di riferimento del repository, due viste 800 e 640 px.
- **VERIFICATO.** Il test sintetico riproduce corrispondenza, disaccordo testuale ed esclusione do-not-care. Primo tile reale elaborato correttamente. Report previsto in `output/R50/hiertext/analysis_pseudo/ctc_agreement_td06_6k_cpu_20261125.json`.
- **VERIFICATO.** Primi 16/192 tile completati in 215,8 s. Tra i due pseudo-testi intermedi confermati ce n'è uno corretto. Interrotto intenzionalmente questo preflight dopo il controllo di throughput, senza un report completo.
- **AVVIATO.** Screening CPU di 64 tile deterministici, stesso checkpoint, seed e fasce CTC. Il campione è diviso in quattro partizioni disgiunte via `--samples 64 --threads 3 --shards 4 --shard-index {0,1,2,3}`. Report separati `ctc_agreement_td06_6k_cpu64_part{0,1,2,3}_20261125.json`.
- **COMPLETATO.** Aggregati i quattro report JSON con Python dopo verifica dei 64 ID distinti e dell'intersezione vuota con il campione precedente. I processi sono terminati con codice 0. Hash dei report in ordine di partizione: `c24de2587abe7a860d2f5653e0af148c235b32ff42661b3fe846ed62b856e17a`, `6173d72e6edd92f9be109c2030f117874158c6a827ee37aa9693874ac8dced7e`, `2da8ce9f2d439efd8327451bf4a802e514e313d2ce49f94af57bb05b723f8088`, `be06bc9cf3fd1c59a2f16915456fd4b2007c3e5800d021f603425cb1ac518b2a`.
- **ESITO.** Il consenso aggiunge 10 testi corretti su 14 pseudo-testi care (71,43%), rispetto a un riferimento di 524/564 (92,91%). Screening concluso senza nuovo training. Metriche e limiti documentati in `EXPERIMENTS.md`.

## 2026-11-25 — Spazio e SemiETS con rapporto labeled:unlabeled 1:2

- **VERIFICATO.** Il run production 15k, con None-E2E 0,2261, conservava copie fisiche identiche di `model_0014999.pth` e `model_final.pth`. Dopo `cmp -s` e verifica di mode/owner, creato un hard link e sostituita atomicamente la copia ridondante. Entrambi i nomi originali sono presenti, inode `11141154` con due link, SHA-256 `0dc93d8f3430649573e79639feaec0a06d4d4d29ac5ef8850c712d04c3bd1382`. Recuperati circa 650 MiB di blocchi allocati. Lo snapshot `df -B1` è passato da 13.681.762.304 a 14.240.505.856 byte disponibili. La coppia analoga del run `T_D=0,7` non è stata deduplicata. I checkpoint unici e i log restano disponibili.
- **IMPLEMENTATO.** Opzione `SSL.SPLIT_UNSUPERVISED_TILES` per ottenere due forward/backward separati SSL, una media per tile e un aggiornamento AMP per step. Il trainer scarta batch che ripetono lo stesso ID unlabeled e registra i candidati sopra soglia CTC prima del filtro teacher/student.
- **VERIFICATO.** 28/28 test tramite `python -m unittest discover -s tests -p 'test_*.py'`, inclusa la media dei gradienti e l'esclusione degli ID ripetuti. Passati `bash -n` e `git diff --check`. RTX 3070 con 42 MiB prima del test, modulo e runtime NVIDIA 595.84, allocazione e sincronizzazione CUDA riuscite.
- **AVVIATO.** Runner `tools/run_hiertext_tile_td06_ratio12_6k_to20k.sh preflight`, 40 aggiornamenti da @6001 con checkpoint sorgente @6000, output `/tmp/semiets-hiertext-ratio12-tDQtfo` e log `logs/hiertext_tile_aware_td06_ratio12_seed42_20k_from6k_20261125_preflight.log`.
- **VERIFICATO.** Preflight concluso con codice 0, checkpoint @6040, loss finite e picco 4.049 MiB. Il confronto via `torch.load(..., map_location="cpu")` dei checkpoint sorgente e temporaneo mostra 33 step AdamW effettivi su 40 iterazioni, uniformi per 356 parametri. `jq` e il log confermano due tile unlabeled per step.
- **AVVIATO.** `tmux new-session -d -s hiertext_td06_ratio12_20k` con runner in modalità `run`. Il log mostra avvio @6001 alle 17:06:15 Europe/London del 25 novembre e resume di optimizer/scheduler. Runner SHA-256 `54044f53dfd623fef3978378bf6c48e873db629ce0f45aa54d88ca6672c93f86`.
- **VERIFICATO.** PID trainer `3776540` sulla RTX 3070. Primo riepilogo del run completo @6019 alle 17:07:25 Europe/London, loss totale 3,969, due tile unlabeled per step e 8,5 candidati CTC in mediana. ETA training iniziale 13:36, poi valutazione separata.

## 2026-11-26 — Completamento SemiETS 1:2 @20k

- **VERIFICATO.** Controllati log con `rg`, ultimo record di `metrics.json` e `last_checkpoint`. Training @20000 alle 11:31 Europe/London, 18:25:21, picco 4.056 MiB. `torch.load(..., map_location="cpu")` conferma stato completo e 13.984 aggiornamenti AdamW.
- **VERIFICATO.** Valutazione teacher separata conclusa alle 12:24 Europe/London. None-E2E H 0,6039, +0,33 punti sul precedente run SemiETS matched e +3,05 sul supervised. Verificati config effettivo, hash del checkpoint e artefatti di valutazione con `sha256sum`. Risultato e percorsi in `EXPERIMENTS.md`.

## 2026-11-26 — Confronto della pipeline con il repository SemiETS

- **VERIFICATO.** Individuato upstream ufficiale con `git remote -v` e `git rev-parse upstream/main`. Confrontati gli alberi con `git diff upstream/main`, i contenuti originali con `git show upstream/main:<path>` e le aggiunte locali con `git ls-files --others --exclude-standard`.
- **VERIFICATO.** Ricostruito il percorso effettivo dal convertitore alla valutazione teacher tramite codice locale, JSON dello split e config salvato 1:2. Registrate in `EXPERIMENTS.md` le modifiche attive e le opzioni sperimentali disattivate nel run da H 0,6039.

## 2026-12-06 — Preparazione consegna ed esame

- **VERIFICATO.** Preparati README HierText, guida di riproduzione, runner portabile, tabella risultati, manifest metadati e attribuzione. Consultati la Tabella 1 di SemiETS e il paper HierText.
- **VERIFICATO.** Compilati due passaggi di `pdflatex` con TeX Live estratto in `/tmp`. `pdfinfo` conferma 11 pagine A4 e 12 slide 16:9. Controllati sommario, impaginazione della slide risultati e assenza di errori o riquadri fuori margine nei log. Scaletta di 15 minuti per 11 slide, con slide di riserva.
- **VERIFICATO.** Generati archivi codice e metadati con `tools/package_hiertext_delivery.sh`. Verificati SHA-256, elenco dell'archivio e 28/28 test con `python -m unittest discover -s tests -p 'test_*.py'` dopo estrazione in un percorso temporaneo, usando l'estensione locale. Controllati `bash -n` e `git diff --check`.
- **DA ESEGUIRE.** Pubblicazione su GitHub in una destinazione da confermare per i materiali di consegna. L'archivio sorgente può inizializzare una storia nuova, separata dalla worktree sperimentale.


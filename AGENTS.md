# SemiETS–HierText: istruzioni permanenti

## Ambito

Questo repository contiene esperimenti SemiETS su HierText con lo 0,5% dei dati etichettati (41 immagini su 8.281). La metrica primaria interna è `None-E2E H-mean` sul dataset registrato come `hiertext_test`; non è il punteggio del benchmark HierText ufficiale.

## Regole operative

- Prima di ogni intervento leggere `docs/semiets_hiertext/STATUS.md`, `EXPERIMENTS.md` e `CHANGELOG.md`, quindi controllare `git status --short --branch` e i processi attivi.
- Non avviare nuovi training salvo richiesta esplicita. Non riavviare automaticamente training interrotti.
- Non cancellare o sovrascrivere checkpoint, dataset, ground truth, log o modifiche non committate.
- Non modificare file usati da processi attivi.
- Non eseguire commit o push senza autorizzazione esplicita.
- Conservare separati risultati con GT storico e GT corretto. Registrare sempre percorso e SHA-256 del GT.
- Per confronti supervised/semi usare lo stesso checkpoint nominale, lo stesso ramo (`teacher` oppure `student`) e lo stesso protocollo. Il confronto principale richiesto è teacher-vs-teacher a iterazione 1999.
- Non attribuire causalità all'SSL sulla base di un singolo seed. Sul GT storico il delta teacher-vs-teacher a iterazione 1999 è `0.2383 - 0.2366 = 0.0017`, cioè +0,17 punti percentuali.
- Per le valutazioni usare `--eval-only`, `MODEL.WEIGHTS` esplicito, `SSL.INFERENCE_ON teacher`, output e log separati, e non usare `--resume`.
- L'utente ha autorizzato correzioni e rivalutazioni necessarie senza ulteriori richieste di approvazione. Continuano a valere i divieti su nuovi training, cancellazioni, sovrascritture, commit e push.
- La prima correzione del GT deve cambiare soltanto il trattamento do-not-care (`###`), mantenendo nomi, ordine, numero di righe e coordinate identici allo ZIP storico. Migliorie geometriche sono un protocollo separato.
- Il protocollo principale corretto usa `TEST.HIERTEXT_GT=.../gt_hiertext_fixed.zip`, `TEST.HIERTEXT_POLYGON_MODE=float` e `TEST.HIERTEXT_EVAL_LEXICON=False`; la metrica primaria è None-E2E, senza correzione lessicale.
- Il config `SemiETS_0.5s_recovered.yaml` e lo split unlabeled storico devono restare disponibili per riprodurre i run esistenti. Per un eventuale nuovo training corretto usare come base `SemiETS_0.5s_geometry_safe.yaml`, che usa un JSON unlabeled image-only e scarta le pseudo-boundary raw non valide.
- Non reintrodurre ground-truth bbox/Bézier nel ramo unlabeled: SemiETS usa pseudo-target del teacher. Il mapper deve supportare `annotations=[]` creando `Instances` vuote.
- `ResizeShortestEdgeWithRecord.matrix` deve rappresentare esattamente le dimensioni arrotondate applicate da `ResizeTransform`, incluso il cap `MAX_SIZE`; mantenere i test di regressione.
- `NUM_QUERIES=100` è un limite strutturale non risolto per HierText denso: in validation al massimo 125.842/177.313 istanze care possono avere una prediction in una singola inferenza full-image. Non aumentare le query o avviare tiling senza registrare compatibilità checkpoint e memoria.
- Aggiornare i documenti in `docs/semiets_hiertext/` dopo ogni attività significativa. Etichettare chiaramente `VERIFICATO`, `DA VERIFICARE`, `IPOTESI` e `PROPOSTO`.
- Prima di avviare CUDA verificare che la versione del modulo in `/proc/driver/nvidia/version` coincida con `libcuda`/NVML. Un aggiornamento NVIDIA parziale può lasciare il modulo kernel vecchio e bloccare le allocazioni senza traceback; non usare il runtime di sistema in mismatch. Il resume del 2026-11-20 usa temporaneamente `LD_LIBRARY_PATH=/tmp/nvidia-595.84-compat`, verificato con un test CUDA reale.

## File di riferimento

- Config di riproduzione storico: `configs/R_50/HierText/SemiETS/SemiETS_0.5s_recovered.yaml`.
- Config corretto per futuri esperimenti: `configs/R_50/HierText/SemiETS/SemiETS_0.5s_geometry_safe.yaml`.
- Unlabeled image-only: `datasets/hiertext/train_96voc_0.5_v2_unlabeled.json`.
- GT storico attivo: `datasets/evaluation/gt_hiertext.zip`.
- Backup storico verificato: `datasets/evaluation/gt_hiertext_legacy_20261030.zip`.
- GT corretto separato: `datasets/evaluation/gt_hiertext_fixed.zip`.
- Sorgente originale: `datasets/hiertext/validation.jsonl`.
- Preparazione/verifica sicura: `tools/fix_hiertext_gt_safe.py`.


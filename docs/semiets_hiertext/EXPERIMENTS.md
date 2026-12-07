# Esperimenti SemiETS–HierText

Tutte le metriche in questa tabella sono **storiche**, ottenute con SHA-256 GT `27d13ec3eda4cd4c5170c2fd5ccec16e4e05957ba1e305b248c43778e4d631c5`. Il dataset `hiertext_test` usa immagini HierText validation e un evaluator stile ICDAR/Total-Text; non è il benchmark HierText ufficiale.

| Run | Iterazione | Ramo | None-E2E P/R/H | Checkpoint / sorgente | Stato |
|---|---:|---|---|---|---|
| Supervised-only (`SSL.WARM_UP=20000`) | 999 | student | — / — / 0.2295 | `sup_0.5_ablation/model_0000999.pth` | VERIFICATO da log precedente; P/R da registrare |
| Supervised-only | 999 | teacher EMA | — / — / 0.2236 | `sup_0.5_ablation/model_0000999.pth` | VERIFICATO da log precedente; P/R da registrare |
| Supervised-only | 1999 | teacher EMA | 0.3659 / 0.1748 / 0.2366 | `sup_0.5_ablation/model_0001999.pth`; `logs/hiertext_sup_teacher_1999_eval.log` | VERIFICATO |
| SemiETS, `SSL.UNSUP_WEIGHT=2.0` | 999 | teacher EMA | 0.3685 / 0.1688 / 0.2315 | `semi_0.5s/recovered/model_0000999.pth`; training log | VERIFICATO |
| SemiETS, `SSL.UNSUP_WEIGHT=2.0` | 1999 | teacher EMA | 0.3588 / 0.1784 / 0.2383 | `semi_0.5s/recovered/model_0001999.pth`; training log | VERIFICATO |
| SemiETS, `SSL.UNSUP_WEIGHT=2.0` | 1999 | student | 0.2514 / 0.1199 / 0.1624 | `semi_0.5s/recovered/model_0001999.pth`; `logs/hiertext_semi_student_1999_eval.log` | VERIFICATO |
| SemiETS, `SSL.UNSUP_WEIGHT=2.0` | 2999 | teacher EMA | 0.4353 / 0.1397 / 0.2115 | `semi_0.5s/recovered/model_0002999.pth`; training log | VERIFICATO |
| SemiETS, `SSL.UNSUP_WEIGHT=0.5` | 999 | teacher EMA | 0.3779 / 0.1621 / 0.2268 | `unsup_0.5_3k/model_0000999.pth`; `logs/hiertext_unsup_0.5_3k.log` | VERIFICATO: config salvata usa teacher |
| SemiETS, `SSL.UNSUP_WEIGHT=0.5` | 1999 | teacher EMA | 0.3683 / 0.1732 / 0.2356 | `unsup_0.5_3k/model_0001999.pth`; stesso log | VERIFICATO |
| SemiETS, `SSL.UNSUP_WEIGHT=0.5` | 2999 | teacher EMA | 0.3553 / 0.1761 / 0.2355 | `unsup_0.5_3k/model_0002999.pth`; stesso log | VERIFICATO |

## Confronto primario storico

- Supervised-only teacher, iter 1999: H-mean `0.2366`.
- SemiETS 2.0 teacher, iter 1999: H-mean `0.2383`.
- Delta: `+0.0017`, cioè **+0,17 punti percentuali**.
- **INTERPRETAZIONE** — differenza piccola, singolo seed (`SEED=42` per il run 0.5 verificato; seed degli altri run da confermare nei config/log), nessuna evidenza di significatività o causalità SSL.

## Configurazioni verificate

- Principale: `configs/R_50/HierText/SemiETS/SemiETS_0.5s_recovered.yaml`.
- SemiETS 2.0: `WARM_UP=1500`, `STAGE_WARM_UP=6000`, `UNSUP_WEIGHT=2.0`, inference salvata `teacher`, `MAX_ITER=15000`.
- Supervised-only ablation: config salvata con `WARM_UP=20000`; la valutazione teacher a 1999 ha sovrascritto esplicitamente `SSL.INFERENCE_ON teacher` via CLI.
- SemiETS 0.5: CLI e config salvata verificano `UNSUP_WEIGHT=0.5`, `WARM_UP=1500`, `MAX_ITER=3000`, `SEED=42`, inference `teacher`.

## Identità degli artefatti per la rivalutazione primaria

| Artefatto | SHA-256 |
|---|---|
| Supervised checkpoint iter 1999 | `ddea04f9d58ee3c8d5fbba3b9c4a19d0ca620423eadd4ed622141c6378902699` |
| SemiETS 2.0 checkpoint iter 1999 | `b05dcb4e9ec85702cdf68b094e9c07752dba28add8ef9b491fdbf251510989a7` |
| Config salvata supervised | `d94e5d8f799d81cd2f259bf1fa8bea2a5ef27d46f561974c830f8de149a651d6` |
| Config salvata SemiETS 2.0 | `0e4382657aeabf1ecef4420a4e8f0b1b0bb3046b79b25137738dedd9d1d85255` |
| Config di riferimento corrente | `18583d72e05a194c23c01aee11f1676232c8000c88f2c36570d3e94949a74ab7` |

## Rivalutazione sul GT corretto

**VERIFICATO** — completata con GT fixed SHA-256 `590ea3831bc01997b50846eb848b4c9e8fda0e19413a4ba3e51feb51236ca327`, geometria `float`, ramo teacher e checkpoint nominale @1999 per entrambi i modelli.

| Modello | Prediction in ingresso | Conservate | None-E2E P/R/H | Stato |
|---|---:|---:|---|---|
| Supervised-only teacher @1999 | 131.563 | 108.905 | 0.360932 / 0.212709 / 0.267671 | VERIFICATO offline sul `text_results.json` storico preservato |
| SemiETS 2.0 teacher @1999 | 143.642 | 114.497 | 0.351668 / 0.217361 / 0.268665 | VERIFICATO; nuova inferenza + valutazione None offline |
| SemiETS geometry-safe teacher @1999 | 143.131 | 115.475 | 0.342830 / 0.213639 / 0.263238 | VERIFICATO; nuovo training seed 42 + valutazione separata |

Delta SemiETS − supervised: precision `−0.009265`, recall `+0.004653`, H `+0.000994`, cioè circa **+0,10 punti percentuali**. **INTERPRETAZIONE** — il margine è molto piccolo, riguarda un singolo seed e non autorizza una conclusione causale a favore dell'SSL.

La nuova inferenza SemiETS è stata avviata con `tools/train_semi.py --eval-only`, checkpoint esplicito, `SSL.INFERENCE_ON teacher`, GT e modalità geometrica espliciti, output separato e nessun `--resume`. L'inferenza sui 1.724 campioni è terminata in 3:53. Il vecchio `LEXICON_TYPE=1` ha poi avviato un matching lessicale non necessario e molto lento: è stato interrotto soltanto quel post-processing dopo il salvataggio completo delle prediction. `tools/evaluate_saved_hiertext.py` ha completato la metrica primaria None-E2E sul file preservato.

Il config recovered ora imposta anche `TEST.HIERTEXT_EVAL_LEXICON=False`. Il default globale resta `True` per compatibilità con i config storici; l'evaluator salta correttamente il secondo passaggio lessicale quando il flag è falso.

### Artefatti SemiETS teacher @1999, protocollo corretto

| Artefatto | SHA-256 |
|---|---|
| `inference/text_results.json` | `8690eaa9f8354c3e71fda74d031a30af80a44b28eba7af0a7985b990d72ed4a3` |
| `offline_none/det.zip` | `a64f8ce97c55388e6a4df536ffc3c2df20eb3884bea9af867dade6cbe3731177` |
| `offline_none/geometry_postprocess.json` | `1f186d3991bf61e3e0e5d251766ecb37654f00ad832e823ead86ff4442d040a8` |
| `offline_none/evaluation.json` | `e775cebaffd932569b00045355a61567f7632cb0d2181444f6481f1755c7f68a` |
| `logs/hiertext_semi_teacher_1999_fixed_float_eval.log` | `d51635038d4855ea196178485b064ad09537330c82ffaa65a53fc975acf7de69` |

Output: `output/R50/hiertext/analysis_fixed_float/semi_teacher_1999/`. Detection-only P/R/H SemiETS: `0.757252/0.468048/0.578520`. Geometrie: 29.145/143.642 scartate (20,29%) perché raw invalide; nessuna geometria è stata ricostruita o mutata.

## Audit geometrico delle prediction

- **VERIFICATO** — `output/R50/hiertext/analysis/sup_teacher_1999/inference/text_results.json` è disponibile e consente di riprodurre offline la fase di costruzione ZIP/evaluation.
- **VERIFICATO** — Il log `logs/hiertext_sup_teacher_1999_eval.log` contiene 31.107 rimozioni per poligono invalido nella singola valutazione supervised teacher @1999.
- **VERIFICATO** — Il formato raw è composto da 25 punti di un lato e 25 dell'altro lato invertiti nella chiusura del poligono.
- **VERIFICATO** — Su 131.563 detection: 22.658 invalidi raw float; 31.107 invalidi con il cast `int()` storico; 31.224 con nearest-integer rounding.
- **VERIFICATO** — Transizioni raw→`int()`: 98.183 validi→validi, 10.722 validi→invalidi, 2.273 invalidi→validi, 20.385 invalidi→invalidi.
- **VERIFICATO** — La riassegnazione dinamica dei due endpoint per continuità modifica solo 56 detection e non riduce il totale di 22.658 invalidi raw.
- **VERIFICATO** — Tutte le invalidità raw sono self-intersection; non sono presenti coordinate non finite, record con numero di punti diverso da 50 o geometrie vuote.
- **ARTEFATTO** — `docs/semiets_hiertext/PREDICTION_GEOMETRY_AUDIT_SUP_TEACHER_1999_20261110.json` (`7ff0f7f22d83bb5cd850ae17f439b4103ffb1bde72bff4d3458538aba35fdbf7`).

## Regressione evaluator refactorizzato

| Prediction | GT | Geometria | Detection conservate | None-E2E P/R/H | Stato |
|---|---|---|---:|---|---|
| supervised teacher @1999 salvata | legacy `27d13e…d631c5` | `legacy` (`int()` + drop) | 100.456 / 131.563 | 0.365911 / 0.174817 / 0.236598 | VERIFICATO; riproduce 0.2366 storico |
| supervised teacher @1999 salvata | fixed `590ea3…ca327` | `legacy` (`int()` + drop) | 100.456 / 131.563 | 0.378230 / 0.206313 / 0.266991 | VERIFICATO; cambia solo il GT |
| supervised teacher @1999 salvata | fixed `590ea3…ca327` | `float` (raw + drop) | 108.905 / 131.563 | 0.360932 / 0.212709 / 0.267671 | VERIFICATO; protocollo scelto |
| supervised teacher @1999 salvata | fixed `590ea3…ca327` | `bezier_float` | 128.612 / 131.563 | 0.320608 / 0.222037 / 0.262370 | VERIFICATO |
| SemiETS teacher @1999, nuova inferenza | fixed `590ea3…ca327` | `float` (raw + drop) | 114.497 / 143.642 | 0.351668 / 0.217361 / 0.268665 | VERIFICATO; confronto principale completo |

- Output: `output/R50/hiertext/analysis_offline/sup_teacher_1999_legacy_gt_legacy_geometry/`.
- `det.zip` SHA-256: `e88802f464047905dc95fc2517a7b608b9a236992ce243c8be835e3bf56fed86`.
- `geometry_postprocess.json` SHA-256: `d2af196a423b23d43b7cda3852c5093febe7ba01d9feb424a6776d0b877537da`.
- **NOTA** — La prima versione dello strumento ha serializzato anche il dettaglio ufficiale `per_sample` in `evaluation.json` (569.131.515 byte). Il file è stato conservato; lo strumento è stato corretto per non ripetere questa duplicazione nei run successivi.

### Protocollo proposto, artefatti supervised offline

- Output: `output/R50/hiertext/analysis_offline/sup_teacher_1999_fixed_gt_bezier_float/`.
- Conteggi: raw validi 108.905; riparati Bézier 19.707; scartati 2.951; conservati 128.612.
- None-E2E: P `0.3206078275`, R `0.2220367373`, H `0.2623695899`.
- Detection-only: P `0.7181957361`, R `0.4973859785`, H `0.5877358711`.
- `det.zip` SHA-256: `708694e6a57a606dc9707d33f435ece820cce1b01400db4a9669571cf7182b18`.
- `geometry_postprocess.json` SHA-256: `39b8a3358a843ddec7df0d54b15f0d2ccc884014b04f53d7ca8f11c101ffaa50`.
- `evaluation.json` SHA-256: `14db276394b663bd7768eb7a5160c1c9826b417a44204a5f8fd41cb5907fe5bd`.
- **INTERPRETAZIONE** — rispetto al legacy storico H aumenta di 0,025771 (+2,58 pp), ma l'ablation mostra che il GT fixed da solo arriva a H 0,266991. A GT fixed costante la proiezione Bézier riduce H di 0,004621: non è selezionata automaticamente come protocollo principale.

### Ablation isolata del GT fixed

- È stato riusato byte-per-byte il `det.zip` legacy SHA-256 `e88802f464047905dc95fc2517a7b608b9a236992ce243c8be835e3bf56fed86`.
- Output report: `output/R50/hiertext/analysis_offline/sup_teacher_1999_fixed_gt_legacy_geometry/evaluation.json`.
- None-E2E: P `0.3782297170`, R `0.2063131299`, H `0.2669907164`.
- Detection-only: P `0.8070286086`, R `0.4402102497`, H `0.5696779938`.
- **INTERPRETAZIONE VERIFICATA** — la sola correzione do-not-care aumenta H di `0.030393` (+3,04 pp) rispetto al GT storico. `bezier_float`, a GT fixed costante, scambia precision per recall ma riduce H di `0.004621`.

### Selezione della policy geometrica sul GT fixed

- `legacy`: P/R/H `0.378230/0.206313/0.266991`, 100.456 detection.
- `float`: P/R/H `0.360932/0.212709/0.267671`, 108.905 detection.
- `bezier_float`: P/R/H `0.320608/0.222037/0.262370`, 128.612 detection.
- **DECISIONE** — usare `float` per il confronto principale. Rispetto al legacy: precision −0,017297, recall +0,006395, H +0,000680 (+0,07 pp). Rispetto a Bézier: H +0,005301 (+0,53 pp).
- Output `float`: `output/R50/hiertext/analysis_offline/sup_teacher_1999_fixed_gt_float_geometry/`.
- `det.zip` SHA-256: `cf3b4227f5d296f212326b8e1c555c077d1cf5ac4ddb817d9d83f0ea7a986759`.

## Audit di integrazione e configurazione geometry-safe (nessun training)

**VERIFICATO, 2026-11-12** — questa attività non è un nuovo esperimento e non produce metriche confrontabili. Ha verificato la formulazione dei dati e preparato un config separato per un futuro run.

| Controllo | Risultato |
|---|---|
| Boundary labeled ricostruite dal loader | 4.082/4.082 valide |
| Fit labeled raw→Bézier | IoU mediana 0,9999999; 25 sotto 0,5; 4 fallback bbox |
| Boundary validation care | 177.313/177.313 valide |
| Fit validation raw→Bézier | IoU mediana 0,9999999; 769 sotto 0,5; 312 fallback bbox |
| Capacità labeled con 100 query | 2.951/4.082 match massimi per presentazione; 12/41 immagini dense |
| Capacità validation con 100 query | 125.842/177.313 prediction massime; 607/1.724 immagini dense |
| Target CTC non rappresentabili in 25 passi | 3 labeled; 179 validation |
| Trascrizioni parzialmente filtrate da ASCII-95 | 116 labeled; 3.287 validation care |
| Quadtree oracle, soglia 90, profondità 4 | labeled: 113 foglie, max 89; validation: 4.682 foglie / 5.668 nodi, max 90 |

Nuovo config: `configs/R_50/HierText/SemiETS/SemiETS_0.5s_geometry_safe.yaml`, SHA-256 `b65f0a57f2ac2fac2512ba21858a99198baffd2c867e24157fd92569bf474f08`. Eredita il protocollo recovered, usa `hiertext_train_0.5_v2_unlabel` e abilita `SSL.FILTER_INVALID_PSEUDO_GEOMETRY=True`. Mantiene intenzionalmente 100 query: il problema di densità non è nascosto e deve essere risolto con tiling o con un'espansione checkpoint-aware da validare in memoria.

Nuovo dataset image-only: `datasets/hiertext/train_96voc_0.5_v2_unlabeled.json`, SHA-256 `1dd15179750964cf2a492104e32c2b2fcd83477739baf80ef92378e62b709126`; 8.240 immagini, zero annotazioni. Lo storico `train_96voc_0.5_unlabeled.json` resta intatto, SHA-256 `593cd6247cb63bda4f06cd3dada79e679fa77ee037b3bbfec6e16a41c406dde6`.

**DA VERIFICARE SPERIMENTALMENTE:** l'effetto di matrice resize corretta, pseudo-filter e dati unlabeled image-only richiede un nuovo training controllato; non dedurre un miglioramento dalle sole correzioni statiche.

## Valutazione diretta geometry-safe con checkpoint storico (2026-11-13)

**VERIFICATO — test di non-regressione, non nuovo training.** È stato valutato il checkpoint teacher SemiETS @1999 disponibile con il config geometry-safe e con il protocollo corretto HierText.

| Campo | Valore |
|---|---|
| Config | `configs/R_50/HierText/SemiETS/SemiETS_0.5s_geometry_safe.yaml` |
| Config SHA-256 | `b65f0a57f2ac2fac2512ba21858a99198baffd2c867e24157fd92569bf474f08` |
| Checkpoint | `output/R50/hiertext/Finetune/semi_0.5s/recovered/model_0001999.pth` |
| Checkpoint SHA-256 | `b05dcb4e9ec85702cdf68b094e9c07752dba28add8ef9b491fdbf251510989a7` |
| Ramo | teacher |
| GT / SHA-256 | `gt_hiertext_fixed.zip` / `590ea3831bc01997b50846eb848b4c9e8fda0e19413a4ba3e51feb51236ca327` |
| Geometria / lessico | `float` / disabilitato |
| None-E2E P/R/H | `0.3516675031 / 0.2173613892 / 0.2686645196` |
| Detection-only P/R/H | `0.7572516994 / 0.4680480281 / 0.5785199437` |
| Prediction | 143.642 input; 114.497 valide; 29.145 scartate |
| Prediction SHA-256 | `8690eaa9f8354c3e71fda74d031a30af80a44b28eba7af0a7985b990d72ed4a3` |
| Output | `output/R50/hiertext/analysis_geometry_safe/semi_teacher_1999_20261113/` |
| Log SHA-256 | `ffcd06999a6e9d5e9ade710b28cb2059e59eabca49d3aa67f65a86fd2c9be346` |

La prediction è byte-per-byte identica all'inferenza precedente dello stesso checkpoint (`8690eaa9…d4a3`); di conseguenza la metrica è invariata. **INTERPRETAZIONE:** il test conferma l'assenza di regressioni nel percorso di inferenza, ma non misura l'efficacia delle correzioni di training. Matrice resize, unlabeled image-only e filtro delle pseudo-boundary modificano la formazione di nuovi pesi; non possono migliorare un checkpoint già addestrato.

## Ablation geometry-safe @1999 (2026-11-13, completata)

**OBIETTIVO:** addestrare da zero fino allo stesso checkpoint nominale @1999 e misurare se la procedura corretta migliora None-E2E rispetto a SemiETS storico (`0.2686645196`) e supervised (`0.2676706564`) sul protocollo fixed + float.

| Campo | Valore verificato |
|---|---|
| Config | `configs/R_50/HierText/SemiETS/SemiETS_0.5s_geometry_safe_2k.yaml` |
| Pretrain | `output/R50/150k_tt/pretrain/model_ts_96_final.pth` |
| Seed | 42 |
| Dati labeled | `hiertext_train_0.5_label`, 41 immagini |
| Dati unlabeled | `hiertext_train_0.5_v2_unlabel`, 8.240 immagini, zero GT |
| Modifiche rispetto allo storico | resize matrix corretta; filtro pseudo-geometrie; unlabeled image-only |
| Iterazioni | 2.001; confronto su `model_0001999.pth` dopo 2.000 update |
| Valutazione | teacher, GT fixed, `float`, None-E2E senza lessico |
| Output training | `output/R50/hiertext/Finetune/semi_0.5s/geometry_safe_seed42_2k_20261113/` |

**STATO:** COMPLETATO. Avvio da iterazione 0 senza `--resume`; 10/10 test preflight passati. Caricate 41 immagini labeled (4.082 istanze) e 8.240 immagini unlabeled image-only. Picco memoria 5.953 MiB; nessun NaN, traceback, OOM o errore nei log.

### Risultati teacher @1999

| Metrica | SemiETS storico | Geometry-safe | Delta geometry-safe − storico |
|---|---:|---:|---:|
| None-E2E precision | 0.3516675031 | 0.3428299923 | −0.0088375108 |
| None-E2E recall | 0.2173613892 | 0.2136391579 | −0.0037222313 |
| None-E2E H-mean | 0.2686645196 | 0.2632379920 | −0.0054265276 |
| Detection-only H-mean | 0.5785199437 | 0.5781493218 | −0.0003706219 |
| Boundary invalide | 29.145 / 143.642 (20,29%) | 27.656 / 143.131 (19,32%) | −1.489; −0,968 pp |
| Boundary raw valide | 114.497 | 115.475 | +978 |

**CONCLUSIONE VERIFICATA:** la procedura combinata migliora la validità dei poligoni, ma non migliora la metrica primaria; H diminuisce di **0,543 punti percentuali** rispetto al SemiETS storico e di 0,443 punti rispetto al supervised corretto. È un singolo seed e un bundle di tre cambiamenti; non fornisce causalità per ciascun fix.

**IPOTESI SUPPORTATA:** `FILTER_INVALID_PSEUDO_GEOMETRY` applica il selector anche a score, label, control-point e testo, eliminando quindi l'intera pseudo-istanza. La pulizia geometrica può ridurre anche la quantità di supervisione di riconoscimento. Il prossimo design da valutare dovrebbe conservare classe/testo e mascherare solo le loss geometriche per le boundary invalide.

### Artefatti geometry-safe @1999

| Artefatto | SHA-256 |
|---|---|
| Config sorgente 2k | `6eb8f7e2cc4d8156e320af78da8ba12334c58156bddf9e63acf5407835c2eeb8` |
| Config runtime | `46199682807d2cea5ed4e04bfd3b8edaecee30f437398f3a7230ac4dd98cd6bb` |
| Checkpoint `model_0001999.pth` | `713460ad8e6e614612a10315083aa8a7289e8656d3269a9c3f258346982aa27a` |
| Prediction `text_results.json` | `f98dc38f5f46e94bfe1e8b5da1ad9fd8d6048190007b8c28ba71734a5f8dd4e3` |
| `geometry_postprocess.json` | `a81d6b298d456cfa72bfcd712bae16f23215f5ccc56ef3764718129d6eaf0362` |
| `det.zip` | `67f1a8f106ace52505a28e930f97fe06887622617d4c9d29e0c22546089860f1` |
| `evaluation.json` | `d778ed3ca289b426f8d02af9046079e95befe2afc0d570e24b532727ab534af9` |
| Training log | `69b6429e5068a4d9778f06fc1043108c7f3e11c301ec8c156928f33674b52640` |
| Direct eval log | `c87ebd0a2b2a959063211bbd496faada476930a92a67ee141889ce314224c443` |

Output evaluation: `output/R50/hiertext/analysis_geometry_safe/geometry_safe_seed42_teacher_1999_20261113/`. La valutazione automatica del `model_final.pth` dopo un update aggiuntivo ha dato H arrotondato `0.2632`, coerente ma non usata per il confronto principale.

## Formulazione HierText production con boundary loss mascherata (2026-11-13)

**OBIETTIVO:** ottenere un singolo run SemiETS completo su HierText, non una serie di ablation. Il run diagnostico @1999 ha eliminato intere pseudo-istanze e ha avuto soltanto 500 aggiornamenti SSL dopo il warm-up; non è considerato una prova della formulazione finale.

| Campo | Valore verificato |
|---|---|
| Config | `configs/R_50/HierText/SemiETS/SemiETS_0.5s_hiertext_production.yaml` |
| Config SHA-256 | `5dfc1b297c50bef719eaa75c2c073801145a993fc316b11347d5743701b825a5` |
| Pretrain | `output/R50/150k_tt/pretrain/model_ts_96_final.pth` (`74f02dc2…c691883`) |
| Seed / iterazioni | 42 / 15.000 |
| Dati | 41 labeled + 8.240 unlabeled image-only (`1dd15179…709126`) |
| Pseudo-label | classe, testo e centrolinea conservati; loss boundary mascherata se raw invalida |
| Matching | boundary-independent (`USE_DYNAMIC_K=False`) |
| GT valutazione | `gt_hiertext_fixed.zip` (`590ea383…ca327`), float, None-E2E senza lessico |
| Output | `output/R50/hiertext/Finetune/semi_0.5s/hiertext_production_seed42_15k_20261113/` |

**VERIFICATO PRE-AVVIO:** 11/11 test passati, inclusi loss e gradiente nulli per boundary pseudo invalide e supervisione boundary invariata per target labeled; merge config e `git diff --check` passati. RTX 3070 host disponibile e libera.

**COMPLETATO DOPO RESUME:** avviato alle 18:37 del 2026-11-13 da iterazione 0, senza `--resume`. Dataset runtime confermati: 41 immagini/4.082 istanze labeled e 8.240 immagini/zero annotazioni unlabeled. Il primo processo si è fermato dopo iterazione 5.339 il 2026-11-14 senza errore applicativo; il 2026-11-16 il run è ripartito da `model_0004999.pth` con optimizer e scheduler. Ha raggiunto iterazione 14.999 e terminato con exit code `0` alle 21:57 del 2026-11-17 (Europe/London). Sono presenti tutti i checkpoint periodici @999–@14999 e `model_final.pth`; `last_checkpoint` indica il finale. `model_0014999.pth` e `model_final.pth` sono identici, contengono `iteration=14999` e hanno SHA-256 `0dc93d8f3430649573e79639feaec0a06d4d4d29ac5ef8850c712d04c3bd1382`. Le loss finali supervised e unsupervised sono finite; i soli `std: nan` nel log sono statistiche diagnostiche su gruppi con una singola istanza, non loss NaN. Picco memoria finale 6.093 MiB. Log originario `logs/hiertext_production_seed42_15k_train_20261113.log`; log resume `logs/hiertext_production_seed42_15k_resume_20261116.log`.

**VALUTAZIONE AUTOMATICA FINALE:** teacher, GT `gt_hiertext_fixed.zip` (`590ea383…ca327`), poligoni `float`, lessico disabilitato. Detection-only P/R/H `0.6646/0.4491/0.5360`; None-E2E P/R/H `0.2803/0.1894/0.2261`. Geometrie: 143.921 input, 124.412 valide e 19.509 scartate (`13,56%`). `text_results.json` SHA-256 `a8d3b879611f7ef05de9caa7bc59e0505bb1a438d72a95a681ef797312a0278e`; `geometry_postprocess.json` SHA-256 `d8311c28121ceb324bfd974c72b195f759cbe218ec9863d906286343daec9e95`. **CONCLUSIONE:** la validità geometrica migliora di 6,73 punti percentuali rispetto al SemiETS storico @1999, ma None-E2E H peggiora di circa 4,26 punti. Questo risultato automatico va confermato con la valutazione formale `--eval-only` esplicita in output separato prima di usarlo come confronto definitivo.

### Analisi delle dinamiche di training production

Valori selezionati da `metrics.json`; le loss `unsup.*` riportate dal trainer includono già i pesi di task e `UNSUP_WEIGHT=2.0`.

| Iterazione | sup text | sup ctrl | sup bd | unsup text | unsup ctrl | unsup bd | total loss |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.519 | 0,6937 | 0,1805 | 0,2056 | 1,4999 | 1,1519 | 1,1033 | 35,48 |
| 1.999 | 0,8051 | 0,1819 | 0,1894 | 1,1815 | 1,3574 | 1,1714 | 34,40 |
| 2.999 | 0,6346 | 0,1581 | 0,1694 | 1,4955 | 0,9312 | 1,0631 | 32,43 |
| 4.999 | 0,4400 | 0,1602 | 0,1659 | 1,4544 | 1,1467 | 0,9937 | 28,01 |
| 5.999 | 0,5379 | 0,2363 | 0,2625 | 1,3018 | 0,8295 | 0,7631 | 32,46 |
| 6.019 | 0,6125 | 0,2260 | 0,2313 | 0,3230 | 2,0828 | 0,9510 | 34,99 |
| 6.999 | 0,7469 | 0,1122 | 0,1231 | 0,7429 | 2,9092 | 1,3125 | 44,42 |
| 7.999 | 0,4617 | 0,1425 | 0,1505 | 0,8781 | 3,9043 | 2,9220 | 58,59 |
| 9.999 | 0,3059 | 0,0969 | 0,1050 | 0,8059 | 3,5191 | 2,4122 | 61,57 |
| 10.999 | 0,3068 | 0,1233 | 0,1316 | 0,4860 | 5,0887 | 4,7229 | 71,73 |
| 14.999 | 0,2915 | 0,1009 | 0,1130 | 0,4198 | 2,6114 | 2,1954 | 58,68 |

**VERIFICATO:** lo student continua a ridurre le loss geometriche supervised mentre le loss geometriche pseudo crescono nettamente dopo la transizione @6000. Questo esclude una divergenza globale dell'ottimizzatore e localizza lo sbilanciamento nel ramo SSL/adaptive.

**CONFRONTO STORICO A UNA SOLA VARIABILE:** i config salvati `recovered` e `unsup_0.5_3k` differiscono, per gli iperparametri di training fino a @2999, soltanto per `UNSUP_WEIGHT` (2,0 contro 0,5; oltre a output e durata massima). A @2999 il peso 0,5 mantiene H `0,2355`, contro `0,2115` del peso 2,0. È l'evidenza più forte disponibile che il ramo pseudo sia sovrappesato; non è stato avviato alcun nuovo run per ottenerla.

**CORREZIONE DI INTERPRETAZIONE:** il paper definisce due soglie contemporanee, (T_D) per la detection e (T_R) per l'affidabilità recognition. I campi mal denominati `INITIAL` e `FINAL` corrispondono a queste due soglie, non a uno schedule temporale. Il codice che usa sempre 0,35 per il coarse detection filter e 0,65 come `rec_threshold` è quindi coerente con la struttura del paper; sono errati i commenti del config recovered che descrivono `STAGE_WARM_UP` come transizione tra soglie. `STAGE_WARM_UP` sceglie O2M/O2O e, dopo @6000, abilita `texts_adaptive_sci`, `ctrl_points_adaptive_crc` e `bd_points_adaptive_crc` con hard-mining `1 + 20 × distanza`. Le soglie HierText restano più permissive del config Total-Text ufficiale (`0,4/0,7`) e vanno ricalibrate, ma non costituiscono il bug di schedule precedentemente ipotizzato.

**VINCOLO DI DENSITÀ VERIFICATO:** sul train unlabeled storico annotato, 2.893/8.240 immagini hanno più di 100 parole e il limite strutturale lascia fuori al massimo teorico 251.954/854.028 istanze. Poiché il focal classification loss inizializza le query non abbinate come no-object, l'assenza di una parola dai pseudo-target non è neutra per lo student.

### Valutazione production teacher @1999 (completata 2026-11-18)

- **STATO:** completata senza errori alle 02:06 Europe/London; durata end-to-end circa 12:36, inferenza 3:51,65.
- **CHECKPOINT:** `output/R50/hiertext/Finetune/semi_0.5s/hiertext_production_seed42_15k_20261113/model_0001999.pth`.
- **PROTOCOLLO:** `--eval-only`, teacher, nessun `--resume`, GT `gt_hiertext_fixed.zip`, polygon mode `float`, lessico disabilitato.
- **OUTPUT:** `output/R50/hiertext/analysis_fixed_float/production_teacher_1999_20261118/`; log `logs/hiertext_production_teacher_1999_eval_20261118.log`.
- **VERIFICA AVVIO:** config effettivo salvato, checkpoint caricato alle 01:54:06 e dataset mapper di inferenza inizializzato. PyTorch vede e alloca correttamente su NVIDIA GeForce RTX 3070 nonostante il mismatch NVML di `nvidia-smi`.
- **RISULTATO:** Detection-only P/R/H `0,7686 / 0,4627 / 0,5776`; None-E2E P/R/H `0,3524 / 0,2121 / 0,2648`.
- **GEOMETRIA:** 144.321 prediction, 111.347 raw valide e 32.974 invalide/scartate (`22,85%`).
- **HASH:** checkpoint `555ecf2debc1b19ce0d3c64976385397c8d029e629a2e5bf732953bc4b82a970`; prediction `f512f61bd566cdcee7d81439b752fc342fca897c7b98d2243dbaa4ba8369ae90`; report geometria `e40c03bbfce2487cc1c9a12f57aeee7a4ab893407fd5e5c9e7da06b12d3c99f2`.

| Confronto None-E2E H | H | Delta production @1999 |
|---|---:|---:|
| Supervised teacher @1999, fixed+float | 0,267671 | −0,002871 (−0,287 punti %) |
| SemiETS storico teacher @1999, fixed+float | 0,268665 | −0,003865 (−0,386 punti %) |
| Production teacher @1999 | 0,2648 | riferimento |
| Production teacher @14999 | 0,2261 | +0,0387 (+3,87 punti %) |

**CONCLUSIONE:** selezionare @1999 recupera quasi tutta la regressione del checkpoint finale, confermando che il lungo tratto SSL successivo è dannoso, ma non produce un vantaggio sul supervised. Rispetto al SemiETS storico, la precisione E2E è simile (`0,3524` contro `0,3517`) mentre il recall è inferiore (`0,2121` contro `0,2174`): il deficit residuo è soprattutto di copertura/recall.

### Confronto di applicabilità con i dataset del paper

| Split unlabeled 0,5% | Immagini | Istanze | Media/img | Massimo | Istanze oltre 100 query |
|---|---:|---:|---:|---:|---:|
| Total-Text | 1.249 | 9.651 | 7,73 | 103 | 3 |
| ICDAR 2015 | 995 | 4.431 | 4,45 | 46 | 0 |
| CTW1500 | 995 | 6.965 | 7,00 | 66 | 0 |
| HierText | 8.240 | 854.028 | 103,68 | 1.495 | 251.954 |

**VERIFICATO:** il paper sperimenta sui primi tre dataset, non su HierText. Con 100 query, i dataset originali sono praticamente interamente rappresentabili; su HierText il tetto teorico full-image è soltanto `70,50%`. Questa è la principale differenza strutturale e spiega perché il guadagno del paper, trainato anche dal recall, non si trasferisce automaticamente.

**REGIME DI OTTIMIZZAZIONE:** Total-Text 0,5% usa batch 12, `SOURCE_RATIO=(1,2)`, LR `1e-5`, 20k iterazioni, O2O stage @10k e nessun decay effettivo; HierText production usa batch 2, `(1,1)`, LR `5e-5`, 15k, stage @6k e decay @10k. I valori del paper ωu=2 e λ=20 sono rimasti invariati nonostante la diversa cardinalità e qualità dei pseudo-target. I run esistenti mostrano che su HierText peso 2,0 regredisce mentre 0,5 resta stabile fino a @2999.

### Specifica proposta del prossimo run (non ancora implementata)

**OBIETTIVO:** un'unica formulazione HierText tile-aware, non una griglia di ablation.

1. Audit read-only della densità per tile su labeled/validation; scegliere una dimensione/overlap globale con p99 sotto 80–90 istanze.
2. Mapper weak/strong sincronizzato sullo stesso tile; parole/pseudo-label tagliate dal bordo interno ignorate.
3. Inferenza tiled con riporto coordinate e deduplicazione, applicata sia al supervised sia a SemiETS.
4. Classification pseudo con no-object non abbinato downweighted; supervised invariato.
5. `bd_valid` applicato a boundary loss e SCI polygon-aware; fallback centerline/neutro per poligoni invalidi; normalizzazione sul totale dei match.
6. (T_D=0,4), (T_R=0,7), ramp `UNSUP_WEIGHT` 0→0,5, adaptive stage ritardato e hard-mining capped.
7. Test unitari di tile mapping, trasformazioni, bordo, merge/NMS, loss e memoria; poi un solo training con checkpoint selection teacher.

**CRITERIO:** None-E2E H teacher superiore al supervised tiled sullo stesso fixed GT, polygon float e lessico off. Il target realistico è un delta positivo più piccolo di Total-Text, non la replica del +8,7 pubblicato su un dataset diverso.

### Run integrato tile-aware (2026-11-18, preflight)

| Campo | Valore verificato/proposto |
|---|---|
| Config | `configs/R_50/HierText/SemiETS/SemiETS_0.5s_tile_aware.yaml` |
| Output separato | `output/R50/hiertext/Finetune/semi_0.5s/tile_aware_seed42_6k_20261118` |
| Tile train/test | `448×448`; test overlap `0,25`; margine interno `8 px` |
| Input rete | train 640–800; test 800×800 per tile |
| SSL | warm-up 1.000; ramp 0→0,5 in 1.000; T_D/T_R `0,4/0,7`; stage @5.000 |
| Robustezza pseudo | no-object unmatched `0,1`; hard-mining cap `4×`; `bd_valid` in boundary e SCI |
| Iterazioni | 6.001; checkpoint ogni 1.000; valutazione finale automatica |
| Valutazione | teacher, tiled+merge, GT fixed SHA-256 `590ea3…ca327`, float, None-E2E senza lessico |
| Preflight | 19/19 unit test dopo il fix empty-tile; mapping reale; config merge; `py_compile`; diff-check; un update GPU SSL riuscito, picco 4.599 MiB |

**STATO:** primo tratto terminato prematuramente a @4500, prima della transizione adaptive e prima della valutazione finale. Le metriche sono registrate fino a @4499 e restano finite; picco `5.816 MiB`. Non è disponibile alcun risultato None-E2E. Il run resta il singolo candidato integrato richiesto, non una serie di ablation.

**ARTEFATTI PREFLIGHT:** `/tmp/semiets_tile_preflight_20261118/model_final.pth` (327 MiB), `metrics.json` e `config.yaml`. L'update è terminato correttamente; la sola valutazione automatica successiva è stata interrotta intenzionalmente per liberare la GPU.

**ERRORE E RIPRESA:** a @4500 un crop labeled vuoto era privo di `beziers`. Otto annotazioni labeled superano l'area utile 432×432 del tile e potevano essere selezionate come ancora. Il selettore ora usa soltanto box contenibili e gli `Instances` vuoti mantengono tutti i campi richiesti. Checkpoint durevole @3999: SHA-256 `bb95b170…4514`, `iteration=3999`, optimizer/scheduler presenti. La ripresa deve ricalcolare @4000–4499.

**RIPRESA VERIFICATA:** avviata alle `15:19 Europe/London` del 2026-11-19 con `--resume`; caricati checkpoint, optimizer e scheduler @3999. Il riepilogo @4019 contiene loss supervised/unsupervised finite, `4,0032 s/iter`, memoria massima `5.730 MiB` ed ETA training `1:46:22`. Log separato: `logs/hiertext_tile_aware_seed42_6k_resume_20261119.log`.

**PROGRESSO:** alle `15:53 Europe/London` raggiunta @4539 senza ricorrenza dell'errore empty-tile. Loss finite, picco `5.834 MiB`, ETA training `1:15:39`; la valutazione tiled non è ancora iniziata e non esiste ancora una metrica finale.

**ANALISI INTERMEDIA, NON METRICA:** @4000–4539 mediane `total_loss=13,754`, supervised ctrl/bd `0,107/0,129`, pseudo ctrl/bd pesate `0,309/0,281`. Il production full-image nella stessa finestra aveva `28,302`, `0,233/0,244` e `0,779/0,705`. Questo conferma un obiettivo effettivo meno dominato dal ramo pseudo e una geometria supervised più facile sui tile; non misura la qualità dei pseudo-target, perché cambiano peso SSL e distribuzione dei crop. Nessuna conclusione sull'H-mean prima della valutazione e della transizione adaptive @5000.

**STATO AGGIORNATO — HANG DOPO @4539:** il processo di resume è ancora presente nella sessione `semiets_hiertext_tile_6k_resume`, ma log e metriche sono fermi al riepilogo @4539 dalle 15:53 Europe/London del 2026-11-19. Al controllo dopo oltre otto ore, i PID main/worker erano sleeping e praticamente senza attività CPU; il main risultava in attesa `poll_schedule_timeout` con file descriptor NVIDIA aperti. Non sono stati prodotti @4999, `model_final.pth` o output di valutazione. Il solo checkpoint durevole resta @3999 (`bb95b170…4514`). **RISULTATO: non disponibile; training non completato.** La causa CUDA/driver è soltanto un'ipotesi finché non viene ottenuta una traccia o una riproduzione.

**CAUSA E SECONDA RIPRESA VERIFICATE (2026-11-20):** il sistema aveva modulo NVIDIA kernel `595.84` e `libcuda`/NVML `595.99.02`, aggiornate da un'installazione Steam/NVIDIA esterna rimasta sospesa. Il runtime di sistema blocca una prima `torch.ones(..., device='cuda')`; le librerie 595.84 estratte localmente completano lo stesso test e una moltiplicazione CUDA. Il run è stato quindi ripreso di nuovo da @3999 con `LD_LIBRARY_PATH=/tmp/nvidia-595.84-compat`, sessione `semiets_hiertext_tile_6k_resume2` e log `logs/hiertext_tile_aware_seed42_6k_resume2_20261120.log`. @4019 è stato raggiunto con loss finite e `metrics.json` aggiornato. Archivio sorgente ufficiale: `/tmp/nvidia-graphics-drivers-595_595.84.orig-amd64.tar.gz`, SHA-256 `ac1187deec9c8ca300adfcd91a72094af6656c2d5b77791b2cc27eea80d5ad72`. **RISULTATO FINALE: ancora da produrre.**

### Risultato finale SemiETS tile-aware @6000

| Campo | Valore verificato |
|---|---|
| Checkpoint | `model_final.pth`, `iteration=6000`, modello/optimizer/scheduler |
| Ramo | teacher |
| Valutazione | tiled 448, overlap 0,25, NMS IoU 0,5 |
| GT | fixed, SHA-256 `590ea383…ca327` |
| Polygon/lessico | float / off |
| Detection-only P/R/H | `0,9062 / 0,7521 / 0,8220` |
| None-E2E P/R/H | `0,6381 / 0,5296 / 0,5788` |
| Merge | 295.761 prediction → 165.518 dopo NMS |
| Geometrie | 152.961 valide; 12.557 invalide (`7,5865%`) |

**COMPLETAMENTO:** training @6000 terminato alle 01:59:49 Europe/London del 2026-11-20; valutazione automatica completata alle 02:54:50. Nessun processo training/eval residuo e nessun errore fatale nel log.

**CHECKPOINT/HASH:** @5999 SHA-256 `ae7ff68fdabd1d985b2a537936f9fa8cd4a3aa91adc6a4ad95e887e330324cc2`; finale @6000 `20a7d7f43614d6dce08fe820b9ac2fbe2be60b435d1a2deae7846da3760d8251`. `text_results.json` `0f024b8e87aeba94e10d9a7944869b4d70fe09970f0a5cd3028ad29935700e6f`; `geometry_postprocess.json` `9a52c3f228af8255a0fc43d5ed5ef106f641be0f171bdc294d378b4562b134ef`; log resume2 `2dc6f7e386e85778dfa0b2ec9af29f5f22edd442e403ca7ad8d408cdcd6ff1ce`.

**CONFRONTO STORICO, ORA SUPERATO DAL CONTROLLO OMOGENEO:** rispetto al supervised storico full-image @1999, None-E2E H cresceva da `0,267671` a `0,5788`, ma quel delta combinava protocolli diversi. Il controllo supervised tiled seguente ottiene `0,5791`: il miglioramento è quindi del tiling condiviso e non costituisce evidenza di beneficio SSL.

### Controllo supervised-only tile-aware (completato 2026-11-21)

| Campo | Valore verificato |
|---|---|
| Config | `configs/R_50/HierText/SemiETS/SemiETS_0.5s_tile_aware_supervised.yaml` |
| SHA-256 config | `5642655d6ad7571f51b9037891a8d3c18d9138ceda6664272bad108c476939da` |
| Output nuovo | `output/R50/hiertext/Supervised/sup_0.5_tile_aware_seed42_6k_20261121` |
| Inizializzazione | stesso pretrain SHA-256 `74f02dc2…91883`, seed 42 |
| Dati labeled | 41 immagini, una tile labeled per iterazione |
| Tile/eval | 448, overlap test 0,25, NMS 0,5, fixed+float, lessico off |
| Budget | 6.001 iterazioni, decay @5.000, checkpoint ogni 1.000 |
| Ramo da confrontare | teacher EMA |
| SSL | disattivato: warm-up 100.000 > run e peso unlabeled 0 |
| Test preliminari | 19/19 unit test; merge/diff config; mapping reale; CUDA reale |

**SCELTA DI CONTROLLO:** è mantenuto il wrapper teacher/student usato dallo storico supervised-only e da SemiETS, così il teacher EMA è confrontabile direttamente. Il ramo unlabeled continua a essere presente nel loader per conservare la stessa composizione/sampling, ma non entra nel forward perché il warm-up supera `MAX_ITER`; il modello riceve soltanto la loss labeled.

**STATO:** completato @6000 senza errori. Training terminato alle 14:41:28 Europe/London, durata `0:59:24`, picco `2.875 MiB`; valutazione automatica teacher terminata alle 15:35:43. `model_final.pth` contiene modello, optimizer e scheduler con `iteration=6000`.

| Run teacher @6000 | Detection P/R/H | None-E2E P/R/H | Invalid geometry |
|---|---|---|---:|
| Supervised-only tiled | `0,9102 / 0,7434 / 0,8184` | `0,6441 / 0,5260 / 0,5791` | 5.616/154.879 (`3,6261%`) |
| SemiETS tiled | `0,9062 / 0,7521 / 0,8220` | `0,6381 / 0,5296 / 0,5788` | 12.557/165.518 (`7,5865%`) |
| SemiETS − supervised | `−0,0040 / +0,0087 / +0,0036` | `−0,0060 / +0,0036 / −0,0003` | `+3,9604` punti % |

**CONCLUSIONE VERIFICATA:** il vantaggio E2E richiesto non compare. SemiETS migliora leggermente recall e Detection H, ma il calo di precisione annulla il guadagno: None-E2E H è inferiore di `0,0003` (−0,03 punti percentuali) al supervised-only. Con un solo seed non si può stimare significatività, ma non vi è evidenza di beneficio SSL in questa formulazione. Il forte miglioramento rispetto ai run full-image è invece condiviso da entrambi e quindi attribuibile al tiling/protocollo, non automaticamente all'SSL.

**HASH:** finale supervised `c2c4ca45a2623c2ec6fd0b48c5a99ac18d400208f41358cef52941afb99acc1a`; @5999 `3bee05f5652397784bcbc846d9d349580ce842648e7c26d68becc81095c1f7df`; prediction `731fba53eceb31904ede43749f15ef125067ca767b4f28d23c44ff3861da91f3`; geometry `1c10064f17e43449e50aee70600a8edd5cb69fa2f83ef57eab6297679734c965`; log `b79129de71238ee2eb72cb05f96a1d328a752cd05be906fa97f62325e66ed24b`.

### Continuazione matched tile-aware a 20k (completata 2026-11-22)

| Run | Sorgente resume | Intervallo nuovo | Output separato | Stato |
|---|---|---:|---|---|
| SemiETS tiled | finale 6k `20a7d7f4…d8251` | @6001–@20000 | `output/R50/hiertext/Finetune/semi_0.5s/tile_aware_seed42_20k_cont_from6k_20261121` | completato e valutato |
| Supervised-only tiled | finale 6k `c2c4ca45…acc1a` | @6001–@20000 | `output/R50/hiertext/Supervised/sup_0.5_tile_aware_seed42_20k_cont_from6k_20261121` | completato e valutato |

**CONTROLLO SPERIMENTALE:** vengono conservati optimizer, scheduler, EMA, seed, dati, tile, loss e protocollo di valutazione dei run 6k. `MAX_ITER` passa da 6.001 a 20.001; il decay già applicato @5000 non viene ripetuto o azzerato. Questo misura l'effetto di 14.000 aggiornamenti aggiuntivi a LR ridotto; non riproduce lo schedule Total-Text da zero.

**PRECHECK/AVVIO:** diff semantico limitato a checkpoint/output/durata, marker `last_checkpoint` risolti verso file esistenti, 19/19 test passati, CUDA host reale verificata. Entrambi hanno caricato finale/optimizer/scheduler 6k e sono ripartiti da @6001.

| Run teacher @20000 | Detection P/R/H | None-E2E P/R/H | Invalid geometry |
|---|---|---|---:|
| SemiETS tiled | `0,8342 / 0,7962 / 0,8147` | `0,5737 / 0,5476 / 0,5603` | 12.292/191.356 (`6,4236%`) |
| Supervised-only tiled | `0,9092 / 0,7381 / 0,8148` | `0,6399 / 0,5194 / 0,5734` | 7.618/155.993 (`4,8836%`) |
| SemiETS − supervised | `−0,0750 / +0,0581 / −0,0001` | `−0,0662 / +0,0282 / −0,0131` | `+1,5400` punti % |

**CONFRONTO TEMPORALE:** rispetto a @6000, None-E2E H passa da `0,5788` a `0,5603` per SemiETS (`−0,0185`) e da `0,5791` a `0,5734` per supervised (`−0,0057`). La durata aggiuntiva a LR ridotto peggiora entrambi e non recupera il vantaggio SSL del paper; il ramo pseudo sposta ulteriormente il compromesso verso recall a scapito della precisione.

**HASH @20000:** SemiETS checkpoint `26c825b7672bf794c9b1d8458d11f378bbefcd44b4cc0fa6ef33f4c86829ad38`, prediction `8bdd86c50a094e48a171179d21e4de090fb0ac089edd60866e3f76fa259ab36e`, geometry `2efde4ec1d6f11b58c0b8013725ef28f1c6699a19ef87959aedde5587c703a3b`, log `edf11c48a313f70496a33dd8261fb2f615829ac5c7ef63e818058d1ab6f248a7`. Supervised checkpoint `8311df5a54808807d1a78e8a765f873082be38b3d5456620cc9010f1b2bc4c69`, prediction `8345442c90baa8481c65fa64828ad41fb2032f8978d7db3898901e2f613ddcd1`, geometry `7ed2409b1304765f52b8d9bb3404cfe45dd88c62eae4d9dcc0cc9731ee3660e9`, log `3ebfff949d0e64f6f8e00c78d83a14c38f7b3d4b9002e53478191cd8b2c54725`.

### Audit pseudo-label e taratura candidata (2026-11-22)

**METODO 1 — output completi salvati:** sweep detection su tutte le 1.724 immagini validation, 177.313 GT care e 32.952 ignore, usando `text_results.json` e GT fixed. La soglia `>0,4` coincide con l'output operativo perché nessuna prediction salvata ha score inferiore. Il matcher riproduce le metriche ufficiali entro quattro decimali.

| Teacher | H E2E `>0,4` | Miglior H nello sweep | Soglia | Bin `(0,4,0,6]`: precisione det/E2E |
|---|---:|---:|---:|---:|
| SemiETS tiled @6k | `0,5788` | `0,5909` | `>0,7` | `0,5780 / 0,1669` |
| Supervised tiled @6k | `0,5791` | `0,5916` | `>0,7` | `0,6199 / 0,1827` |
| SemiETS tiled @20k | `0,5604` | `0,5949` | `>0,8` | `0,3659 / 0,0946` |
| Supervised tiled @20k | `0,5735` | `0,5861` | `>0,8` | `0,5722 / 0,1615` |

**METODO 2 — percorso pseudo reale:** inferenza dei teacher SemiETS @6k/@20k su 192 tile validation deterministiche con `gen_coarse_label`, mapping alle coordinate globali, scarto bordi interni, geometrie invalide conteggiate ma escluse dal matching, e griglia `T_D×T_R`. Il campione contiene 3.018 parole care completamente contenute.

| Teacher/policy | Pseudo raw | Match detection | Errori detection/invalide | Testi corretti | Errori E2E |
|---|---:|---:|---:|---:|---:|
| @6k, `T_D>0,4` | 2.527 | 2.101 | 426 | — | — |
| @6k, `T_D>0,6` | 2.066 | 1.937 | 129 | — | — |
| @6k, `T_D>0,4`, `T_R>0,7` | 1.447 | 1.346 | 101 | 1.220 | 227 |
| @6k, `T_D>0,6`, `T_R>0,7` | 1.373 | 1.309 | 64 | 1.191 | 182 |
| @20k, `T_D>0,4` | 2.818 | 2.254 | 564 | — | — |
| @20k, `T_D>0,6` | 2.338 | 2.102 | 236 | — | — |
| @20k, `T_D>0,4`, `T_R>0,7` | 1.666 | 1.469 | 197 | 1.311 | 355 |
| @20k, `T_D>0,6`, `T_R>0,7` | 1.534 | 1.427 | 107 | 1.279 | 255 |

**INTERPRETAZIONE:** `T_D=0,6` è il ginocchio precisione/copertura: elimina la maggior parte del rumore geometrico con una perdita limitata di match corretti e migliora anche la purezza delle pseudo-trascrizioni già filtrate a `T_R=0,7`. `T_R=0,5` massimizza l'H sul campione (`0,5638` @6k; `0,5756` @20k con `T_D=0,6`), ma è una scelta orientata alla metrica di validation, non alla precisione della supervisione; per il training resta preferibile `0,7`.

**PROPOSTO, NON ESEGUITO:** un solo candidato tile-aware con `T_D=0,6`, `T_R=0,7`, resto della formulazione conservativa e valutazione/checkpoint selection entro 6k. Non è stata lanciata alcuna ablation o nuovo training.

**ARTEFATTI:** sweep full validation `pseudo_quality_threshold_sweep_20261122.json` SHA-256 `140faffccc94f9731c5274e94db73f4bb69714d0229664f56b0a373810ad96da`; griglia CTC campione `pseudo_ctc_grid_sample192_20261122.json` SHA-256 `921c11e8a70d6f40b6231f4dd8cdc89f21f4a32f8b591f95175ba0ece784d946`; script sweep `80fb6ec2e6ba709fde6abfbb7af72778854ca8a11501f8ac48deb70abaf45044`; script CTC `47045b1b903b320463ac98122434dcd68a624ffa499baed283d3443901c717eb`.

### Nuovo run unico `T_D=0,6`: 6k → 20k (preparato 2026-11-22)

| Fase | Config | Stato iniziale | Iterazioni | Output |
|---|---|---|---:|---|
| SemiETS pseudo-precision 6k | `SemiETS_0.5s_tile_aware_td06.yaml` | pretrain originale, seed 42 | 0–6000 | `tile_aware_td06_seed42_6k_20261122` |
| Continuazione 20k | `SemiETS_0.5s_tile_aware_td06_20k_resume.yaml` | finale completo 6k | 6001–20000 | `tile_aware_td06_seed42_20k_cont_from6k_20261122` |

**VARIABILE SPERIMENTALE:** rispetto al SemiETS tiled già completato, la sola modifica algoritmica è `T_D 0,4→0,6`; `T_R=0,7` e ogni altra impostazione restano invariate. La fase 20k conserva EMA/optimizer/scheduler del nuovo 6k e usa output separato.

**CONTROLLO:** confronto con i supervised-only matched già disponibili: None-E2E teacher `0,5791` @6k e `0,5734` @20k. Non si riaddestra il controllo perché nessun parametro del ramo supervised è cambiato.

**ARTEFATTI PREPARATI:** config 6k SHA-256 `c43db76de09bc2c732537d7f82ad20e32b748a6a9ffe43927fc99d8de76c02db`; config 20k `07b8390754ab83f7dfd65b98d2bcdb3d0b1e34c170d996ed57aa88574373e3d8`; runner sequenziale `1607fef1dc28d834e7105bf0f7d6c4ca1d33d1bc7324ea09e5cce2f967f74c89`.

**PRECHECK:** output/log assenti, 68 GiB liberi, 19/19 test passati, config merge e diff puliti, RTX 3070 disponibile con runtime compat 595.84. Risultati 6k/20k ancora **DA VERIFICARE**.

**AVVIO:** 2026-11-22 22:52 Europe/London, sessione `hiertext_td06_6k_20k`, runner sequenziale fail-fast. Il 6k ha caricato il pretrain originale ed è partito da @0. Primo riepilogo @19: loss finite, `total_loss=9,711`, `0,563 s/iter`, 2.715 MiB. La fase è ancora nel warm-up supervised; qualità delle pseudo-label e metriche sono **DA VERIFICARE**.

**ETA PRUDENTE:** valutazione 6k attesa circa 05:30–06:00 del 2026-11-23; completamento dell'intera catena 20k circa 18:00–19:00 Europe/London dello stesso giorno, salvo variazioni di throughput.

**INTERRUZIONE:** alle 23:04 Europe/London del 2026-11-22 il batch successivo a @1019 è fallito in backward con CUDA OOM: richiesta 676 MiB, capacità 7,66 GiB, 4,90 GiB allocated, 5,57 GiB reserved, 632,69 MiB free. @1019 aveva loss supervised/unsupervised tutte finite, `total_loss=4,474`, `0,623 s/iter` e picco 5.607 MiB. Nessun risultato 6k/20k è disponibile.

**ARTEFATTO RECUPERABILE:** checkpoint @999 completo di model/EMA, optimizer e scheduler, SHA-256 `a34f58130f9c023b370daa48bb110c568f277cf9018ef235b1c99108e463ce31`. Il runner fail-fast ha impedito l'avvio della fase 20k. Resume con allocator anti-frammentazione **PROPOSTO, NON ESEGUITO**.

**RESUME PREPARATO SU AUTORIZZAZIONE:** runner `resume_hiertext_tile_td06_6k_20k.sh`, SHA-256 `f05946fde8a085932595f5140857eba2fc8edaf770b150e9144ce58fc68ca5d9`, con `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`. Config, checkpoint e protocollo restano invariati; log di resume separato. Preflight GPU reale e 19/19 test superati.
## Resume pseudo-precision `T_D=0,6` con allocatore corretto (2026-11-23, ATTIVO)

- **CONFIG/RUN:** invariati `SemiETS_0.5s_tile_aware_td06.yaml`, seed 42, teacher EMA, unlabeled image-only, `T_D/T_R=0,6/0,7`, tile 448/overlap 0,25/NMS 0,5, GT fixed+float e lessico off. Resume dal checkpoint 6k `model_0000999.pth` (`iteration=999`, SHA-256 `a34f58130f9c023b370daa48bb110c568f277cf9018ef235b1c99108e463ce31`).
- **CORREZIONE OPERATIVA:** runner `tools/resume_hiertext_tile_td06_6k_20k.sh` (SHA-256 `f05946fde8a085932595f5140857eba2fc8edaf770b150e9144ce58fc68ca5d9`) con runtime NVIDIA compat 595.84 e `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`; nessun iperparametro del modello o dato modificato.
- **AVVIO VERIFICATO:** sessione `tmux` `hiertext_td06_resume_6k_20k`, 2026-11-23 00:51:26 Europe/London; PID trainer `2308812`. Checkpoint, optimizer e scheduler caricati; partenza esplicita da @1000.
- **SUPERAMENTO DEL GUASTO:** @1019 completata senza errore e @1039 registrata alle 00:53:36 Europe/London, `total_loss=3,712`, `2,9314 s/iter`, `max_mem=5.825 MiB`; nessun OOM, traceback o NaN. Il precedente run era terminato durante il batch successivo a @1019.
- **STATO:** training 6k attivo in background. ETA indicativa: 6k+eval 05:30–06:00; eventuale 20k+eval 18:30–19:30 Europe/London. Risultati None-E2E ancora **DA VERIFICARE**.
- **CONTROLLO 01:34 Europe/London:** processo principale ancora attivo, ultimo riepilogo @1819, `3,0643 s/iter`, `max_mem=5.837 MiB`; nessun OOM, traceback o NaN. ETA trainer `3:03:49`. L'aumento di `total_loss` durante @1600–1819 coincide con la rampa del peso SSL e tutte le componenti restano finite; non viene interpretato come metrica di validazione.

### Risultato 6k e stato continuazione 20k (verificato 2026-11-23)

| Run teacher tiled @6k | Detection P/R/H | None-E2E P/R/H | Invalidi post-NMS |
|---|---|---|---:|
| SemiETS `T_D=0,6` | `0,9325 / 0,7180 / 0,8113` | `0,6743 / 0,5192 / 0,5866` | 10.425/150.124 (`6,9443%`) |
| SemiETS precedente `T_D=0,4` | `0,9062 / 0,7521 / 0,8220` | `0,6381 / 0,5296 / 0,5788` | 12.557/165.518 (`7,5865%`) |
| Supervised-only matched | `0,9102 / 0,7434 / 0,8184` | `0,6441 / 0,5260 / 0,5791` | 5.616/154.879 (`3,6261%`) |

**CONFRONTO VERIFICATO:** alzare la soglia pseudo detection `0,4→0,6` aumenta la precisione None-E2E di `+3,62` punti e riduce il recall di `−1,04`, con H `+0,78` punti rispetto al SemiETS precedente. Contro il supervised matched: precisione `+3,02`, recall `−0,68`, H `+0,75` punti. Detection H è invece inferiore di `0,71` punti al supervised. Questo singolo seed mostra finalmente la tendenza positiva richiesta sulla metrica primaria, ma non stabilisce significatività o causalità SSL.

**ARTEFATTI 6K:** checkpoint finale `iteration=6000`, model/EMA+optimizer+scheduler, SHA-256 `76ef56949b8c3dba1cdff1802095627cc3c8c6338cb7731b42bd83dd28080f0b`; prediction `text_results.json` SHA-256 `ae93e7b8e6146c4e22e1a494df37875ac25a7298c31ebb3bb893e29792c42e24`; report geometria SHA-256 `4f84ca7f4864b66f5d6827414f923fb8d08d66c200692419b5ad3f4a139d6caa`.

**20K ATTIVO:** resume automatico dal finale 6k alle 06:07 Europe/London; @14959 alle 12:17, LR `5e-6`, `2,4770 s/iter`, picco 5.834 MiB, nessun errore fatale o loss non finita. ETA training `2:16:41`, valutazione finale stimata intorno alle 15:30 Europe/London. Risultato 20k **DA VERIFICARE**.

**CONTROLLO 13:28 Europe/London:** @16639, checkpoint @15999 presente, LR `5e-6`, `2,4815 s/iter`, picco 5.834 MiB; processo principale e worker attivi, nessun OOM/traceback/loss non finita. ETA training `1:29:34`; fine valutazione stimata 15:50–16:00 Europe/London. Risultato 20k ancora **DA VERIFICARE**.

**CONTROLLO 15:16 Europe/London:** @19259/20000, checkpoint @18999 presente, LR `5e-6`, `2,4810 s/iter`, picco 5.834 MiB; processi attivi e nessun errore fatale/loss non finita. ETA training `0:20:29`; fine valutazione stimata 16:30–16:35 Europe/London. Risultato 20k ancora **DA VERIFICARE**.

**TRAINING 20K COMPLETO / EVAL ATTIVA:** finale salvato alle 15:46 Europe/London; `Total training time: 9:39:23` per la continuazione @6001–20000. Alle 15:50 l'inferenza tiled era a 1.797/25.155, ETA inferenza `0:39:44`; restano poi post-processing e calcolo metriche. Risultato finale stimato 16:40–16:45 Europe/London e ancora **DA VERIFICARE**.

### Risultato finale 20k pseudo-precision (verificato 2026-11-23)

| Run teacher tiled @20k | Detection P/R/H | None-E2E P/R/H | Invalidi post-NMS |
|---|---|---|---:|
| SemiETS `T_D=0,6` | `0,9454 / 0,6994 / 0,8040` | `0,7062 / 0,5225 / 0,6006` | 3.193/136.396 (`2,3410%`) |
| SemiETS precedente `T_D=0,4` | `0,8342 / 0,7962 / 0,8147` | `0,5737 / 0,5476 / 0,5603` | 12.292/191.356 (`6,4236%`) |
| Supervised-only matched | `0,9092 / 0,7381 / 0,8148` | `0,6399 / 0,5194 / 0,5734` | 7.618/155.993 (`4,8836%`) |

**CONFRONTO VERIFICATO:** contro il supervised 20k, `T_D=0,6` guadagna `+6,63` punti di precisione E2E, `+0,31` di recall e `+2,72` di H. Contro il SemiETS precedente guadagna `+13,25` precisione, perde `−2,51` recall e guadagna `+4,03` H. Detection H resta `−1,08` punti rispetto al supervised. Da 6k a 20k lo stesso candidato passa da H `0,5866` a `0,6006` (+1,40 punti), mentre il vecchio `T_D=0,4` degradava: risultato coerente con la diagnosi che pseudo-detection medio-basse accumulassero rumore. Singolo seed, nessuna significatività stimata.

**ARTEFATTI 20K:** checkpoint `iteration=20000`, model/EMA+optimizer+scheduler, SHA-256 `3fa07a480065e28fe33705026fc337978aa1c6b8bb83941375e0fd3902d6c3dc`; prediction SHA-256 `55b5072e533efec4d5773341723572c087206bff932fb7f75ee98a2e39d2ec56`; report geometria SHA-256 `f821aed4ff5bef939119a039366954c6ba8c1a0df8d93c36ab75b6f2e1498313`. Training continuazione `9:39:23`, inferenza `0:41:44`; metriche concluse alle 16:40 Europe/London. Nessun processo/sessione residuo.

### Confronto di scala con SemiETS CVPR 2025

| Dataset/protocollo, 0,5% labeled | Supervised H | SemiETS H | Delta sul supervised |
|---|---:|---:|---:|
| Total-Text, None (paper) | 58,8 | 72,0 | +13,2 pp |
| CTW1500, None (paper) | 30,1 | 53,5 | +23,4 pp |
| ICDAR 2015, generic lexicon (paper; non None) | 59,9 | 67,8 | +7,9 pp |
| HierText, None interno tile-aware (questo progetto) | 57,34 | 60,06 | +2,72 pp |

**INTERPRETAZIONE:** i valori assoluti non vanno confrontati fra dataset/evaluator. Il nostro delta ha il segno atteso e non è trascurabile, ma resta sotto i guadagni pubblicati. Il `+8,7` headline del paper è il vantaggio Total-Text sul precedente SOTA SSL (`72,0−63,3`), non il delta sul supervised (`72,0−58,8=13,2`). Fonte primaria: paper CVPR 2025, Tabelle 1–2, `https://openaccess.thecvf.com/content/CVPR2025/papers/Luo_SemiETS_Integrating_Spatial_and_Content_Consistencies_for_Semi-Supervised_End-to-end_Text_CVPR_2025_paper.pdf`.

**STATO DI PRESENTABILITÀ:** adeguato per relazione tecnica/tesi o risultato preliminare, formulato come estensione HierText con tiling e pseudo-precision. Non ancora sufficiente per una claim quantitativa forte: un solo seed, soglia scelta usando audit sul GT della stessa validation valutata, protocollo interno non ufficiale e nessun test intatto. Minimo successivo per paper-grade: congelare ora config/checkpoint; valutare su test indipendente/ufficiale; ripetere il confronto matched su più seed o split e riportare media±deviazione; idealmente riprodurre almeno il punto Total-Text 0,5% ufficiale come controllo dell'implementazione.

### Audit per un eventuale regime più stretto

L'audit CTC già prodotto sul teacher SemiETS precedente @20k non giustifica una soglia detection fissa superiore a `0,6`. Sul campione deterministico di 192 tile:

| T_R | T_D=0,4 H | T_D=0,6 H | T_D=0,7 H | T_D=0,8 H |
|---:|---:|---:|---:|---:|
| 0,5 | 0,5746 | **0,5756** | 0,5722 | 0,5592 |
| 0,7 | **0,5646** | 0,5644 | 0,5604 | 0,5488 |

Con `T_R=0,7`, portare `T_D 0,6→0,7` aumenta precisione E2E del campione `0,8448→0,8590` e riduce il tasso di boundary invalide `1,321%→1,164%`, ma abbassa recall `0,4238→0,4158` e H `0,5644→0,5604`. A `T_D=0,8` H scende a `0,5488`. **PROPOSTO, non eseguito:** se si farà un solo nuovo run, usare un curriculum `T_D 0,6→0,7` dopo maturazione del teacher, non `0,7/0,8` fin dall'inizio; conservare `T_R=0,7`. Prima verificare calibrazione post-hoc ed eventuale massimo dei checkpoint esistenti. Questi numeri sono diagnostici su validation, non una selezione unbiased.

### Curriculum autorizzato `T_D=0,6→0,7`, 20k→30k

| Campo | Valore |
|---|---|
| Sorgente | finale `T_D=0,6` @20k, SHA-256 `3fa07a480065e28fe33705026fc337978aa1c6b8bb83941375e0fd3902d6c3dc` |
| Stato iniziale | `iteration=20000`, model/teacher EMA, optimizer e scheduler |
| Intervallo | iterazioni 20.001–30.000 |
| Modifica algoritmica | `PSEUDO_LABEL_INITIAL_SCORE_THR: 0,6→0,7` |
| Invarianti | `T_R=0,7`, peso SSL 0,5, tile 448, seed 42, dati, loss e protocollo di valutazione |
| Config | `SemiETS_0.5s_tile_aware_td07_30k_resume.yaml`, SHA-256 `422447c3a83405d3d5f633941cbe49c6463cc2d0cbcdd94e84e53f612105fa10` |
| Runner | `run_hiertext_tile_td07_20k_to30k.sh`, SHA-256 `d28a90ad0c3f765da7c38491597ee5bbcaf6f324b0e00f1f0bb9dafb1d67986e` |
| Output | `tile_aware_td07_seed42_30k_cont_from_td06_20k_20261123` |

**PRECHECK VERIFICATO:** destinazioni assenti; checkpoint integro; LR ripresa `5e-6` e `5e-7` backbone; runtime NVIDIA 595.84 e CUDA reale riusciti; config merge effettivo `T_D/T_R=0,7/0,7`; 19/19 test, syntax runner e `git diff --check` passano. Il risultato @20k resta immutato.

**AVVIO VERIFICATO:** sessione `tmux` `hiertext_td07_20k_to30k`, 2026-11-23 17:11 Europe/London. Il trainer ha caricato il finale @20k, optimizer e scheduler e ha dichiarato `Starting training from iteration 20001`. A @20019: loss supervised/unsupervised tutte finite, `total_loss=2,206`, `1,9752 s/iter`, LR `5e-6`, `max_mem=5.727 MiB`; nessun OOM, traceback o NaN. ETA trainer circa 5 ore dal primo riepilogo, poi circa 55 minuti di valutazione tiled: risultato atteso intorno alle 23:10 Europe/London. Stato: **ATTIVO/DA VERIFICARE**.

**CONTROLLO 23:49 Europe/London:** training completato @30000 e finale salvato alle 23:14; durata `6:02:34`. Valutazione teacher tiled a 20.990/25.155, 4.165 tile residui, ETA inferenza `0:06:45`. Con post-processing e calcolo metriche, risultato atteso fra le 00:05 e le 00:10 del 2026-11-24 Europe/London. Metrica ancora **DA VERIFICARE**.

### Risultato finale curriculum @30k (verificato 2026-11-24)

| Run teacher tiled | Detection P/R/H | None-E2E P/R/H | Invalidi post-NMS |
|---|---|---|---:|
| Curriculum `T_D=0,6` @20k → `0,7` @30k | `0,9778 / 0,5094 / 0,6698` | `0,8186 / 0,4264 / 0,5608` | 1.538/94.308 (`1,6308%`) |
| `T_D=0,6` @20k, sorgente | `0,9454 / 0,6994 / 0,8040` | `0,7062 / 0,5225 / 0,6006` | 3.193/136.396 (`2,3410%`) |

**CONFRONTO VERIFICATO:** il curriculum aumenta la precisione None-E2E di `+11,24` punti ma perde `−9,61` recall e `−3,98` H. Detection perde `−19,00` recall e `−13,42` H. Le prediction utili al post-processing diminuiscono del `30,86%`; la maggiore validità geometrica non compensa la perdita di copertura. Il risultato @30k è anche `−1,26` punti H sotto il supervised matched @20k (`0,5734`) ed è sostanzialmente pari al vecchio SemiETS `T_D=0,4` @20k (`0,5603`).

**DIAGNOSI SUPPORTATA:** su 501 riepiloghi di training, `unsup.loss_ctrl_points=0` in 152 e `unsup.loss_texts=0` in 223. Nei 100 riepiloghi @28k–30k i conteggi salgono rispettivamente a 77 e 88. Non è una divergenza numerica: il filtro `T_D=0,7` lascia interi batch senza pseudo-geometria/testo, producendo starvation crescente. Non proseguire oltre @30k con questa soglia. Il migliore stato finale verificato resta @20k `T_D=0,6`, None-E2E H `0,6006`.

**ARTEFATTI:** checkpoint completo `iteration=30000`, SHA-256 `2e939703c38a49107b7014ea103b901bc7afa743feb4389663fb032fba019f1a`; prediction `81434295c8c290c3cbfa48aaabe0560210e4b6be0d26911babd4c41d617b8c37`; geometry report `6b9a8ff133dd6638a3523ba467c1b28124eb518778f2409d912baedb87284f3f`. GT fixed SHA-256 `590ea383…ca327`, polygon float, lessico off. Valutazione conclusa alle 00:03 Europe/London del 2026-11-24; nessun processo residuo.

### Margine residuo e formulazione proposta (analisi 2026-11-24)

Sweep post-hoc completo sul migliore teacher `T_D=0,6` @20k:

| Score inference `>` | Precisione E2E | Recall E2E | H E2E |
|---:|---:|---:|---:|
| 0,40, protocollo corrente | 0,70629 | 0,52249 | 0,60065 |
| 0,50 | 0,73111 | 0,51310 | 0,60301 |
| **0,55** | **0,74222** | **0,50783** | **0,60305** |
| 0,60 | 0,75322 | 0,50182 | 0,60234 |
| 0,70 | 0,77627 | 0,48619 | 0,59790 |

**VERIFICATO:** la sola calibrazione vale circa `+0,00240` H (+0,24 punti), insufficiente a spiegare il divario col paper. Report `output/R50/hiertext/analysis_pseudo/pseudo_quality_td06_20k_threshold_sweep_20261124.json`, SHA-256 `29c845ab5b082912b5a9119ca8b8a5e4fb312872b7b068740bb32f9e54d10705`. La soglia ottima è scelta sulla validation e non è unbiased.

**CAUSA IMPLEMENTATIVA VERIFICATA:** `compute_pseudo_label_loss` invoca il criterio anche con target vuoti; `loss_labels` assegna alle query non abbinate `PSEUDO_NO_OBJECT_WEIGHT=0,1`. Di conseguenza, una tile senza positivi produce ancora una loss classification negativa. A `T_D=0,7` questo evento diventa frequente e auto-rinforzante: meno pseudo → più aggiornamenti no-object → meno prediction → ancora meno pseudo.

**CANDIDATO UNICO PROPOSTO, NON ESEGUITO:** partire dal checkpoint @20k `T_D=0,6`; mantenere l'ammissione a `0,6` e `T_R=0,7`; se il numero totale di pseudo-target è zero, azzerare tutte le loss unsupervised della tile/batch, inclusa classification; per i positivi ammessi, usare un peso continuo derivato dallo score detection, conservando la maschera `bd_valid` e la soglia CTC per il testo. Registrare `pseudo_count`, `zero_pseudo_rate` e score medio senza usare GT. Prima prova 20k→25k, non 30k; interrompere operativamente se lo zero-pseudo rate supera stabilmente circa 10–15%. Se promettente, ripetere poi il run completo per una claim pulita.

### Candidato anti-starvation/confidence-weighted, 20k→25k

| Campo | Valore |
|---|---|
| Sorgente | finale `T_D=0,6` @20k, SHA-256 `3fa07a480065e28fe33705026fc337978aa1c6b8bb83941375e0fd3902d6c3dc` |
| Stato iniziale | `iteration=20000`, model/teacher EMA, optimizer e scheduler |
| Intervallo | iterazioni 20.001–25.000 |
| Soglie | `T_D/T_R=0,6/0,7` invariate |
| Modifica | skip batch pseudo vuoti; zero background sulle immagini vuote; peso positivo lineare `0,5→1,0` fra score `0,6→0,7` |
| Logging | numero pseudo, indicatore batch vuoto, score medio e peso medio |
| Config | `SemiETS_0.5s_tile_aware_td06_fn_safe_25k_resume.yaml`, SHA-256 `dc7d3f7c1818f7a5153c38f9f3c5edcff3575cd66ebc839903ef1dbc3daff8ba` |
| Runner | `run_hiertext_tile_td06_fn_safe_20k_to25k.sh`, SHA-256 `d5a259a75db8f4cd0ea55c54235bbc9c38cf1a36494de13b1d63fe26fc506ba4` |
| Output | `tile_aware_td06_fn_safe_seed42_25k_cont_from20k_20261124` |

**PRECHECK VERIFICATO:** 21/21 test, sintassi Python/runner, merge config e `git diff --check` passano. Il checkpoint sorgente contiene optimizer/scheduler e `iteration=20000`. GT fixed SHA-256 `590ea3831bc01997b50846eb848b4c9e8fda0e19413a4ba3e51feb51236ca327`, coordinate float e lessico off. Runtime NVIDIA 595.84 e operazione CUDA reale riusciti. Stato: **PRONTO/DA AVVIARE**.

**AVVIO VERIFICATO:** sessione `tmux` `hiertext_td06_fn_safe_20k_to25k`, 2026-11-24 04:41 Europe/London. Resume completo da @20001. Primo riepilogo @20019: loss finite, `total_loss=2,207`, `1,9399 s/iter`, LR `5e-6`, `max_mem=5.727 MiB`; copertura pseudo `7`, score medio `0,82373`, peso medio `0,96753`, batch non vuoto. Nessun errore fatale. ETA training circa 07:10 e metrica finale circa 08:05 Europe/London. Stato: **ATTIVO/DA VERIFICARE**.

**RISULTATO FINALE VERIFICATO:** training concluso @25000 alle 07:58 Europe/London e valutazione alle 08:52. Detection P/R/H `0,9445/0,7026/0,8058`; None-E2E P/R/H `0,7041/0,5238/0,6007`. Rispetto alla sorgente @20k (`0,9454/0,6994/0,8040`; E2E `0,7062/0,5225/0,6006`), la detection guadagna `+0,18` punti H ma la metrica primaria guadagna soltanto `+0,01` punti H, con precisione `−0,21` e recall `+0,13` punti. È un pareggio entro l'arrotondamento, non il beneficio cercato.

**DIAGNOSTICA:** 251 riepiloghi SSL: pseudo-count medio smussato `4,95`, segnale zero-batch medio `2,59%`, score/peso medi `0,8124/0,9429`. Il meccanismo anti-starvation si attiva, ma i batch completamente vuoti sono troppo rari per spostare il risultato; inoltre gran parte dei positivi ha già peso vicino a 1. Dopo NMS, 3.315/137.194 geometrie invalide (`2,4163%`), leggermente peggio del `2,3410%` sorgente. I `std: nan` nel log sono esclusivamente la deviazione standard non definita di vettori logger con una sola istanza; tutte le 317 righe JSON hanno valori finiti.

**HASH:** checkpoint `75c178ceb19388548772c17d6f5360a106dbb7261b0c29884697538de54a30fa`; prediction `0d82387d9317848aa6a6cc26074a4d6333abbe4438b884341d3f2ebccdf9cd21`; geometry `24ef29094b064c7c925ac11d907917df652a8c7a12fa528f9d866a2acaab6daa`; log `cb410f144247d7b2b661936377ee0156d1abd674f44153359f1536e486e0b066`.

### Fresh dual-confidence O2M/O2O @20k

| Campo | Valore |
|---|---|
| Avvio | iterazione 0, nessun `--resume` |
| Pretrain | `model_ts_96_final.pth`, SHA-256 `74f02dc241a2d0c157563367f1520ddc4c71cd44c989367f2d6e8ce61c691883` |
| Detection pseudo | `T_D=0,6`, peso `0,5→1` fra score `0,6→0,9` |
| Recognition pseudo | `T_R=0,5`, peso CTC `0,25→1` fra score `0,5→0,9` |
| Negativi pseudo | no-object `0,05`; batch interamente vuoti saltati |
| Stabilizzazione | hard-mining max `2×`; SSL `0→0,5` in 2.000 step; warm-up @1.000; O2M→O2O @5.000 |
| Durata | `MAX_ITER=20001`, checkpoint ogni 1.000 |
| Config | `SemiETS_0.5s_tile_aware_dualconf_20k_fresh.yaml`, SHA-256 `062e88ab826c4d2eceddcc54faae898649e8c4d72990692485d393d8ca809f1b` |
| Runner | `run_hiertext_tile_dualconf_20k_fresh.sh`, SHA-256 `1876a08a45df54360ee9ad92a44adc1236443c97a5a33ffbce77a08ad2dad5d4` |
| Output | `tile_aware_dualconf_seed42_20k_fresh_20261124` |

**DIFFERENZA IMPLEMENTATIVA:** il candidato precedente pesava classificazione/encoder e le loss adaptive O2O, ma lasciava uniformi `texts_psa`, `ctrl_points` e `bd_points` nella fase O2M @1k–5k. Ora ogni loss pseudo matched usa la confidenza detection e ogni loss testo usa anche la confidenza CTC. Il supervised resta invariato.

**PRECHECK VERIFICATO:** 23/23 test e modello CPU completo passano. Il primo smoke dal pretrain ha confermato che, prima dell'adattamento supervised, nessuna pseudo supera `T_D=0,6` e lo skip funziona; il solo errore finale è il writer Detectron2 su un test artificiale di due iterazioni. Un secondo smoke di 21 step con teacher maturo ha esercitato O2M, testo CTC, geometria, backward, optimizer ed EMA: tutte le loss finite, `max_mem=5.546 MiB`, checkpoint finale creato. Stato: **PRONTO/DA AVVIARE**.

**AVVIO VERIFICATO:** 2026-11-24 12:43 Europe/London, sessione `hiertext_dualconf_20k_fresh`. Nessun resume/optimizer precedente: modello inizializzato dal pretrain originale. A @19, loss finite, `total_loss=9,58`, `0,5014 s/iter`, LR `5e-5`, `max_mem=2.715 MiB`. La fase è ancora supervised-only fino a @999; controllo dual-confidence reale previsto dopo @1.000. Fine training+valutazione stimata fra le 04:30 e le 05:00 Europe/London del 2026-11-25. Stato: **ATTIVO/DA VERIFICARE**.

**ARRESTO VERIFICATO:** il primo riepilogo SSL @1.019 è numericamente finito (`pseudo_count=8`, `ssl/pseudo_score_mean=0,7495`, `ssl/pseudo_ctc_score_mean=0,5989`, `ssl/pseudo_text_weight_mean=0,5676`, `max_mem=5.607 MiB`). Il backward successivo ha richiesto ulteriori 676 MiB e si è arrestato per OOM con 632,88 MiB liberi. Non esiste `model_final.pth` e non è partita la valutazione. Ultimo checkpoint completo @999: SHA-256 `02f1c11a85183202f091152334b6f2a46a8ca18d7d3dd952a3f3f12dbb764b2f`. Stato: **INTERROTTO/RECUPERABILE**, nessun resume automatico.

**DIAGNOSI OOM:** il primo avvio storico `tile_aware_td06_seed42_6k_20261122` fallì anch'esso subito dopo @1.019 con una richiesta identica da 676 MiB e statistiche quasi byte-per-byte equivalenti (`4,90 GiB allocated`, `632,69 MiB free`, `5,57 GiB reserved`). Nel fresh dual-confidence i valori sono `4,91 GiB`, `632,88 MiB`, `5,57 GiB`. Entrambi hanno seed 42, resize 640–800, batch 1 labeled + 1 unlabeled e attivano simultaneamente SSL/O2M a @1.000. Il precedente completò dopo resume @999 in un processo nuovo, raggiungendo un picco registrato di 5.840 MiB senza ulteriori OOM. Evidenza quindi favorevole a frammentazione/storia dell'allocator alla transizione, non a costo delle nuove pesature (pochi tensori scalari/per-target) né a un consumatore GPU esterno accidentale.

**SOLUZIONE PROPOSTA:** per un recupero rapido, processo nuovo e resume completo dal checkpoint @999 con log separato e GPU libera; questo non altera dataset/config/loss, ma il checkpoint non salva sampler/RNG del loader e quindi la sequenza non è bit-identica. Per un run fresh scientificamente più pulito: cache CUDA svuotata una sola volta prima di qualunque forward dello step warm-up, telemetria `allocated/reserved/free` e nuovo avvio da 0 con risoluzione, batch e loss invariati. Solo se fallisce, cap resize a 736 (protocollo diverso) oppure trainer AMP con backward supervised e unsupervised sequenziali e singolo optimizer step.

### Fresh-clean con reset allocator @20k

La soluzione scelta mantiene integralmente la tabella del candidato dual-confidence e aggiunge soltanto `SSL.CLEAR_CUDA_CACHE_AT_WARMUP=True`. Il reset è precedente ai forward labeled/teacher/student del primo step SSL, è one-shot e registra `allocated`, `reserved`, `inactive_reserved` e memoria totale prima/dopo. Default globale `False`, quindi nessun esperimento storico cambia.

**VERIFICHE:** 25/25 test passati; sintassi/merge/costruttore CPU e `git diff --check` passati. Preflight CUDA con pesi @999 e SSL/O2M immediati: reset eseguito a step 0 (`allocated 330→330 MiB`, `reserved 352→352 MiB` in un processo appena creato), dieci update completati senza errore del modello. Il limite esterno di 60 secondi ha interrotto il comando artificiale prima del finale; la verifica determinante resta superare @1.020 nel run fresh reale.

| Artefatto | Percorso | SHA-256 |
|---|---|---|
| Config | `configs/R_50/HierText/SemiETS/SemiETS_0.5s_tile_aware_dualconf_20k_fresh_clean.yaml` | `38a600483cd8f6a9c8730a04ee18e9d1cdc22673fa8bb935fb3c83691deb36e5` |
| Runner | `tools/run_hiertext_tile_dualconf_20k_fresh_clean.sh` | `776db8992d89cd3850655b1527ab430df24850616cde5b8b36f3fec773ebbae1` |
| Output | `output/R50/hiertext/Finetune/semi_0.5s/tile_aware_dualconf_seed42_20k_fresh_clean_20261124` | da creare |

**AVVIO:** 2026-11-24 18:53 Europe/London, sessione `hiertext_dualconf_20k_fresh_clean`; nessun resume e nessuna riduzione di risoluzione. @19: loss finite, `total_loss=9,106`, `0,6552 s/iter`, `max_mem=2.715 MiB`. Stato: **ATTIVO/DA VERIFICARE OLTRE @1.020**.
# Fresh-clean 20k — esito warm-up (2026-11-24)

- **STATO: FALLITO PER OOM**, non attivo.
- Ha prodotto regolarmente il checkpoint `model_0000999.pth` e il primo riepilogo SSL a iterazione 1019.
- Il reset cache ha liberato circa 2390 MiB di memoria riservata inattiva, ma il backward immediatamente successivo ha richiesto altri 676 MiB con soli 640.88 MiB liberi.
- La formulazione dual-confidence non è stata invalidata da questo esito: il guasto è nel regime di memoria del forward/backward combinato.
- Prossimo tentativo: stessa formulazione e stesso optimizer step, ma backward supervised e SSL sequenziali per ridurre il picco.

# Dual-confidence 20k fresh-split (2026-11-24)

- **FORMULAZIONE** — Identica al fresh dual-confidence: `T_D=0.6`, `T_R=0.5`, ramp SSL `0 -> 0.5` su 2000 iterazioni dopo warm-up 1000, O2M fino a 5000, batch 2, tile 448, seed 42.
- **UNICA MODIFICA OPERATIVA** — backward supervised e SSL sequenziali con accumulo prima di un singolo optimizer step (`SSL.SPLIT_BACKWARD=True`).
- **PREFLIGHT VERIFICATO** — 40/40 aggiornamenti SSL completati; `max_mem=4054M`; loss supervised e unsupervised finite; nessun OOM.
- **CONFIG** — `configs/R_50/HierText/SemiETS/SemiETS_0.5s_tile_aware_dualconf_20k_fresh_split.yaml`, SHA-256 `8f3d0c627f32fac16b9b5faaf568098dc7437641da24ebeac7dced4b148118f1`.
- **OUTPUT PREVISTO** — `output/R50/hiertext/Finetune/semi_0.5s/tile_aware_dualconf_seed42_20k_fresh_split_20261124`.
- **LOG PREVISTO** — `logs/hiertext_tile_aware_dualconf_seed42_20k_fresh_split_20261124.log`.
- **STATO: ATTIVO** — Avviato da 0 senza resume alle 19:14:50 Europe/London nella sessione tmux `hiertext_dualconf_20k_fresh_split`.
- **PRIMI DATI** — iter 19: `total_loss=9.546`, `max_mem=2715M`; iter 39: `total_loss=6.558`, `max_mem=2780M`. Loss finite e andamento iniziale regolare.
- **RISULTATO FINALE VERIFICATO (2026-11-25):** training completato @20000 alle 10:54 Europe/London (`15:38:44` totali) e valutazione teacher tiled conclusa alle 11:47. Detection P/R/H `0,9117/0,7542/0,8255`; None-E2E P/R/H `0,6497/0,5374/0,5882`.
- **CONFRONTO MATCHED:** rispetto al supervised-only @20k (`0,9092/0,7381/0,8148`; E2E `0,6399/0,5194/0,5734`), Detection H migliora di `+1,07` punti e None-E2E H di `+1,48` punti. Rispetto al precedente migliore SemiETS `T_D=0,6` @20k (`0,9454/0,6994/0,8040`; E2E `0,7062/0,5225/0,6006`), Detection H è `+2,15` punti ma None-E2E H è `−1,24`: il nuovo run recupera recall ma perde troppa precisione E2E.
- **MEMORIA VERIFICATA:** `max_mem=4054M`; nessun OOM o traceback. Il backward separato ha risolto stabilmente il problema operativo senza ridurre batch o risoluzione.
- **GEOMETRIA:** 156.773 prediction post-NMS, 151.363 raw valide e 5.410 scartate (`3,4508%`), GT fixed SHA-256 `590ea383…ca327`, polygon mode float, lessico off.
- **ARTEFATTI:** `model_final.pth` SHA-256 `bfb092d4c82d8968943a29959d8e4eacfd6d21a818b41f3cb4294f0158d1ebc3`; prediction `7f843e493587a121f7e68e3b386b351bbf3aaba22681c4aac70d3bdc3b462815`; report geometria `558d93b026cbc7941da129e67f05c9a0cf46a4583d7ae72b4cf50960ad0c2a61`.
- **STATO FINALE:** nessun processo CUDA o sessione tmux di questo run residua. Il miglior checkpoint per None-E2E resta il precedente `T_D=0,6` @20k con H `0,6006`; il fresh-split è comunque un run completo e positivo rispetto al supervised.

### Audit appaiato dei teacher @20k e proposta di consenso CTC (2026-11-25)

**VERIFICATO.** Audit CPU sui tre `inference/text_results.json` salvati per supervised, SemiETS `T_D=0,6` e dual-confidence fresh-split. Base comune di 1.724 immagini e 177.313 parole care, GT `datasets/evaluation/gt_hiertext_fixed.zip` SHA-256 `590ea3831bc01997b50846eb848b4c9e8fda0e19413a4ba3e51feb51236ca327`, float, esclusione di poligoni invalidi e do-not-care, IoU >0,5, matching greedy nello stesso ordine di GT e predizioni. I conteggi sono del matcher offline e le metriche ufficiali del progetto restano quelle dei log.

| Teacher @20k, score >0,40 | Predizioni valide e care | Match geometrici | Match con testo corretto | Accuratezza del testo sui match |
|---|---:|---:|---:|---:|
| Supervised | 143.936 | 130.870 | 92.111 | 70,38% |
| SemiETS `T_D=0,6` | 131.172 | 124.005 | 92.645 | 74,71% |
| Fresh-split | 146.670 | 133.723 | 95.294 | 71,26% |

**VERIFICATO.** Sulle 121.382 parole localizzate da entrambi i SemiETS, fresh-split ha 91.447 testi corretti (75,34%) e `T_D=0,6` ne ha 91.280 (75,20%). Fresh-split localizza altre 12.341 parole con 3.847 testi corretti (31,17%). Il precedente SemiETS localizza in esclusiva 2.623 parole con 1.365 testi corretti (52,04%). Le false detection geometriche fra le predizioni valide e care sono 12.947 e 7.167, rispettivamente. L'accuratezza aggregata risente del diverso insieme di parole localizzate. Il confronto fra questi run non identifica quale delle diverse modifiche di training abbia causato il cambiamento.

**VERIFICATO.** Soglie testate offline `0,40/0,50/0,55/0,60/0,65`, applicate agli output post-NMS. Il massimo fresh-split fra le soglie provate è `0,60132` a `>0,65`, a fronte di `0,60305` a `>0,55` per SemiETS `T_D=0,6`. Queste sono calibrazioni sulla validation. Nell'audit CTC storico su 192 tile del teacher SemiETS precedente @20k, a `T_D=0,6`, abbassare `T_R` da 0,7 a 0,5 fa passare i match geometrici da 1.427 a 1.586 e i testi corretti da 1.279 a 1.356. L'accuratezza sui match scende da 89,63% a 85,50%. I conteggi sono incrementi netti dell'audit, distinto dall'audit della validation completa.

**PROPOSTO.** In O2O, verificare con una seconda vista weak a scala diversa soltanto i pseudo-testi intermedi `0,5 < CTC <= 0,7`. Proiettare i poligoni validi nello spazio del tile, associare una sola volta le coppie con IoU >0,5 e richiedere la stessa sequenza CTC non vuota. Usare le promozioni soltanto per la loss CTC con il test di affidabilità teacher/student, mantenendo il percorso standard per CTC >0,7 e la soglia detection `T_D=0,6`. Lo score intermedio non abilita l'hard-mining geometrico CRC. Le due inferenze teacher possono essere sequenziali in `no_grad` e precedere il forward student SSL.

**DA VERIFICARE.** Misurare purezza e copertura dei soli pseudo-testi promossi su un campione fissato prima del controllo, confrontato con il filtro ordinario. Se il segmento recuperato ha purezza vicina ai pseudo-testi già ammessi e aggiunge copertura, eseguire un unico candidato @6k→20k dal medesimo `model_final.pth` sorgente del confronto `T_D=0,6` (SHA-256 `76ef56949b8c3dba1cdff1802095627cc3c8c6338cb7731b42bd83dd28080f0b`) con backward separato. Successo minimo sulla validation oltre `0,6006` @20k a soglia d'inferenza `0,40`. Obiettivo di sviluppo `0,62` (+4,66 punti sul supervised `0,5734`), pari a circa 2.986 trascrizioni corrette in più a geometria e volume fissi del riferimento SemiETS @20k. La proposta è da sperimentare.

#### Risultato dello screening a due viste (2026-11-25)

**VERIFICATO.** Teacher `T_D=0,6` @6k, 64 tile distinti da altrettante immagini e 1.152 parole care, seed 73. Le immagini del precedente audit a 192 tile sono escluse. Usati il checkpoint e il GT fixed dell'audit precedente, con gli stessi SHA-256 riportati sopra. Prima vista 800 px, seconda 640 px. Diagnostica CPU FP32 con l'implementazione PyTorch di riferimento dell'attenzione deformabile. Sono state verificate copertura disgiunta delle quattro partizioni, metriche aggregate e chiusura di tutti i processi con codice 0.

| Pseudo-testi sulla prima vista | Care | Match geom. | Testo corretto | Precisione E2E |
|---|---:|---:|---:|---:|
| CTC >0,7 | 564 | 553 | 524 | 92,91% |
| CTC (0,5; 0,7] | 69 | 63 | 30 | 43,48% |
| Fascia intermedia con coppia geometrica nella seconda vista e CTC >0,5 | 25 | 23 | 12 | 48,00% |
| Fascia intermedia con stessa sequenza CTC | 14 | 13 | 10 | 71,43% |

**VERIFICATO.** Tra i candidati intermedi care, 44/69 non hanno un partner idoneo nella seconda vista. Altri 11/69 perdono il confronto della sequenza testuale. I 10 corretti confermati rappresentano un terzo dei 30 corretti intermedi e un incremento relativo di 1,91% rispetto ai 524 corretti della fascia alta. Sul campione, combinare fascia alta e testi confermati porta H diagnostica `0,61072 → 0,61734`, con precisione `92,91% → 92,39%`. Il modello è lo stesso in tutte le righe. È un risultato di selezione di pseudo-label su validation, non una stima della variazione dopo il training.

**DECISIONE.** Chiudere lo screening. La fascia aggiunta ha precisione inferiore a quella ordinaria e pochi testi corretti. La continuazione @6k→20k non è stata avviata e le metriche dei checkpoint precedenti restano i risultati di riferimento. Report in `output/R50/hiertext/analysis_pseudo/ctc_agreement_td06_6k_cpu64_part{0,1,2,3}_20261125.json`.

### SemiETS 1:2 con continuazione da 6k a 20k (2026-11-25)

**PREPARATO.** Sorgente `tile_aware_td06_seed42_6k_20261122/model_final.pth`, SHA-256 `76ef56949b8c3dba1cdff1802095627cc3c8c6338cb7731b42bd83dd28080f0b`. Il resume carica model/EMA, optimizer e scheduler. Per aggiornamento, un tile labeled e due tile unlabeled da pagine distinte. Si accumula il gradiente supervised e la media dei due gradienti SSL sequenziali. Config `SemiETS_0.5s_tile_aware_td06_ratio12_20k_resume.yaml`, SHA-256 `0d17da7c94045db61c092d68a201aaa80c78985df7ac713e392f1a90181e6c59`. `T_D/T_R=0,6/0,7`, peso SSL 0,5, seed 42. Checkpoint periodico ogni 2.000 aggiornamenti per limitare l'uso disco.

**PROTOCOLLO.** Confronto teacher @20k con `T_D=0,6` @20k (None-E2E H 0,6006) e supervised matched (0,5734). Valutazione finale separata `--eval-only`, GT `datasets/evaluation/gt_hiertext_fixed.zip` SHA-256 `590ea3831bc01997b50846eb848b4c9e8fda0e19413a4ba3e51feb51236ca327`, modalità float e lessico off. Obiettivo di sviluppo 0,62.

**PREFLIGHT VERIFICATO.** Iterazioni @6001–6040 concluse con codice 0 e checkpoint @6040. Loss finite, due tile unlabeled per step, mediana di candidati sopra soglia CTC pari a 8,5 al primo riepilogo e 4,5 al termine. Picco CUDA registrato 4.049 MiB. Dal confronto dello stato AdamW nel checkpoint sorgente e in quello finale risultano 33 aggiornamenti effettivi per 356 parametri. Sette iterazioni sono state saltate da AMP. Velocità riportata dal timer 3,78 s/iter.

**COMPLETATO.** Training da @6001 a @20000, 18:25:21, terminato alle 11:31 Europe/London del 2026-11-26. Picco CUDA 4.056 MiB. Verificati 13.984 step AdamW su 14.000 iterazioni tramite confronto degli stati optimizer. Output `output/R50/hiertext/Finetune/semi_0.5s/tile_aware_td06_ratio12_seed42_20k_from6k_20261125`. Log `logs/hiertext_tile_aware_td06_ratio12_seed42_20k_from6k_20261125.log`.

**RISULTATO VERIFICATO.** La valutazione `--eval-only` del teacher @20000 è terminata alle 12:24 Europe/London. Detection P/R/H `0,9473/0,6954/0,8021` e None-E2E P/R/H `0,7132/0,5236/0,6039`. Rispetto al SemiETS 1:1 @20k, precisione E2E +0,70 punti percentuali, recall +0,11 e H +0,33. Rispetto al supervised matched, H +3,05. La Detection H è inferiore di 0,19 punti rispetto al SemiETS 1:1. Protocollo fixed+float, score >0,40; 134.986 predizioni post-NMS, 131.999 valide e 2.987 scartate per geometria.

**ARTEFATTI.** `model_final.pth` contiene model, optimizer, scheduler e `iteration=20000`. SHA-256 `db5b7ffea87f15bb4e8cb062f2e7b5b670b1dc3502401fb2f3faf67355c554d0`. Output di valutazione nella directory con suffisso `_eval`. SHA-256 predizioni `52a04f2d38fd3f4065d5df5f19e904c658e3d36d774e372cd120bd2fdc80d14b`, report geometria `fe2a29b93bdeed9a41602871a0fa752add50d26542096091460d379e3614ab40`.

### Confronto della pipeline HierText con SemiETS originale (2026-11-26)

**VERIFICATO.** Riferimento locale `upstream/main` di `https://github.com/DrLuo/SemiETS` al commit `fe1bf7e57e4236b5ca1464c3be44eea86eb2ef57`. Confronto diretto degli alberi Git e della worktree locale su `b19d0bb`. La storia importata non ha un merge base con upstream. Sono inclusi i file locali ancora non tracciati e il config effettivo salvato nel run `tile_aware_td06_ratio12_seed42_20k_from6k_20261125`.

| Fase | SemiETS originale | Adattamento HierText attivo nel run 1:2 |
|---|---|---|
| Preparazione dati | Dataset di text spotting registrati e in formato COCO-testuale con Bézier | `tools/convert_hiertext.py` appiattisce paragrafi e linee fino alla parola, converte i vertici in pixel e approssima i due lati con Bézier cubiche. `adet/data/datasets/text.py` campiona 25 punti e ricava boundary e centrolinea. `VOC_SIZE=96` riusa un formato già supportato da upstream, ad esempio su CTW1500. |
| Split, loader e crop | Il loader SSL decide il tag dal suffisso del file e scarta gli esempi train senza oggetti. Il mapper non prevede il tiling HierText | Registrazione in `adet/data/builtin.py`. I JSON effettivi contengono 41 immagini labeled con 4.082 annotazioni e 8.240 immagini unlabeled con zero annotazioni. Il loader conserva i record image-only e riconosce i suffissi `unlabel` e `unlabeled`. Il mapper taglia tile 448×448 prima delle augmentation. Nel labeled sceglie un'ancora contenibile se disponibile e conserva le sole annotazioni contenute nella regione valida. Le due viste weak/strong hanno lo stesso crop. Le istanze vuote mantengono i campi geometria e testo. |
| Trasferimento weak → strong | SemiETS proietta i target con la composizione delle matrici delle due viste | La composizione `M_strong @ inv(M_weak)` è quella upstream. Registriamo la traslazione del crop e i fattori di resize effettivi per asse dopo cap e arrotondamento. Il teacher filtra le pseudo-boundary che oltrepassano il margine dei bordi interni. File `adet/data/augmentation.py`, `adet/data/dataset_mapper.py` e `adet/modeling/SemiETS.py`. |
| Criterio pseudo-label | Teacher EMA, CTC, O2M/O2O, SCI/CRC e focal classification | `bd_valid` esclude la loss boundary delle pseudo-geometrie raw invalide e neutralizza la ponderazione geometrica del testo SCI su quei match. Rimangono utilizzabili gli altri target. Loss SSL con rampa da 0 a 0,5 dopo il warm-up, peso no-object 0,1 e hard-mining limitato a 4. Soglie detection/CTC 0,6/0,7, warm-up 1.000 e passaggio O2M→O2O a 5.000. File `adet/modeling/model/losses.py`. |
| Step di training | Forward con entrambi i rami e backward congiunto tramite trainer Detectron2. Rapporto 1:2 già nei config 0,5% Total-Text e CTW1500 | Dopo la ripresa da @6k, un backward supervised e due backward SSL sequenziali su pagine diverse, media dei due gradienti SSL, una chiamata AMP all'optimizer per step. Opzioni di `tools/train_semi.py` e config ratio12. Picco misurato 4.056 MiB sulla RTX 3070. |
| Inferenza e valutazione | Caricamento per immagine e dispatch dell'evaluator per dataset supportato, senza HierText | Tile 448×448 con overlap 25%. Rimozione predizioni a ridosso del bordo interno (8 px), traslazione a coordinate globali, NMS poligonale per pagina a IoU 0,5. Adattatore HierText per l'evaluator word-level di SemiETS. GT fixed preserva le coordinate storiche e converte 32.952 trascrizioni vuote in `###`. Modalità float con esclusione dei poligoni raw invalidi, soglia detection 0,40 e lessico disabilitato. File `adet/data/hiertext_tiling.py`, `adet/evaluation/text_evaluation_all.py`, `adet/evaluation/hiertext_geometry.py` e `tools/fix_hiertext_gt_safe.py`. |

**VERIFICATO.** Il percorso usa il detector R50 `TransformerPureDetectorV2`, 100 query e 25 punti, l'EMA teacher, le loss O2M `texts_psa` e O2O SCI/CRC di SemiETS con le estensioni di robustezza descritte sopra. `TextEvaluator.pnt_to_polygon` mantiene la serializzazione upstream dei due lati. `make_valid_poly` può cambiare l'IoU calcolata da operazioni di geometria, come lo spotting NMS, e serve anche alla conversione iniziale. Le coordinate raw esportate per il punteggio finale seguono la policy float. Nel config del miglior run lo scarto integrale delle pseudo-istanze per boundary invalida, lo skip dei batch senza pseudo e i due pesi per confidence sono disabilitati. Il consenso CTC è uno screening separato. `bezier_float` è una modalità diagnostica.

**EVIDENZA SPERIMENTALE.** Sullo stesso supervised @1999, GT fixed più float portano H 0,2366→0,2677. Questo è un effetto del protocollo di valutazione. Con 100 query il tetto oracle teorico full-image copre il 70,97% delle parole care in validation. Sul protocollo tiled a @20k, i run con soglia detection 0,4 e 0,6 ottengono rispettivamente 0,5603 e 0,6006. Il run 1:2 con backward sequenziale ottiene 0,6039 contro 0,6006 del confronto 1:1 con la stessa sorgente @6k e 0,5734 del supervised matched. Il contributo isolato delle singole correzioni di mapper, loss ed evaluator non è stimato da questi run.

### Materiali di consegna (2026-12-06)

**VERIFICATO.** Risultati riportati in [risultati.csv](risultati.csv) e verificati contro il log finale. [RIPRODUZIONE.md](RIPRODUZIONE.md) descrive ambiente, dati, hash e replica dalle tre configurazioni supervised, SemiETS 1:1 e 1:2. [Relazione](consegna/relazione.pdf) e [slide](consegna/presentazione.pdf) espongono il confronto con upstream. La Tabella 1 del paper SemiETS è stata consultata direttamente per i riferimenti Total-Text e CTW1500.

**VERIFICA DI DISTRIBUZIONE.** Il codice estratto in una directory temporanea ha superato i 28 test usando l'ambiente installato e una copia temporanea dell'estensione `adet._C`. Il pacchetto sorgente è privo dell'estensione binaria e il README indica come compilarla. Verificati anche i quattro SHA-256 dei metadati. I pesi già disponibili nel workspace restano identificati dal manifest e separati dal pacchetto sorgente.


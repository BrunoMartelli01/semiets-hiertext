# Riepilogo degli esperimenti su HierText

Tutti i punteggi riguardano il ramo **teacher EMA** valutato sulla validation di HierText (1.724 immagini, 177.313 parole leggibili) a livello di parola, senza lessico (`None-E2E`) e con soglia di inferenza 0,40. I dati grezzi sono anche in [risultati.csv](risultati.csv).

## 1. Effetto del protocollo di valutazione (stesse predizioni)

Sul checkpoint supervised a pagina intera (iterazione 1999, 131.563 predizioni fisse):

| GT / post-processing poligoni | Poligoni validi tenuti | None-E2E P | None-E2E R | None-E2E H |
|---|---:|---:|---:|---:|
| GT legacy (regioni ignore vuote) + cast a intero (`legacy`) | 100.456 | 0,3659 | 0,1748 | 0,2366 |
| GT corretto (`###`) + cast a intero (`legacy`) | 100.456 | 0,3782 | 0,2063 | 0,2670 |
| GT corretto (`###`) + coordinate `float` | 108.905 | 0,3609 | 0,2127 | **0,2677** |
| GT corretto (`###`) + riparazione Bézier (`bezier_float`) | 128.612 | 0,3206 | 0,2220 | 0,2624 |

Tutti gli esperimenti successivi adottano `gt_hiertext_fixed.zip` (SHA-256 `590ea383...`) e politica `float`.

## 2. Pagina intera vs tiling 448x448

| Configurazione (teacher) | Iter | Det. H | None-E2E P | None-E2E R | None-E2E H |
|---|---:|---:|---:|---:|---:|
| Supervised (full-image) | 1999 | 0,5828 | 0,3609 | 0,2127 | 0,2677 |
| SemiETS 1:1 (full-image, SSL 2,0) | 1999 | 0,5785 | 0,3517 | 0,2174 | 0,2687 |
| SemiETS `bd_valid` (full-image) | 14999 | 0,5360 | 0,2803 | 0,1894 | 0,2261 |
| Supervised (tiled 448x448) | 6000 | 0,8184 | 0,6441 | 0,5260 | 0,5791 |
| SemiETS 1:1 T_D=0,4 (tiled 448x448) | 6000 | 0,8220 | 0,6381 | 0,5296 | 0,5788 |
| SemiETS 1:1 T_D=0,6 (tiled 448x448) | 6000 | 0,8113 | 0,6743 | 0,5192 | 0,5866 |

A pagina intera le 100 query per input pongono un tetto teorico del 70,97% sulle parole leggibili della validation e tengono bassa la risoluzione del testo minuto. Il passaggio ai tile 448x448 fa salire subito H end-to-end oltre 0,57 anche sul solo supervised.

## 3. Confronto principale a 20.000 iterazioni (protocollo a tile)

| Configurazione (teacher tiled @20k) | Det. P | Det. R | Det. H | None-E2E P | None-E2E R | None-E2E H |
|---|---:|---:|---:|---:|---:|---:|
| Supervised | 0,9092 | 0,7381 | 0,8148 | 0,6399 | 0,5194 | 0,5734 |
| SemiETS 1:1 (T_D=0,4, T_R=0,7) | 0,8342 | 0,7962 | 0,8147 | 0,5737 | 0,5476 | 0,5603 |
| SemiETS 1:1 (T_D=0,6, T_R=0,7) | 0,9454 | 0,6994 | 0,8040 | 0,7062 | 0,5225 | 0,6006 |
| SemiETS 1:2 (T_D=0,6, T_R=0,7) | 0,9473 | 0,6954 | 0,8021 | 0,7132 | 0,5236 | **0,6039** |

- Con la soglia originale `T_D=0,4`, le pseudo-detection rumorose fanno calare la precisione end-to-end e portano SemiETS sotto il supervised (-1,31 punti).
- Portando `T_D` a `0,6`, SemiETS 1:1 supera il supervised di **+2,72 punti** (0,6006 vs 0,5734).
- Passando al rapporto 1:2 dallo stesso checkpoint a 6k iterazioni con backward sequenziali (`SplitBackwardAMPTrainer`, picco 4.056 MiB su RTX 3070), il teacher raggiunge **0,6039** (**+3,05 punti** sul supervised, **+0,33** su SemiETS 1:1).

## 4. Varianti aggiuntive provate (non adottate)

| Variante | Iter | Det. H | None-E2E P | None-E2E R | None-E2E H | Esito |
|---|---:|---:|---:|---:|---:|---|
| Curriculum T_D=0,7 da @20k | 30000 | 0,6698 | 0,8186 | 0,4264 | 0,5608 | Soglia troppo rigida, crollo del recall |
| Pesi continui per confidenza da @20k | 25000 | 0,8058 | 0,7041 | 0,5238 | 0,6007 | Sostanzialmente fermo (+0,01 punti) |
| Dual-confidence da zero | 20000 | 0,8255 | 0,6497 | 0,5374 | 0,5882 | Migliora la detection ma introduce troppe trascrizioni errate |

Tutte le prove principali usano un singolo seed (`SEED=42`) e lo stesso split labeled da 41 immagini; l'analisi dettagliata e i limiti metodologici sono discussi in [consegna/relazione.pdf](consegna/relazione.pdf).

# Scaletta d'esame (15 minuti)

| Tempo | Slide | Cosa dire |
|---|---|---|
| 0:00-0:40 | 1 | Presentare l'obiettivo, il budget di 41 immagini labeled e il risultato finale 0,6039. |
| 0:40-2:00 | 2 | Spiegare che una query produce al massimo una parola per input: 70,97% è il tetto teorico di copertura sulla validation a pagina intera. |
| 2:00-3:25 | 3 | Seguire il passaggio da gerarchia a parola e da poligono a due Bézier. Motivare il JSON image-only per il ramo unlabeled. |
| 3:25-5:00 | 4 | Indicare il crop comune, la composizione weak -> strong e la differenza tra fattori nominali e resize effettivo. Descrivere la ricomposizione in coordinate pagina. |
| 5:00-6:20 | 5 | Spiegare perché una boundary può auto-intersecarsi e cosa viene mascherato. Distinguere le soglie detection e CTC. |
| 6:20-7:40 | 6 | Usare lo stesso checkpoint per mostrare l'effetto del bug do-not-care e del cast a intero. Definire None-E2E e il GT corretto. |
| 7:40-9:10 | 7 | Mostrare che i gradienti dei tile SSL si accumulano prima di un singolo step di AdamW. Il rapporto 1:2 è già presente nei config originali, l'accumulo sequenziale lo rende eseguibile su 8 GB. |
| 9:10-11:05 | 8 | Confrontare supervised e SemiETS 1:1, poi il margine aggiuntivo dell'1:2. Far notare che la Detection H cala leggermente mentre la None-E2E H sale. |
| 11:05-12:50 | 9 | Riassumere la perdita di recall con T_D=0,7 e l'analisi sull'accordo tra due viste. Nel dual-confidence solo il 31,2% delle nuove parole localizzate ha il testo corretto. |
| 12:50-14:15 | 10 | Separare l'effetto dell'evaluator, il salto dovuto al tiling e il contributo effettivo dell'SSL. Contestualizzare il confronto con Total-Text e CTW1500. |
| 14:15-15:00 | 11 | Chiudere con le modifiche principali e richiamare i comandi di riproduzione. |

La slide 12 è di riserva per le domande.

## Domande da preparare

- **Perché non aumentare le query?** Il tiling riduce la densità per input e conserva la compatibilità con il detector e i pesi pre-addestrati a 100 query.
- **Perché la loss del testo resta attiva con una boundary invalida?** La maschera riguarda contorno e peso geometrico SCI; l'affidabilità del testo è regolata dal filtro CTC.
- **Quale parte del guadagno viene dall'SSL?** Il confronto pulito è 57,34 vs 60,39 a budget nominale e protocollo a tile uguali; il salto rispetto al full-image combina preprocessing, training e inferenza.
- **Il rapporto 1:2 spiega da solo il +0,33?** Il run cambia anche backward e media della loss per tile, e con un solo seed non si stima la varianza.
- **Come si ripete la prova?** Configurazioni, hash dei metadati e dei pesi sono documentati: si può rivalutare direttamente lo stesso teacher oppure rilanciare la continuazione dal checkpoint a 6k con `tools/reproduce_hiertext.sh`.

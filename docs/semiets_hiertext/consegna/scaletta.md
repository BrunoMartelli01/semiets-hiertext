# Scaletta d'esame, 15 minuti

| Tempo | Slide | Cosa dire |
|---|---|---|
| 0:00–0:40 | 1 | Presentare la domanda, il budget di 41 immagini labeled e il risultato 0,6039. |
| 0:40–2:00 | 2 | Spiegare che una query produce al massimo una parola per input. Il 70,97% è il tetto teorico di copertura della validation full-image. |
| 2:00–3:25 | 3 | Seguire il passaggio da gerarchia a parola e da poligono a due Bézier. Motivare il JSON image-only per il ramo unlabeled. |
| 3:25–5:00 | 4 | Indicare il crop comune, la composizione weak→strong e la differenza tra fattori nominali e resize effettivo. Descrivere il ritorno alle coordinate di pagina. |
| 5:00–6:20 | 5 | Spiegare perché una boundary può auto-intersecarsi e cosa viene mascherato. Distinguere le soglie detection e CTC. |
| 6:20–7:40 | 6 | Usare lo stesso checkpoint per raccontare il bug do-not-care e il cast a intero. Definire None-E2E e il GT fisso. |
| 7:40–9:10 | 7 | Mostrare che i gradienti dei tile SSL si accumulano prima di un optimizer step. Il rapporto 1:2 è già upstream, la nostra implementazione seriale consente il run a 8 GiB. |
| 9:10–11:05 | 8 | Leggere prima supervised e SemiETS 1:1, poi il guadagno aggiuntivo 1:2. Far notare che la H detection cala mentre la H end-to-end sale. |
| 11:05–12:50 | 9 | Riassumere la perdita di recall a 0,7 e l'audit dell'accordo tra due viste. Nel dual-confidence, solo il 31,2% delle nuove parole localizzate in esclusiva ha il testo corretto. |
| 12:50–14:15 | 10 | Separare l'effetto evaluator, il cambio di protocollo tiled e la differenza SSL osservata. Contestualizzare il confronto con Total-Text e CTW1500. |
| 14:15–15:00 | 11 | Chiudere con le modifiche principali e richiamare la documentazione di replica. |

La slide 12 è una riserva per le domande.

## Domande da preparare

- **Perché non aumentare le query?** Il tiling riduce la densità per input e conserva la compatibilità con il detector e i checkpoint a 100 query.
- **Perché la loss del testo resta attiva con una boundary invalida?** La maschera riguarda contorno e ponderazione geometrica SCI. Il filtro CTC decide l'affidabilità del testo.
- **Quale parte del guadagno è SSL?** Il confronto più informativo è 57,34 vs 60,39 a budget nominale e protocollo tiled uguali. Il salto dal full-image combina preprocessing, training e valutazione.
- **Il 1:2 spiega da solo +0,33?** Il run cambia anche backward e normalizzazione per tile. Un solo seed non misura la varianza.
- **Com'è ripetibile la prova?** Hash e config congelati, checkpoint dello stesso teacher per rivalutare e checkpoint a 6k con optimizer e scheduler per ripetere la continuazione.

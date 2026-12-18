# Attribuzione dei metadati

I manifest e le annotazioni convertite del pacchetto metadati derivano da [HierText](https://github.com/google-research-datasets/hiertext), Shangbang Long, Siyang Qin, Dmitry Panteleev, Alessandro Bissacco, Yasuhisa Fujii e Michalis Raptis, *Towards End-to-End Unified Scene Text Detection and Layout Analysis*, CVPR 2022.

Modifiche della derivazione: estrazione delle parole dal formato gerarchico, conversione delle geometrie in Bézier e dei testi in token, split 0,5% labeled e unlabeled image-only, generazione del ground truth word-level con marcatori do-not-care. Il pacchetto non contiene immagini.

Le annotazioni derivate sono distribuite secondo [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) come le annotazioni di partenza. Il testo della licenza accompagna il pacchetto in `datasets/hiertext/LICENSE`.

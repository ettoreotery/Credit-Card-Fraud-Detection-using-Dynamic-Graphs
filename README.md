# Credit Card Fraud Detection using Dynamic Graphs

Codice della tesi magistrale *DyGFormer for Credit Card Fraud Detection in Continuous-Time Dynamic
Graphs* (Data Science for Economics, Università degli Studi di Milano, A.A. 2025/2026).

Ogni transazione è un arco con marca temporale fra una carta e un esercente, e il compito è
classificare l'arco come frode o no. È un task di **edge classification** su grafi dinamici a tempo
continuo, assente dalla libreria di partenza: qui viene implementato e usato per confrontare
DyGFormer, TGN, TGAT, GraphMixer e una baseline GBDT sul dataset IBM Credit Card Transactions.

La tesi completa è in [`Ettore_Oteri_thesis.pdf`](Ettore_Oteri_thesis.pdf).

## Struttura

```
.
├── dyglib/                    codice originale di DyGLib
├── code/                      codice scritto per questa tesi
└── Ettore_Oteri_thesis.pdf    la tesi
```

### `dyglib/`

I backbone temporali e le utility di
[DyGLib](https://github.com/yule-BUAA/DyGLib) (Yu et al., *Towards Better Dynamic Graph Learning:
New Architecture and Unified Library*, NeurIPS 2023), riorganizzati in un package:

| File | Origine in DyGLib |
|---|---|
| `models/` (CAWN, DyGFormer, GraphMixer, MemoryModel, TCL, TGAT, modules) | `models/` |
| `data/loader.py` | `utils/DataLoader.py` |
| `data/sampling.py` | `utils/utils.py` (campionamento dei vicini) |
| `training/helpers.py` | `utils/utils.py` (seed, ottimizzatore, utility) |
| `training/early_stopping.py` | `utils/EarlyStopping.py` |

Il codice è quello originale. Le uniche modifiche, oltre agli import, sono due:

- **`max_neighbors`** in `NeighborSampler` (`data/sampling.py`) e nella sua chiamata da
  `models/DyGFormer.py`: DyGFormer recupera solo le ultime `L - 1` interazioni di ogni nodo, le
  sole che la sequenza in input conserva. Il risultato è identico; cambia solo il lavoro svolto.
- **`torch_load_trusted`** in `training/helpers.py`, usata da `training/early_stopping.py`: da
  PyTorch 2.6 `torch.load` rifiuta per default i checkpoint che contengono oggetti numpy.

Non sono inclusi EdgeBank, il campionamento dei negativi e gli script di link prediction e node
classification, che questo task non usa.

### `code/`

```
code/
├── paths.py               percorsi del progetto, indipendenti dalla working directory
├── dataset/
│   ├── preprocess_ibmcards.py   converte il CSV IBM nel formato DyGLib
│   └── edge_classification.py   split cronologico train / validation / test
├── models/
│   ├── edge_classifier.py       testa di classificazione dell'arco
│   └── factory.py               costruzione del backbone dalla configurazione
├── training/config.py     argomenti da riga di comando
├── evaluation/            metriche per dati sbilanciati e valutatore
├── experiments/
│   ├── train_edge_classification.py   training dei modelli a grafo
│   ├── train_gbdt_baseline.py         baseline GBDT su feature aggregate causali
│   ├── verify_temporal_leakage.py     controlli di leakage temporale
│   ├── select_best_config.py          selezione degli iperparametri su validation
│   ├── collect_results.py             tabella riassuntiva, media sui seed
│   ├── compare_models.py              confronto fra modelli con bootstrap appaiato
│   ├── predict.py                     inferenza da un checkpoint salvato
│   └── run_status.py                  stato delle run del protocollo
├── scripts/               esecuzione del protocollo in locale e su GPU remota
├── notebooks/             notebook per l'esecuzione su Kaggle
└── results/metrics/       metriche di tutte le run riportate nella tesi
```

## Avvio rapido

```bash
pip install -r requirements.txt
```

Scaricare il dataset **IBM Credit Card Transactions** (`card_transaction.v1.csv`) e metterlo in
`data/raw/ibm/`. È distribuito nel repository [TabFormer](https://github.com/IBM/TabFormer) di IBM
(Padhi et al., ICASSP 2021), da cui qui si prendono solo i dati.

```bash
python code/dataset/preprocess_ibmcards.py --start 2019-08 --end 2019-10 --name ibmcards_3m
python code/experiments/train_edge_classification.py --dataset_name ibmcards_3m --model_name DyGFormer --gpu -1
python code/experiments/train_gbdt_baseline.py --dataset_name ibmcards_3m
python code/experiments/verify_temporal_leakage.py --dataset_name ibmcards_3m
python code/experiments/collect_results.py
```

Il protocollo completo della tesi (ricerca degli iperparametri, 5 seed, ablation e baseline) è in
`code/scripts/run_cloud.sh`.

## Attenzione ai dati

Il dataset è sintetico e contiene due artefatti che alterano i risultati se ignorati: le label di
frode si fermano il **2019-10-27**, e il tasso di frode della domenica è **75 volte** più basso di
quello del venerdì. Il converter li gestisce con `--cutoff` e `--drop-dow`. L'analisi completa è
nella sezione 3.2 della tesi.

## Licenza

MIT. Il codice in `dyglib/` è di Yu Le (2023) e mantiene la sua nota di copyright, riportata in
[LICENSE](LICENSE) insieme a quella del codice in `code/`.

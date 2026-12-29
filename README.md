# BBC News Document Classification — Reproducible MLOps Chain

**Author:** Nguyễn Như Duy (2540044) · **Report:** [`report/report.pdf`](report/report.pdf)

End-to-end, reproducible MLOps pipeline for multi-class BBC news topic classification (`business`, `entertainment`, `politics`, `sport`, `tech`) built with **Git**, **Hydra**, **DVC**, **MLflow**, and **Pandera**.

## Repository Structure

```text
├── conf/                       # Hydra configuration tree (zero hardcoded parameters)
│   ├── config.yaml             # Top-level defaults, seed, paths, data split, MLflow URI
│   ├── validation/default.yaml # Pandera schema rules and validation report paths
│   ├── preprocessing/          # default.yaml, lemmatize.yaml, stem.yaml
│   ├── features/tfidf.yaml     # CountVectorizer + TfidfTransformer hyperparameters
│   ├── model/                  # logreg.yaml, naive_bayes.yaml, lstm.yaml
│   ├── evaluate/default.yaml   # Quality gate threshold and word cloud settings
│   └── bert.yaml               # Settings of the standalone BERT benchmark
├── data/
│   └── raw/bbc-text.csv.dvc    # DVC pointer for the raw dataset (CSV excluded from Git)
├── legacy/                     # Original unstructured scripts (Main_ML.py, Main_DL.py)
├── report/
│   ├── figures/                # Architecture & sweep comparison figures
│   ├── report.tex              # LaTeX source for technical evaluation report
│   └── report.pdf              # Compiled PDF report (Chapters 1-7)
├── reports/
│   ├── metrics/                # DVC metrics (cache: false) for each model + comparison.json
│   ├── plots/                  # Confusion matrices, model comparison, word clouds, LSTM curves
│   ├── validation_report.json  # Pandera gate status report
│   └── error_analysis.csv      # Misclassified test samples across models
├── src/
│   ├── validate.py             # Stage 1: Pandera schema validation gate
│   ├── prepare.py              # Stage 2: Configurable cleaning, normalization, stratified split
│   ├── features.py             # Stage 3: Train-only TF-IDF feature engineering
│   ├── train.py                # Stage 4: Hydra + MLflow training (LogReg, MNB, PyTorch BiLSTM)
│   ├── evaluate.py             # Stage 5: Aggregate comparison, plots, error analysis, quality gate
│   ├── train_bert.py           # Optional standalone BERT benchmark outside the DVC pipeline
│   ├── models/lstm_net.py      # PyTorch 1-layer BiLSTM architecture & vocabulary encoder
│   └── utils/                  # Hydra/Python 3.14 helpers, deterministic seeding, Git+DVC+MLflow tracking
├── tests/                      # Pytest unit and smoke tests
├── docker-compose.yml          # Optional containerized MLflow Tracking Server
├── dvc.yaml & dvc.lock         # DVC pipeline definition and pinned dependency lockfile
├── pyproject.toml              # Package metadata and pinned dependency versions
└── requirements.txt            # Pinned pip requirements
```

## Quickstart: Rebuild Everything from Scratch

### 1. Clone the repository and install the environment

```bash
git clone https://github.com/duynhu586/bbc-news-mlops.git
cd bbc-news-mlops
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
```

Download required NLTK corpora (if not already present locally):

```bash
python -c "import nltk; [nltk.download(c) for c in ('stopwords', 'wordnet', 'omw-1.4')]"
```

### 2. Start MLflow (or rely on the automatic local fallback)

Option A — local MLflow Tracking Server:

```bash
python -m mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000 --workers 1
```

Option B — Docker Compose:

```bash
docker compose up -d
```

If no server is reachable at `http://127.0.0.1:5000`, `src/utils/tracking.py` automatically falls back to `sqlite:///mlflow_fallback.db` so `dvc repro` never fails.

### 3. Restore the data from the DVC remote

The data and trained models are not stored in Git. They are attached to the [`final` GitHub Release](https://github.com/duynhu586/bbc-news-mlops/releases/tag/final) as `MlDlApp_dvc_remote.zip` (about 82 MB). Run this from the repository root to download it and unzip it next to the repository (or do both by hand):

```bash
python -c "import urllib.request, zipfile; f = urllib.request.urlretrieve('https://github.com/duynhu586/bbc-news-mlops/releases/download/final/MlDlApp_dvc_remote.zip', '../MlDlApp_dvc_remote.zip')[0]; zipfile.ZipFile(f).extractall('..')"
```

Then point DVC to the unzipped `MlDlApp_dvc_remote` folder (saved in `.dvc/config.local`, ignored by Git) and pull:

```bash
python -m dvc remote add -d --local local_remote ../MlDlApp_dvc_remote
python -m dvc pull
```

> **Note on BERT weights:** Pretrained Transformer/BERT checkpoints (~440 MB) are intentionally excluded from the DVC pipeline and DVC remote archive to keep the reproducible bundle lightweight (about 110 MB). See `src/train_bert.py` for a standalone script outside `dvc.yaml`. BERT was not fine-tuned for this project: `--log-reference` only records the 99.60% given in the assignment.

### 4. Rebuild the pipeline and models

```bash
python -m dvc repro
```

After `dvc pull`, everything is already up to date, so DVC skips all stages. To retrain from scratch (about 10 minutes on CPU, mostly the LSTM):

```bash
python -m dvc repro -f
```

View metrics and DAG:

```bash
python -m dvc dag
python -m dvc metrics show
```

## Hydra Overrides, Multirun Sweeps, and DVC Experiments

Run a single model override from the CLI:

```bash
python src/train.py model=logreg model.C=2.0
```

Run a Hydra hyperparameter sweep (all runs logged to MLflow with Git + DVC tags):

```bash
python src/train.py --multirun model=logreg model.C=0.5,1.0,2.0,5.0
python src/train.py --multirun model=naive_bayes model.alpha=0.05,0.1,0.5,1.0
```

Run a selective DVC experiment (reruns only the affected stage and downstream `evaluate`):

```bash
python -m dvc exp run -n exp-logreg-C5 -S conf/model/logreg.yaml:C=5.0
python -m dvc exp show
```

## Switching Data Versions (`data-v1` vs `data-v2`)

- **`data-v1`** (tag `data-v1`): Original raw dataset (2,225 rows, includes 99 duplicate articles).
- **`data-v2`** (tag `data-v2`, current `main`): Deduplicated dataset (2,126 unique rows, 0 duplicates).

To roll back to `data-v1` and restore from the remote:

```bash
git checkout data-v1 -- data/raw/bbc-text.csv.dvc
python -m dvc pull data/raw/bbc-text.csv.dvc
```

`dvc pull` downloads the version and checks it out. If it is already in the local cache, `python -m dvc checkout data/raw/bbc-text.csv.dvc` is enough.

To come back to `data-v2`:

```bash
git checkout HEAD -- data/raw/bbc-text.csv.dvc
python -m dvc checkout data/raw/bbc-text.csv.dvc
```

> **Rerunning an older commit:** the tags `baseline` and `data-v2` were made before `src/models/` was tracked in Git. After checking one of them out, run `git checkout cc332d7 -- src/models` before `dvc repro`.

## Tests

```bash
python -m pytest -v
```

## Results Summary (`data-v2`, lemmatization + tuned hyperparameters)

| Model | Test Accuracy | Macro F1 | Notes |
| --- | --- | --- | --- |
| Logistic Regression (`C=5.0`) | **98.31%** | **98.27%** | Best overall; 5-fold CV 97.68% |
| Multinomial Naive Bayes (`alpha=0.1`) | 97.37% | 97.25% | Fast probabilistic baseline |
| 1-Layer BiLSTM (PyTorch) | 93.42% | 93.03% | `dropout=0.2`; sequence model on `data/prepared` |
| BERT (assignment reference) | 99.60% | — | Not trained here; reference value given in the assignment |

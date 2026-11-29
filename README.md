<div align="center">

# 🛡️ ChangeGuard

**A GRU-based assistant that reviews software changes and delivery logs before they reach production.**

[![CI](https://github.com/ranim85/ChangeGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/ranim85/ChangeGuard/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-GRU-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

ChangeGuard tackles two recurring questions of every software delivery pipeline:

1. **"Which of these changes is likely to introduce a bug?"** - a multi-view recurrent model
   (BiGRU + attention over the commit message, GRU over the project's recent change history, change
   metrics) scores every commit, explains which words it focused on, and comments directly on the pull request.
2. **"Did this build / test / delivery run behave normally?"** - a GRU language model of log events,
   trained on normal runs only, flags sessions whose event sequence deviates from learned behaviour
   (including runs that stop early).

Everything is trained and evaluated on **public, real-world data**, packaged as a CLI, a REST API,
a web demo, a Docker image and a GitHub Action.

<p align="center"><img src="docs/images/pr_review_report.png" width="900" alt="ChangeGuard review report"></p>

---

## Contents

- [Key results](#key-results)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Usage: CLI, API, demo, GitHub Action](#usage)
- [Methodology](#methodology)
- [Detailed results](#detailed-results)
- [Project structure](#project-structure)
- [Limitations and next steps](#limitations-and-next-steps)
- [References](#references)

## Key results

| Task | Dataset | ChangeGuard (GRU) | Strongest classical baseline |
|---|---|---|---|
| Bug-inducing change prediction | ApacheJIT, **30,111 unseen commits** (2017-2019) | **ROC-AUC 0.888 · F1 0.614 · MCC 0.518** | Random Forest: AUC 0.856 · F1 0.547 · MCC 0.436 |
| Effort-aware review triage | same | **61 %** of bug-inducing commits found by reviewing 20 % of changed lines | 57 % |
| Log anomaly detection | HDFS, **570,204 sessions** | **Recall 99.4 % · F1 0.902 · false-alarm rate 0.63 %** | - |

- **+12 % F1 and +19 % MCC** over Random Forest on future commits (models trained on 2003-2016 only).
- The **GRU history encoder alone (25k parameters)** already beats every classical baseline (AUC 0.879):
  the recent activity of a project is a strong risk signal.
- **GRU vs LSTM** under identical settings: same accuracy (AUC 0.888 vs 0.890 for change risk, F1 0.902 vs
  0.900 for logs) with **~24 % fewer parameters** for the log model (46.7k vs 61.3k).

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        A[Commit message] --> T[Tokenizer<br/>issue keys, SHAs, URLs normalised]
        B[git diff / history] --> F[git_features.py<br/>14 Kamei change metrics]
        L[Build / test / runtime logs] --> K[Log event keys]
    end
    subgraph ChangeRiskNet
        T --> E[Embedding] --> G1[BiGRU] --> AT[Additive attention]
        F --> M[MLP]
        F --> H[GRU over K previous changes]
        AT --> FU[Fusion MLP]
        M --> FU
        H --> FU --> P[P bug-inducing + explanation]
    end
    subgraph LogKeyGRU
        K --> G2[2-layer GRU<br/>next-event model] --> D{observed event<br/>in top-g?}
        D -- no --> AN[Anomaly + position]
    end
    P --> O[CLI · REST API · Gradio · GitHub PR comment]
    AN --> O
```

## Quick start

```bash
git clone https://github.com/ranim85/ChangeGuard.git && cd ChangeGuard
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build is enough
pip install -e ".[dev,demo]"

pytest -q                    # 23 tests
make demo                    # web UI on http://localhost:7860
```

The trained production models (`artifacts/`, ~3 MB) are versioned, so the demo, API and CLI work right
after cloning. To **reproduce all experiments from scratch** (≈ 15 min on a laptop CPU):

```bash
make data          # ApacheJIT + HDFS sessions + commit messages (treeless git clones)
make train         # 5 neural models + 2 baselines (change risk), GRU and LSTM (logs)
make figures       # regenerates docs/images/*.png and reports/results.md
```

<details>
<summary><b>Step-by-step run guide (without <code>make</code>, Windows notes, troubleshooting)</b></summary>

**Prerequisites:** Python 3.10-3.12, Git. Docker is optional. No GPU needed.

```bash
# 1. Install
python -m venv .venv
source .venv/bin/activate                       # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,demo]" tabulate

# 2. Check
pytest -q                                       # expected: 23 passed

# 3. Demo UI  -> http://localhost:7860
python app/demo.py

# 4. REST API -> http://localhost:8000/docs
uvicorn changeguard.api:app --port 8000

# 5. Score a real repository
git clone https://github.com/apache/commons-cli ../commons-cli
changeguard score --repo ../commons-cli --range HEAD~20..HEAD --markdown report.md

# 6. Full retraining (15-25 min on a laptop CPU)
bash scripts/download_data.sh                   # Windows: run from Git Bash
python -m changeguard.training.train_jit --config configs/jit.yaml
python -m changeguard.training.train_logs --config configs/logs.yaml
python scripts/make_figures.py

#    1-minute smoke run instead of full training
python -m changeguard.training.train_jit --only changeguard_bigru_attn --epochs 1 --limit 3000

# 7. Docker
docker build -t changeguard . && docker run -p 8000:8000 changeguard

# 8. Screenshots (demo and API must be running)
pip install playwright && playwright install chromium
python scripts/take_screenshots.py
```

**Enable the pull-request bot:** in your GitHub repository go to *Settings → Actions → General →
Workflow permissions*, select **Read and write permissions**, then open any pull request: the ChangeGuard
report is posted as a comment after ~2 minutes.

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: changeguard` | activate the virtual env and run `pip install -e .` |
| `No module named tabulate` | `pip install tabulate` |
| `changeguard` command not found (Windows) | `python -m changeguard.cli score ...` |
| Port 7860 / 8000 already in use | `PORT=7861 python app/demo.py` or `uvicorn ... --port 8001` |
| Training is slow or freezes the laptop | `export OMP_NUM_THREADS=2` before training |
| `make` not available (Windows) | use the plain `python` commands above |

</details>

## Usage

### 1. Score commits of any git repository (CLI)

```bash
changeguard score --repo path/to/repo --rev HEAD
changeguard score --repo . --range origin/main..HEAD --markdown report.md --fail-above 0.9
```

ChangeGuard extracts the change metrics from git itself (size, spread, entropy, file history, author
experience), so it works on repositories it has never seen. Output on real `apache/commons-cli` commits:

```text
🔴 e04b9bc2 HIGH   p=0.91  Fix DefaultParser keeping property values across parses (#450)
🔴 dc69e842 HIGH   p=0.80  Fix integer overflow in TextHelpAppendable.indexOfWrap (#437)
🟠 0f561e59 MEDIUM p=0.62  [CLI-354] Fix HelpFormatter wrapped description indent (#439)
🟢 eb84f549 LOW    p=0.01  Javadoc
🟢 48cc477d LOW    p=0.00  Fix typo in action description.
```

### 2. REST API (FastAPI)

```bash
make api            # or: docker build -t changeguard . && docker run -p 8000:8000 changeguard
```

```bash
curl -X POST localhost:8000/v1/changes/score -H "Content-Type: application/json" -d '{
  "message": "HBASE-21234 Rewrite region split procedure and add async retry on failover",
  "metrics": {"la": 950, "ld": 310, "nf": 24, "nd": 9, "ns": 3, "ent": 4.1, "ndev": 6, "age": 4, "aexp": 25}
}'
# {"probability": 0.9607, "level": "HIGH", "threshold": 0.61,
#  "top_tokens": [{"token": "<issue>", "weight": 0.2005}, {"token": "retry", "weight": 0.155}, ...]}

curl -X POST localhost:8000/v1/logs/score -H "Content-Type: application/json" \
  -d '{"keys": [5, 22, 5, 5, 7, 11, 9]}'
```

Interactive documentation at `http://localhost:8000/docs`:

<p align="center"><img src="docs/images/api_swagger.png" width="800" alt="Swagger UI"></p>

### 3. Web demo (Gradio)

| Change risk review | Log anomaly detection |
|---|---|
| <img src="docs/images/demo_change_risk.png" alt="Change risk demo"> | <img src="docs/images/demo_log_anomaly.png" alt="Log anomaly demo"> |

### 4. Pull-request bot (GitHub Actions)

[`.github/workflows/changeguard-review.yml`](.github/workflows/changeguard-review.yml) runs on every pull
request, scores each new commit and posts (and keeps updated) a single review comment like the report shown
at the top of this page. A second workflow ([`ci.yml`](.github/workflows/ci.yml)) runs lint and tests, then
builds the Docker image and smoke-tests the API.

Real comment posted by the bot on a pull request of this repository:
<p align="center"><img src="docs/images/github_pr_comment.png" width="800" alt="ChangeGuard bot on a real pull request"></p>

## Methodology

### Change risk prediction (just-in-time defect prediction)

| | |
|---|---|
| **Data** | [ApacheJIT](https://github.com/hosseinkshvrz/apachejit) (MSR 2022): 106,674 commits of 15 Apache projects labelled bug-inducing via SZZ + GumTree filtering. Commit messages were added by mining the projects' git histories (100 % matched). |
| **Split** | Official protocol, **strictly chronological**: train 2003-2016 (balanced), validation = most recent 10 % of training, test = all **2017-2019** commits (unbalanced, 19.3 % bug-inducing). No commit from the future is ever seen in training. |
| **Inputs** | (1) message tokens; issue keys, SHAs, URLs, numbers and sign-off lines are normalised to avoid memorising identifiers. (2) 14 Kamei metrics, log-scaled and standardised. (3) the **K = 8 previous changes of the same project** (their metrics + time gaps). Only *features* of past commits are used, never their labels, so there is no label leakage. |
| **Model** | `ChangeRiskNet`: Embedding(64) → BiGRU(64) → additive attention; GRU(64) over history; MLP over metrics; fusion MLP. Dropout 0.3, AdamW, early stopping on validation AUC. |
| **Threshold** | Decision threshold chosen on validation (max F1), never on test. |
| **Metrics** | ROC-AUC, PR-AUC, F1, MCC, plus the **effort-aware** metrics used in industry triage: Recall@20 % effort and P<sub>opt</sub> (changes reviewed in order of risk per changed line). |

### Log anomaly detection

| | |
|---|---|
| **Data** | HDFS log-key sessions ([LogHub](https://github.com/logpai/loghub) HDFS_v1, parsed by the [DeepLog replication](https://github.com/wuyifan18/DeepLog)): 4,855 normal training sessions; test = 553,366 normal + 16,838 anomalous sessions. |
| **Model** | `LogKeyGRU`: 2-layer GRU predicting the next log event from the previous 10. An **end-of-session token** is learned so that aborted runs are detected too (a first version without it only reached 63 % recall). |
| **Unsupervised** | Trained on normal sessions only. The top-g decision rule is selected **without any anomaly label**: the smallest g whose false-alarm rate on held-out normal sessions is ≤ 1 %. |

## Detailed results

<p align="center"><img src="docs/images/jit_benchmark.png" width="950" alt="Benchmark"></p>

| Model (ApacheJIT test 2017-2019) | ROC-AUC | PR-AUC | F1 | MCC | Recall@20 % effort | P<sub>opt</sub> | Params |
|---|---|---|---|---|---|---|---|
| Logistic Regression (metrics) | 0.844 | 0.624 | 0.519 | 0.404 | 0.566 | 0.815 | - |
| Random Forest (metrics) | 0.856 | 0.670 | 0.547 | 0.436 | 0.574 | 0.820 | - |
| GRU (history + metrics) | 0.879 | 0.725 | 0.573 | 0.472 | 0.597 | 0.837 | 25k |
| BiGRU (message only) | 0.779 | 0.453 | 0.466 | 0.325 | 0.577 | 0.824 | 700k |
| BiLSTM + attention (full) | **0.890** | **0.739** | 0.590 | 0.494 | 0.613 | 0.846 | 746k |
| BiGRU, no attention (full) | 0.888 | 0.732 | 0.606 | 0.510 | **0.619** | **0.851** | 716k |
| **ChangeGuard: BiGRU + attention (full)** | 0.888 | 0.732 | **0.614** | **0.518** | 0.610 | 0.846 | 725k |

**Takeaways**

- **History matters most.** A tiny GRU reading the project's last 8 changes beats a Random Forest on
  every metric. The message alone is weak (AUC 0.78), but it adds signal on top of the other views.
- **GRU ≈ LSTM** on this task (differences of ±0.002 AUC are within run-to-run noise for a single seed).
  The GRU is the lighter choice, and the attention variant is kept in production because it
  **explains** its score (which words drove the decision) at no accuracy cost.
- The embedding table accounts for most parameters (vocabulary ≈ 10k tokens). The recurrent parts are small.

<p align="center">
  <img src="docs/images/jit_roc.png" width="430" alt="ROC curves">
  <img src="docs/images/jit_learning_curves.png" width="470" alt="Learning curves">
</p>

**Log anomaly detection (HDFS, 570,204 test sessions)**

| Cell | selected g | Precision | Recall | F1 | False-alarm rate | Params |
|---|---|---|---|---|---|---|
| **GRU** | 5 | 0.826 | **0.994** | **0.902** | **0.63 %** | **46.7k** |
| LSTM | 5 | 0.818 | 1.000 | 0.900 | 0.68 % | 61.3k |

<p align="center"><img src="docs/images/logs_detection.png" width="900" alt="Log detection"></p>

With labels, the best g reaches F1 ≈ 0.94. The reported numbers use only the label-free selection rule,
which is what a real pipeline without labelled incidents could do.

## Project structure

```text
changeguard/
├── src/changeguard/
│   ├── data/            jit.py (ApacheJIT pipeline, history sequences) · logs.py (HDFS sessions)
│   ├── models/          jit_model.py (ChangeRiskNet) · log_model.py (LogKeyGRU)
│   ├── training/        train_jit.py (benchmark + ablations) · train_logs.py
│   ├── evaluation/      metrics.py (AUC, F1, MCC, Recall@effort, Popt)
│   ├── git_features.py  Kamei metrics extracted from any git repository
│   ├── inference.py     predictors used by CLI / API / demo
│   ├── api.py           FastAPI service
│   └── cli.py           `changeguard score ...`
├── app/demo.py          Gradio UI
├── configs/             experiment configs (YAML, every run is config-driven)
├── scripts/             data download, commit-message mining, figures, screenshots
├── tests/               23 unit / integration tests (models, metrics, git features, API)
├── artifacts/           versioned production models (~3 MB)
├── reports/results.md   generated results tables
├── Dockerfile · Makefile · .github/workflows/
```

## Limitations and next steps

- **Single seed.** Differences below ~0.005 AUC between neural variants should not be over-interpreted.
  Next: 5 seeds with confidence intervals.
- **SZZ labels are noisy.** ApacheJIT labels are mined automatically, so they are good for benchmarking
  but imperfect.
- **Domain shift.** The model is trained on Java/Apache projects. Fine-tuning on an organisation's own history
  is expected to help (the training pipeline only needs commit IDs + labels).
- **Next steps:** add diff tokens (code changes) as a fourth view; calibrate probabilities per repository;
  parse raw CI logs (e.g. with Drain) to plug the log model into real build pipelines; feed the reviewer's
  verdicts back as labels (active learning).

## References

1. Keshavarz & Nagappan, *ApacheJIT: A Large Dataset for Just-In-Time Defect Prediction*, MSR 2022.
2. Kamei et al., *A Large-Scale Empirical Study of Just-in-Time Quality Assurance*, IEEE TSE 2013.
3. Hoang et al., *DeepJIT: An End-to-End Deep Learning Framework for Just-in-Time Defect Prediction*, MSR 2019.
4. Du et al., *DeepLog: Anomaly Detection and Diagnosis from System Logs through Deep Learning*, CCS 2017.
5. Cho et al., *Learning Phrase Representations using RNN Encoder-Decoder* (GRU), EMNLP 2014.
6. He et al., *Loghub: A Large Collection of System Log Datasets*, ISSRE 2023.

## License

MIT. Datasets keep their original licences (see the ApacheJIT and LogHub repositories).
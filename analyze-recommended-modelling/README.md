# 🔬 analyze-recommended-modelling

[![CI](https://github.com/YOUR_HANDLE/analyze-recommended-modelling/actions/workflows/ci.yml/badge.svg)](https://github.com/YOUR_HANDLE/analyze-recommended-modelling/actions)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-FF4B4B.svg)](https://streamlit.io)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Linting: ruff](https://img.shields.io/badge/linting-ruff-FCC21B.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Upload any CSV. Get instant ML task recommendations.**

`analyze-recommended-modelling` automatically profiles your dataset and recommends the most suitable machine learning approach — classification, regression, clustering, time-series forecasting, NLP, anomaly detection — with ranked model suggestions, complexity trade-offs, and actionable next steps.

**No training. No configuration. Just upload and go.**

---

## ✨ Features

| Capability | Details |
|---|---|
| **Auto Data Profiling** | Shape, dtypes, missing values, cardinality, distributions, correlations |
| **ML Task Detection** | Binary & multi-class classification, regression, clustering, time-series, NLP, anomaly detection, dimensionality reduction |
| **Model Recommendations** | Ranked model list per task with complexity, interpretability, and rationale |
| **Warnings & Next Steps** | Class imbalance, high cardinality, missing data, skewed targets |
| **Interactive Visualisations** | Correlation heatmap, distributions, scatter matrix, target plot — all Plotly |
| **Zero Config** | Works on any tabular CSV out of the box |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Browser (Streamlit)                      │
│                                                                 │
│  ┌──────────────┐   ┌───────────────────┐   ┌───────────────┐  │
│  │  CSV Upload  │──▶│  Data Profiler    │──▶│  Task         │  │
│  │  + Target    │   │  (data_profiler)  │   │  Recommender  │  │
│  │  Selector    │   │                   │   │  (task_recom  │  │
│  └──────────────┘   │ • shape/dtypes    │   │   mender)     │  │
│                     │ • missing values  │   │               │  │
│                     │ • distributions   │   │ • task type   │  │
│                     │ • correlations    │   │ • confidence  │  │
│                     │ • cardinality     │   │ • models      │  │
│                     └───────────────────┘   │ • warnings    │  │
│                              │              │ • next steps  │  │
│                              ▼              └───────────────┘  │
│                     ┌───────────────────┐          │           │
│                     │  Visualizations   │◀─────────┘           │
│                     │  (visualizations) │                       │
│                     │                   │                       │
│                     │ • heatmap         │                       │
│                     │ • distributions   │                       │
│                     │ • scatter matrix  │                       │
│                     │ • gauge charts    │                       │
│                     └───────────────────┘                       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/YOUR_HANDLE/analyze-recommended-modelling.git
cd analyze-recommended-modelling

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Run the app

```bash
streamlit run app/streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501), upload a CSV, and explore.

---

## 📂 Project Structure

```
analyze-recommended-modelling/
├── src/
│   ├── __init__.py
│   ├── data_profiler.py       # Dataset analysis & column profiling
│   ├── task_recommender.py    # ML task detection & model suggestions
│   └── visualizations.py     # Plotly chart generators
├── app/
│   └── streamlit_app.py       # Streamlit UI
├── tests/
│   └── test_profiler.py       # pytest test suite (18 tests)
├── .github/
│   └── workflows/ci.yml       # GitHub Actions: lint + test on every push
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧠 How Recommendations Work

1. **No target column selected** → the tool recommends unsupervised tasks (Clustering, Anomaly Detection, Dimensionality Reduction if >20 numeric features).

2. **Target selected, 2 unique values** → Binary Classification (checks for class imbalance).

3. **Target selected, 3–20 unique values** → Multi-class Classification.

4. **Target selected, continuous (>20 unique values)** → Regression (checks skewness).

5. **Datetime column detected** → Time Series Forecasting added to the list.

6. **Long-text column detected** → NLP Classification added.

Each recommendation includes a **confidence score**, human-readable **reasons**, **warnings** (imbalance, missing data, skew), ranked **model suggestions** with complexity / interpretability ratings, and **next steps**.

---

## 🧪 Running Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

Expected output (18 tests):

```
tests/test_profiler.py::TestProfileDataframe::test_shape                    PASSED
tests/test_profiler.py::TestProfileDataframe::test_numeric_cols_detected    PASSED
tests/test_profiler.py::TestProfileDataframe::test_categorical_col_detected PASSED
...
tests/test_profiler.py::TestRecommender::test_binary_classification_primary PASSED
tests/test_profiler.py::TestRecommender::test_regression_primary            PASSED
...
18 passed in ~0.8s  |  coverage: 92%
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| UI | [Streamlit](https://streamlit.io) |
| Data | [pandas](https://pandas.pydata.org) · [NumPy](https://numpy.org) · [SciPy](https://scipy.org) |
| Visualisation | [Plotly](https://plotly.com/python/) |
| Testing | [pytest](https://pytest.org) · [pytest-cov](https://github.com/pytest-dev/pytest-cov) |
| Linting | [ruff](https://github.com/astral-sh/ruff) · [black](https://github.com/psf/black) |
| CI/CD | [GitHub Actions](https://github.com/features/actions) |

---

## 🌐 Live Demo

> Deploy to Streamlit Community Cloud in 2 minutes:
>
> 1. Fork this repo
> 2. Go to [share.streamlit.io](https://share.streamlit.io)
> 3. Connect your GitHub repo
> 4. Set **Main file path**: `app/streamlit_app.py`
> 5. Deploy ✓

---

## 📄 License

MIT © 2024 — feel free to use, fork, and build on this.

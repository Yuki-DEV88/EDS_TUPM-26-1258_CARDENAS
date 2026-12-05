# AIP-01 Inference Latency Spikes: Flask Data Analytics App

**Course:** Computer Programming 1, Final Project (TUP Manila, Electronics Engineering)
**Topic ID:** AIP-01, Pillar 8 AI Model Performance Metrics
**Repository name to use:** `EDS_[StudentNumber]_Cardenas`  (fill in your student number)

The app lets a registered user sign in, run a reproducible Python pipeline on a public LLM
inference benchmark, and read statistics, three static graphs and two playable animations.

## Dataset

| Item | Value |
|---|---|
| Name / URL | `rbgo/llm-inference-benchmark`, file `LLM-inference-benchmark-3.csv` <https://huggingface.co/datasets/rbgo/llm-inference-benchmark> |
| Provider | Hugging Face user `rbgo` |
| License | **Not stated.** The dataset page has no dataset card. Confirm with the instructor; for this reason the CSV is not committed. |
| Variables | `Token_Count`, `TTFT`, `Latency`, `Tokens-per-Second`, `output_length`, `input_length`, `Library`, `Model_Name` |
| Units | Not documented. Assumed: seconds (TTFT, Latency), tokens (lengths, counts), tokens/s. Disclosed in the app and must be disclosed in the paper. |
| Notes | No timestamp or request ID (so animation frames are groups, not time). TTFT is the text `Not-Available` for some rows. |
| **Unique filter** | `Model_Name == "Llama-3.1-8B-Instruct"` (set in `analysis/config.py`; **needs instructor approval**) |
| Comparison groups | Short prompt (`input_length` <= 500) vs long prompt (`input_length` >= 1000) |

## Setup

```bash
python -m venv venv
venv\Scripts\activate              # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python download_data.py            # saves data/LLM-inference-benchmark-3.csv
```
If the download fails, open the dataset URL in a browser, download the CSV and put it in `data/`.

### Secret key
The key is read from the `SECRET_KEY` environment variable (or from a local `.env` file, see `.env.example`).
If neither exists, a random key is created once in `instance/secret_key.txt`. Neither is committed.

### Database
The accounts database (`instance/users.db`) is created **empty** on first launch. No accounts are included.

## Run

```bash
python app.py
```
Open <http://127.0.0.1:5000>.

1. **Sign up** (email, password of 8+ characters with a letter and a number).
2. **Sign in**, which opens the protected dashboard.
3. Press **Run analysis** (or **Refresh results**). This regenerates everything in `data/cleaned_data.csv` and `outputs/`.
4. Use **Play / Pause** under each animation. **Sign out** shows the animated confirmation with a link back to sign in.

`python main.py` runs only the pipeline, without the web server.

## What the pipeline does (`analysis/`)

`pipeline.py` (load, standardize, filter, clean), `stats.py` (NumPy statistics and interpretations),
`visuals.py` (graphs and animations). Sample variance/SD (ddof = 1); skewness g1 = m3 / m2^1.5;
outliers by the IQR rule (flagged, not removed); Pearson and Spearman correlation; group comparison.
Nothing is hard-coded: every number comes from the CSV on each run.

Outputs: `outputs/static/` (3 PNG graphs), `outputs/animations/` (2 HTML animations with Play/Pause),
`outputs/tables/` (CSV tables and `results.json`). These are served only to signed-in users.

## Components retained from Activity 10 and new features

> **Fill this in with your own Activity 10 details.** This project follows the required structure
> (`app.py`, `models.py`, `forms.py`, shared `base.html`, Flask-Login, Flask-WTF, Flask-SQLAlchemy/SQLite)
> but was written without access to your Activity 10 code. Merge or replace files with your own as needed.

New in this project: analysis modules, Run analysis action, dashboard and dataset view, methodology page,
protected output routes, animated sign in / sign up / sign out pages.

## Known limitations
* Rows are benchmark configurations, not individual requests; there is no time axis.
* The dataset has no documentation of hardware, load, units or license.
* The unique filter must be approved; results apply only to the filtered rows.
* Tested here: the pipeline (on real rows from the file) and template rendering. Flask-Login / Flask-SQLAlchemy /
  Flask-WTF pages must be checked on your machine (registration, login, logout, protected URLs).

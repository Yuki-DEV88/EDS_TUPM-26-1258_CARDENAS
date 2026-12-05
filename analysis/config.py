"""All project settings in one place (paths, dataset facts, the unique filter, variables)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_FILE = DATA_DIR / "LLM-inference-benchmark-3.csv"      # original, unmodified download
CLEANED_FILE = DATA_DIR / "cleaned_data.csv"                 # final cleaned subset
OUTPUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUTPUT_DIR / "static"
ANIM_DIR = OUTPUT_DIR / "animations"
TABLE_DIR = OUTPUT_DIR / "tables"
RESULTS_FILE = TABLE_DIR / "results.json"

# ---- Project identity ------------------------------------------------------
TOPIC_ID = "AIP-01"
PILLAR = "Pillar 8: AI Model Performance Metrics"
PROJECT_TITLE = ("Inference Latency Spikes: Latency Variation Across LLM Serving "
                 "Libraries and Prompt Lengths")

# ---- Dataset facts (taken from the dataset page and its CSV header) --------
DATASET_NAME = "rbgo/llm-inference-benchmark (file LLM-inference-benchmark-3.csv)"
DATASET_URL = "https://huggingface.co/datasets/rbgo/llm-inference-benchmark"
FILE_URL = ("https://huggingface.co/datasets/rbgo/llm-inference-benchmark/"
            "resolve/main/LLM-inference-benchmark-3.csv")
LICENSE_NOTE = ("No dataset card or license was shown on the dataset page, so the "
                "license is unknown. The CSV is not redistributed with this project; "
                "download it with download_data.py.")

# CSV column -> internal name
COLUMN_MAP = {
    "Token_Count": "token_count",
    "TTFT": "ttft_s",
    "Latency": "latency_s",
    "Tokens-per-Second": "tps",
    "output_length": "output_length",
    "input_length": "input_length",
    "Library": "library",
    "Model_Name": "model",
}
NUMERIC_COLS = ["token_count", "ttft_s", "latency_s", "tps", "output_length", "input_length"]
MISSING_MARKERS = {"not-available"}   # text the dataset uses for a missing TTFT

# ---- Approved unique filter and comparison groups --------------------------
FILTER_MODEL = "Llama-3.1-8B-Instruct"   # applied at Stage 3 (after standardizing)
SHORT_MAX = 500                          # input_length <= 500  -> short-prompt group
LONG_MIN = 1000                          # input_length >= 1000 -> long-prompt group
GROUP_SHORT = f"Short prompt (<= {SHORT_MAX} tokens)"
GROUP_LONG = f"Long prompt (>= {LONG_MIN} tokens)"

# ---- Statistics settings ---------------------------------------------------
DDOF = 1          # sample variance / standard deviation (n - 1)
MIN_ROWS = 10     # fewer cleaned rows than this -> "insufficient data"

# key, label, unit
VARIABLES = [
    ("latency_s", "Latency", "s"),
    ("ttft_s", "Time to first token (TTFT)", "s"),
    ("tps", "Tokens-per-Second", "tokens/s"),
    ("latency_per_token_ms", "Latency per generated token (derived)", "ms/token"),
]
LABELS = {k: (lab, unit) for k, lab, unit in VARIABLES}
LABELS["input_length"] = ("Input length", "tokens")
OUTLIER_VARS = ["ttft_s", "latency_per_token_ms"]
CORR_PAIRS = [("input_length", "ttft_s"), ("input_length", "latency_per_token_ms")]
GROUP_VARS = ["ttft_s", "latency_per_token_ms"]

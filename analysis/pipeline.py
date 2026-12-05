"""Data pipeline: load -> standardize -> filter -> clean -> analyze -> visualize -> export.

Nothing here depends on Flask. Every reported number is computed from the CSV on each run.
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from . import stats, visuals


class PipelineError(Exception):
    """A readable, expected problem (missing file, missing column, empty subset, ...)."""


# ---------------------------------------------------------------------------
# Stage 1: Load
# ---------------------------------------------------------------------------
def load_dataset(path=None):
    path = Path(path or cfg.DATA_FILE)
    if not path.is_file():
        raise PipelineError(
            f"Dataset file '{path.name}' was not found in the data folder. "
            "Run  python download_data.py  (see the README) and try again.")
    try:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)   # keep the original text
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise PipelineError(f"The dataset file could not be read as CSV: {exc}") from exc
    missing = [c for c in cfg.COLUMN_MAP if c not in raw.columns]
    if missing:
        raise PipelineError(f"Required column(s) missing: {missing}. Columns found: {list(raw.columns)}")
    if raw.empty:
        raise PipelineError("The dataset file has a header but no rows.")
    return raw


# ---------------------------------------------------------------------------
# Stage 2: Standardize (types, missing markers, conversion failures)
# ---------------------------------------------------------------------------
def standardize(raw):
    df = raw[list(cfg.COLUMN_MAP)].rename(columns=cfg.COLUMN_MAP).copy()   # raw stays untouched
    for col in ("library", "model"):
        df[col] = df[col].str.strip()
    info = {"missing_marker": {}, "empty_cells": {}, "conversion_failures": {}}
    for col in cfg.NUMERIC_COLS:
        text = df[col].str.strip()
        marker = text.str.lower().isin(cfg.MISSING_MARKERS)
        empty = text.eq("")
        converted = pd.to_numeric(text.mask(marker | empty), errors="coerce")
        info["missing_marker"][col] = int(marker.sum())
        info["empty_cells"][col] = int(empty.sum())
        info["conversion_failures"][col] = int((converted.isna() & ~(marker | empty)).sum())
        df[col] = converted
    return df, info


# ---------------------------------------------------------------------------
# Stage 3: Filter (the approved unique filter)
# ---------------------------------------------------------------------------
def apply_filter(df, model=None):
    model = model or cfg.FILTER_MODEL
    subset = df[df["model"] == model].copy()
    if subset.empty:
        raise PipelineError(
            f"The filter Model_Name == '{model}' kept no rows. "
            f"Models in the file: {sorted(df['model'].dropna().unique())}")
    return subset, {"filter": f"Model_Name == '{model}'", "rows_before": int(len(df)),
                    "rows_after": int(len(subset))}


# ---------------------------------------------------------------------------
# Stage 4: Clean (duplicates, invalid values, derived columns)
# ---------------------------------------------------------------------------
def clean(df):
    info = {"rows_in": int(len(df))}
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)     # exact duplicates of all 8 columns
    info["duplicates_removed"] = int(n0 - len(df))

    rules = {
        "Latency missing or <= 0": df["latency_s"].isna() | (df["latency_s"] <= 0),
        "Token_Count missing or <= 0": df["token_count"].isna() | (df["token_count"] <= 0),
        "Tokens-per-Second missing or <= 0": df["tps"].isna() | (df["tps"] <= 0),
        "input_length or output_length missing or <= 0":
            df["input_length"].isna() | (df["input_length"] <= 0)
            | df["output_length"].isna() | (df["output_length"] <= 0),
        "TTFT < 0": df["ttft_s"] < 0,
        "TTFT > Latency": df["ttft_s"] > df["latency_s"],
    }
    invalid = pd.Series(False, index=df.index)
    info["invalid_reasons"] = {}
    for name, mask in rules.items():
        info["invalid_reasons"][name] = int(mask.sum())
        invalid |= mask
    info["invalid_excluded"] = int(invalid.sum())
    df = df.loc[~invalid].reset_index(drop=True)

    if len(df) < cfg.MIN_ROWS:
        raise PipelineError(
            f"Insufficient data: only {len(df)} valid rows remain after cleaning "
            f"(at least {cfg.MIN_ROWS} are required).")

    # Derived values (not measured): latency per generated token, prompt-length group
    df["latency_per_token_ms"] = df["latency_s"] / df["token_count"] * 1000.0
    df["prompt_group"] = np.select(
        [df["input_length"] <= cfg.SHORT_MAX, df["input_length"] >= cfg.LONG_MIN],
        [cfg.GROUP_SHORT, cfg.GROUP_LONG], default="Unassigned")

    # Informational consistency checks (nothing is changed by these)
    rel = (df["tps"] - df["token_count"] / df["latency_s"]).abs() / df["tps"]
    info["tps_vs_tokens_over_latency_max_rel_diff"] = float(rel.max())
    info["tps_mismatch_over_1pct"] = int((rel > 0.01).sum())
    info["token_count_differs_from_output_length"] = int((df["token_count"] != df["output_length"]).sum())
    info["token_count_below_output_length"] = int((df["token_count"] < df["output_length"]).sum())
    info["missing_after_cleaning"] = {c: int(df[c].isna().sum()) for c in cfg.NUMERIC_COLS}
    info["rows_out"] = int(len(df))
    return df, info


# ---------------------------------------------------------------------------
# Helpers for saving
# ---------------------------------------------------------------------------
def _plain(obj):
    """Make NumPy / pandas values JSON-safe (NaN becomes null)."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------
# Whole pipeline
# ---------------------------------------------------------------------------
def run_pipeline(data_file=None):
    """Run every stage, write all exports, and return the results dictionary."""
    t0 = time.perf_counter()
    warnings = []
    for folder in (cfg.DATA_DIR, cfg.FIG_DIR, cfg.ANIM_DIR, cfg.TABLE_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    raw = load_dataset(data_file)
    std, std_info = standardize(raw)
    subset, filt_info = apply_filter(std)
    cleaned, clean_info = clean(subset)
    res, cleaned = stats.analyze(cleaned)
    text = stats.interpret(res)

    # ---- Stage 6: visualize ---------------------------------------------
    figures = []
    h = cfg.FIG_DIR / "fig1_latency_per_token_histogram.png"
    visuals.graph_histogram(cleaned, res, h)
    out = next(o for o in res["outliers"] if o["key"] == "latency_per_token_ms")
    figures.append({
        "file": h.name, "type": "Histogram",
        "title": "Distribution of latency per generated token",
        "question": "How is per-token latency distributed, and where does the spike region begin?",
        "interpretation": (
            f"Most observations sit near the median; {out['flagged']} of {out['n']} lie above the IQR upper "
            f"fence of {out['upper_fence']:.1f} ms/token." if out.get("flagged") is not None else
            "Too few observations to apply the IQR rule.")})

    b = cfg.FIG_DIR / "fig2_ttft_by_input_length_boxplot.png"
    if visuals.graph_boxplot(cleaned, b):
        figures.append({
            "file": b.name, "type": "Boxplot",
            "title": "TTFT by input length",
            "question": "How does time to first token change as the prompt gets longer?",
            "interpretation": "Each box summarizes the rows that have a TTFT value for that input length; "
                              "rows with TTFT 'Not-Available' are not drawn."})
    else:
        warnings.append("Boxplot skipped: no TTFT values available.")

    s = cfg.FIG_DIR / "fig3_latency_per_token_vs_input_length_scatter.png"
    visuals.graph_scatter(cleaned, res, s)
    corr = next((c for c in res["correlations"] if c["y"] == "latency_per_token_ms"), None)
    figures.append({
        "file": s.name, "type": "Scatter plot",
        "title": "Latency per token vs input length",
        "question": "Does per-token latency rise with input length for every serving library?",
        "interpretation": (f"Spearman rho = {corr['spearman']:.2f} over {corr['n']} rows. Compare the library "
                           "colors at the largest input length to see which ones rise most."
                           if corr and corr["spearman"] is not None else
                           (corr["note"] if corr else ""))})

    animations = []
    a1 = cfg.ANIM_DIR / "anim1_latency_by_library_per_input_length.html"
    visuals.animation_bars(cleaned, a1)
    animations.append({
        "file": a1.name, "title": "Mean latency per token by library, one frame per input length",
        "frame_variable": "input_length (tokens): each frame is one input length (category frames, not time)",
        "reveals": "How the per-token latency of each serving library changes as the prompt grows. "
                   "The y-axis is fixed, so bar heights can be compared between frames."})
    a2 = cfg.ANIM_DIR / "anim2_cumulative_ttft_vs_latency_per_token.html"
    if visuals.animation_cumulative(cleaned, a2):
        animations.append({
            "file": a2.name, "title": "Cumulative TTFT vs latency per token",
            "frame_variable": "input-length stage (tokens): each frame adds the observations whose input "
                              "length is up to that stage (cumulative observation frames, not time)",
            "reveals": "Whether long-prompt observations form a separate high-TTFT / high-per-token-latency "
                       "region. Rows without a TTFT value cannot be plotted. Axes are fixed."})
    else:
        warnings.append("Second animation skipped: fewer than 3 rows have both TTFT and latency.")

    # ---- Stage 8: export --------------------------------------------------
    cleaned.to_csv(cfg.CLEANED_FILE, index=False)
    flag_cols = [c for c in cleaned.columns if c.startswith("flag_")]
    flagged = cleaned[cleaned[flag_cols].any(axis=1)] if flag_cols else cleaned.iloc[0:0]
    cols = ["library", "model", "input_length", "output_length", "token_count",
            "ttft_s", "latency_s", "latency_per_token_ms"] + flag_cols
    flagged[cols].to_csv(cfg.TABLE_DIR / "flagged_outliers.csv", index=False)
    pd.DataFrame(res["descriptive"]).drop(columns=["note"]).to_csv(cfg.TABLE_DIR / "descriptive_statistics.csv", index=False)
    pd.DataFrame(res["correlations"]).to_csv(cfg.TABLE_DIR / "correlations.csv", index=False)
    pd.DataFrame(res["groups"]["rows"]).to_csv(cfg.TABLE_DIR / "group_comparison.csv", index=False)

    stages = [
        {"stage": 1, "name": "Load", "rows_in": len(raw), "rows_out": len(raw),
         "detail": f"All {len(cfg.COLUMN_MAP)} required columns found."},
        {"stage": 2, "name": "Standardize", "rows_in": len(raw), "rows_out": len(std),
         "detail": ("Numeric columns converted. TTFT 'Not-Available' marker -> missing: "
                    f"{std_info['missing_marker']['ttft_s']} rows (whole file). "
                    f"Unparseable values: {sum(std_info['conversion_failures'].values())}.")},
        {"stage": 3, "name": "Filter", "rows_in": filt_info["rows_before"], "rows_out": filt_info["rows_after"],
         "detail": f"Applied after standardizing: {filt_info['filter']}."},
        {"stage": 4, "name": "Clean", "rows_in": clean_info["rows_in"], "rows_out": clean_info["rows_out"],
         "detail": (f"{clean_info['duplicates_removed']} exact duplicates removed; "
                    f"{clean_info['invalid_excluded']} invalid rows excluded; missing TTFT kept (not imputed).")},
        {"stage": 5, "name": "Analyze", "rows_in": clean_info["rows_out"], "rows_out": clean_info["rows_out"],
         "detail": "Descriptive statistics, skewness, IQR outliers, correlation, group comparison (NumPy)."},
        {"stage": 6, "name": "Visualize", "rows_in": clean_info["rows_out"], "rows_out": clean_info["rows_out"],
         "detail": f"{len(figures)} static graphs and {len(animations)} animations from the same cleaned data."},
    ]
    elapsed = time.perf_counter() - t0
    results = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "topic_id": cfg.TOPIC_ID, "project_title": cfg.PROJECT_TITLE,
            "dataset": cfg.DATASET_NAME, "dataset_url": cfg.DATASET_URL,
            "source_file": Path(data_file or cfg.DATA_FILE).name,
            "filter": filt_info["filter"],
            "comparison_groups": [cfg.GROUP_SHORT, cfg.GROUP_LONG],
            "rows_loaded": len(raw), "rows_final": clean_info["rows_out"],
            "processing_seconds": round(elapsed, 3),
            "timing_scope": (f"Wall-clock time of run_pipeline() for {len(raw)} loaded rows: load, standardize, "
                             "filter, clean, analyze, 3 PNG graphs, 2 HTML animations and file export. "
                             "Excludes Flask request handling and browser rendering."),
            "warnings": warnings},
        "stages": stages,
        "standardize": std_info, "filter": filt_info, "cleaning": clean_info,
        "descriptive": res["descriptive"], "outliers": res["outliers"],
        "correlations": res["correlations"], "groups": res["groups"],
        "interpretation": text,
        "preview": cleaned.head(15).to_dict(orient="records"),
        "flagged_rows": flagged[cols].to_dict(orient="records"),
        "figures": figures, "animations": animations,
        "downloads": ["descriptive_statistics.csv", "correlations.csv", "group_comparison.csv",
                      "flagged_outliers.csv"],
    }
    results = _plain(results)
    cfg.RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results

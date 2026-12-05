"""Optional pipeline runner (no web server): python main.py"""
from analysis import PipelineError, run_pipeline

if __name__ == "__main__":
    try:
        r = run_pipeline()
    except PipelineError as exc:
        raise SystemExit(f"Pipeline error: {exc}")
    m = r["meta"]
    print(f"{m['filter']}: {m['rows_loaded']} rows loaded -> {m['rows_final']} analyzed "
          f"in {m['processing_seconds']} s")
    print("Outputs written to outputs/ and data/cleaned_data.csv")

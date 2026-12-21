"""Report held-out inference progress without changing prediction batches."""

from pathlib import Path
from time import monotonic


def window_counts(spec):
    rows = next(spec[key] for key in ("measurements", "wells", "records", "files") if key in spec)
    if spec["source"] == "S02":
        return {Path(row["member"]).stem: row["windows"] for row in rows}
    return {str(row["id"]): row["prediction_windows"] for row in rows}


def report_progress(predict, spec, method, fold):
    """Count predicted windows, including eligible windows with missing truth."""
    source = spec["source"]
    counts = window_counts(spec)
    test = spec["splits"][str(fold)]
    total = sum(counts[name] for name, role in test.items() if role == "test")
    started = None
    next_report = None
    seen = 0
    label = f"{source} {method} fold {fold} held-out inference"

    def measured(model, window, device):
        nonlocal started, next_report, seen
        if started is None:
            started = monotonic()
            next_report = started + 300
            print(f"{label}: 0/{total:,} windows, 0 inference seconds", flush=True)
        prediction = predict(model, window, device)
        seen += len(window.observations)
        now = monotonic()
        if seen >= total or now >= next_report:
            print(f"{label}: {seen:,}/{total:,} windows, {now - started:.0f} inference seconds", flush=True)
            next_report = now + 300
        return prediction

    return measured

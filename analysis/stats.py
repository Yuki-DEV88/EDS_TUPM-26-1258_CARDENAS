"""Statistics (NumPy) and plain-language interpretations built from the computed numbers."""
import numpy as np
import pandas as pd

from . import config as cfg


# ---------------------------------------------------------------------------
# Calculations
# ---------------------------------------------------------------------------
def describe(values, ddof=cfg.DDOF):
    """Descriptive statistics of one variable. Missing values are dropped first.

    Variance / SD use ddof=1 (sample). Skewness is g1 = m3 / m2**1.5 (population
    moments, the same definition as scipy.stats.skew with bias=True).
    """
    x = np.asarray(pd.Series(values).dropna(), dtype=float)
    out = {k: None for k in ("mean", "median", "std", "variance", "min", "max",
                             "range", "q1", "q3", "iqr", "skewness")}
    out["n"] = int(x.size)
    notes = []
    if x.size == 0:
        out["note"] = "No valid observations."
        return out

    q1, q3 = np.percentile(x, [25, 75])
    out.update(mean=float(np.mean(x)), median=float(np.median(x)),
               min=float(np.min(x)), max=float(np.max(x)),
               range=float(np.max(x) - np.min(x)),
               q1=float(q1), q3=float(q3), iqr=float(q3 - q1))

    if x.size > ddof:
        out["std"] = float(np.std(x, ddof=ddof))
        out["variance"] = float(np.var(x, ddof=ddof))
    else:
        notes.append("Too few observations for a sample standard deviation.")

    pop_sd = float(np.std(x))
    if x.size >= 3 and pop_sd > 0:
        out["skewness"] = float(np.mean((x - x.mean()) ** 3) / pop_sd ** 3)
    else:
        notes.append("Skewness not defined (fewer than 3 values or constant variable).")
    out["note"] = " ".join(notes)
    return out


def iqr_outliers(series):
    """IQR rule: flag values below Q1 - 1.5*IQR or above Q3 + 1.5*IQR. Returns (info, mask)."""
    s = pd.Series(series)
    x = s.dropna().to_numpy(dtype=float)
    mask = pd.Series(False, index=s.index)
    if x.size < 4:
        return {"n": int(x.size), "flagged": None, "note": "Fewer than 4 values: IQR rule not applied."}, mask
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (s < lo) | (s > hi)
    mask = mask.fillna(False)
    flagged = int(mask.sum())
    return {"n": int(x.size), "q1": float(q1), "q3": float(q3), "iqr": float(iqr),
            "lower_fence": float(lo), "upper_fence": float(hi),
            "flagged": flagged, "pct": 100.0 * flagged / x.size, "note": ""}, mask


def correlation(df, xcol, ycol):
    """Pearson r and Spearman rho on rows where both values exist."""
    pair = df[[xcol, ycol]].dropna()
    res = {"x": xcol, "y": ycol, "n": int(len(pair)), "pearson": None, "spearman": None, "note": ""}
    if len(pair) < 3:
        res["note"] = "Fewer than 3 complete pairs: correlation not computed."
        return res
    if pair[xcol].nunique() < 2 or pair[ycol].nunique() < 2:
        res["note"] = "One variable is constant: correlation is not defined."
        return res
    x, y = pair[xcol].to_numpy(float), pair[ycol].to_numpy(float)
    res["pearson"] = float(np.corrcoef(x, y)[0, 1])
    rx, ry = pair[xcol].rank().to_numpy(float), pair[ycol].rank().to_numpy(float)
    res["spearman"] = float(np.corrcoef(rx, ry)[0, 1])
    return res


def analyze(df):
    """Run every required analysis on the cleaned, filtered data."""
    df = df.copy()

    descriptive = []
    for key, label, unit in cfg.VARIABLES:
        d = describe(df[key])
        d.update(key=key, label=label, unit=unit)
        descriptive.append(d)

    outliers = []
    for key in cfg.OUTLIER_VARS:
        info, mask = iqr_outliers(df[key])
        df["flag_" + key] = mask
        label, unit = cfg.LABELS[key]
        info.update(key=key, label=label, unit=unit)
        outliers.append(info)

    correlations = []
    for xk, yk in cfg.CORR_PAIRS:
        c = correlation(df, xk, yk)
        c["x_label"], c["x_unit"] = cfg.LABELS[xk]
        c["y_label"], c["y_unit"] = cfg.LABELS[yk]
        correlations.append(c)

    group_rows = []
    for g in (cfg.GROUP_SHORT, cfg.GROUP_LONG):
        sub = df[df["prompt_group"] == g]
        for key in cfg.GROUP_VARS:
            d = describe(sub[key])
            label, unit = cfg.LABELS[key]
            group_rows.append({"group": g, "n_rows": int(len(sub)), "key": key,
                               "label": label, "unit": unit, "n": d["n"],
                               "mean": d["mean"], "median": d["median"], "std": d["std"]})
    groups = {"rows": group_rows,
              "unassigned_rows": int((df["prompt_group"] == "Unassigned").sum())}
    return {"descriptive": descriptive, "outliers": outliers,
            "correlations": correlations, "groups": groups}, df


# ---------------------------------------------------------------------------
# Interpretations (text is built from the numbers, so it changes with the data)
# ---------------------------------------------------------------------------
def _f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}g}"


def _strength(r):
    a = abs(r)
    return "weak" if a < 0.3 else "moderate" if a < 0.7 else "strong"


def interpret(res):
    text = {"descriptive": [], "distribution": [], "outliers": [], "correlation": [], "groups": []}

    for d in res["descriptive"]:
        if d["n"] == 0 or d["mean"] is None:
            text["descriptive"].append(f"{d['label']}: no valid observations.")
            continue
        rel = ""
        if d["median"]:
            diff = 100 * (d["mean"] - d["median"]) / abs(d["median"])
            rel = (f"The mean is {abs(diff):.1f}% {'above' if diff > 0 else 'below'} the median, "
                   + ("so a few large values pull the mean up." if diff > 5 else
                      "so a few small values pull the mean down." if diff < -5 else
                      "so mean and median are close."))
        text["descriptive"].append(
            f"{d['label']} (n = {d['n']}): typical value (median) {_f(d['median'])} {d['unit']}, "
            f"sample SD {_f(d['std'])} {d['unit']}. {rel}")

        g = d["skewness"]
        if g is not None:
            shape = ("roughly symmetric" if abs(g) < 0.5 else
                     "right-skewed (long tail of large values)" if g > 0 else
                     "left-skewed (long tail of small values)")
            text["distribution"].append(
                f"{d['label']}: skewness g1 = {g:.2f} ({shape}); range {_f(d['range'])} {d['unit']}, "
                f"IQR {_f(d['iqr'])} {d['unit']}.")

    for o in res["outliers"]:
        if o.get("flagged") is None:
            text["outliers"].append(f"{o['label']}: {o['note']}")
        else:
            text["outliers"].append(
                f"{o['label']}: {o['flagged']} of {o['n']} observations ({o['pct']:.1f}%) fall outside "
                f"[{_f(o['lower_fence'])}, {_f(o['upper_fence'])}] {o['unit']}. A flag is only a statistical "
                f"signal; the dataset does not say whether such rows reflect an operating event, a "
                f"measurement issue, or valid variation.")

    for c in res["correlations"]:
        head = f"{c['y_label']} vs {c['x_label']} (n = {c['n']} pairs): "
        if c["pearson"] is None:
            text["correlation"].append(head + c["note"])
        else:
            d = "increases" if c["spearman"] > 0 else "decreases"
            text["correlation"].append(
                head + f"Pearson r = {c['pearson']:.2f}, Spearman rho = {c['spearman']:.2f}. "
                f"The rank correlation is {_strength(c['spearman'])}: {c['y_label']} generally {d} "
                f"as {c['x_label']} rises. Spearman is preferred when the trend is monotonic but not "
                f"a straight line. This is an association in the observed rows, not proof of cause.")

    rows = res["groups"]["rows"]
    for key in cfg.GROUP_VARS:
        a = next((r for r in rows if r["key"] == key and r["group"] == cfg.GROUP_SHORT), None)
        b = next((r for r in rows if r["key"] == key and r["group"] == cfg.GROUP_LONG), None)
        if not a or not b or not a["median"] or b["median"] is None:
            continue
        ratio = b["median"] / a["median"]
        text["groups"].append(
            f"{a['label']}: median {_f(a['median'])} {a['unit']} for the short-prompt group "
            f"(n = {a['n']}) vs {_f(b['median'])} {b['unit']} for the long-prompt group (n = {b['n']}), "
            f"a ratio of {ratio:.2f}. The comparison covers only the observed filtered rows.")
    return text

"""Static graphs (PNG) and animations (self-contained HTML with Play/Pause controls)."""
import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import config as cfg

plt.rcParams["animation.embed_limit"] = 60  # MB, allows the animation to be embedded in HTML


def _colors(df):
    cmap = plt.get_cmap("tab10")
    return {lib: cmap(i % 10) for i, lib in enumerate(sorted(df["library"].unique()))}


def _outlier(res, key):
    return next(o for o in res["outliers"] if o["key"] == key)


# ---------------------------------------------------------------------------
# Static graphs
# ---------------------------------------------------------------------------
def graph_histogram(df, res, path):
    x = df["latency_per_token_ms"].dropna()
    fence = _outlier(res, "latency_per_token_ms").get("upper_fence")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(x, bins=20, color="#3b82f6", edgecolor="white")
    ax.axvline(x.median(), color="#16a34a", ls="--", lw=2, label=f"Median = {x.median():.1f} ms/token")
    if fence is not None:
        ax.axvline(fence, color="#dc2626", lw=2, label=f"IQR upper fence = {fence:.1f} ms/token")
    ax.set_title(f"Distribution of latency per generated token (n = {len(x)} observations)")
    ax.set_xlabel("Latency per generated token (ms/token)")
    ax.set_ylabel("Number of observations (count)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def graph_boxplot(df, path):
    stages = sorted(df["input_length"].unique())
    data, labels = [], []
    for s in stages:
        v = df.loc[df["input_length"] == s, "ttft_s"].dropna().to_numpy()
        if v.size:
            data.append(v)
            labels.append(f"{int(s)}\n(n={v.size})")
    if not data:
        return False
    fig, ax = plt.subplots(figsize=(8, 4.8))
    try:
        ax.boxplot(data, tick_labels=labels)      # Matplotlib 3.9+
    except TypeError:
        ax.boxplot(data, labels=labels)           # older Matplotlib
    ax.set_title("Time to first token (TTFT) by input length")
    ax.set_xlabel("Input length (tokens) and number of observations with TTFT")
    ax.set_ylabel("TTFT (s)")
    ax.grid(axis="y", ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def graph_scatter(df, res, path):
    colors = _colors(df)
    corr = next((c for c in res["correlations"] if c["y"] == "latency_per_token_ms"), None)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for lib in sorted(colors):
        sub = df[df["library"] == lib]
        ax.scatter(sub["input_length"], sub["latency_per_token_ms"], s=36, alpha=0.8,
                   color=colors[lib], label=f"{lib} (n={len(sub)})")
    stages = sorted(df["input_length"].unique())
    ax.set_xscale("log")
    ax.set_xticks(stages)
    ax.set_xticklabels([str(int(s)) for s in stages])
    ax.minorticks_off()
    title = "Latency per generated token vs input length"
    if corr and corr["spearman"] is not None:
        title += f"\nSpearman rho = {corr['spearman']:.2f} (n = {corr['n']})"
    ax.set_title(title)
    ax.set_xlabel("Input length (tokens, log scale)")
    ax.set_ylabel("Latency per generated token (ms/token)")
    ax.legend(title="Serving library", fontsize=8)
    ax.grid(ls=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Animations
# ---------------------------------------------------------------------------
def _save_html(anim, title, path):
    body = anim.to_jshtml(fps=1)   # includes Play / Pause / step controls
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>" + title + "</title></head>"
            "<body style='font-family:sans-serif;margin:8px'>" + body + "</body></html>")
    path.write_text(page, encoding="utf-8")


def animation_bars(df, path):
    """Frames = input length. Bars = mean latency per generated token for each library."""
    libs = sorted(df["library"].unique())
    stages = sorted(df["input_length"].unique())
    g = df.groupby(["input_length", "library"])["latency_per_token_ms"]
    means, counts = g.mean().to_dict(), g.size().to_dict()
    colors = _colors(df)
    ymax = max(means.values()) * 1.18
    fig, ax = plt.subplots(figsize=(8, 4.8))

    def update(i):
        ax.clear()
        s = stages[i]
        vals = [means.get((s, lib), 0.0) for lib in libs]
        ax.bar(range(len(libs)), vals, color=[colors[lib] for lib in libs])
        for x, lib in enumerate(libs):
            n = counts.get((s, lib), 0)
            ax.text(x, vals[x], f"{vals[x]:.1f}\n(n={n})" if n else "no data",
                    ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(libs)))
        ax.set_xticklabels(libs, rotation=25, ha="right")
        ax.set_ylim(0, ymax)
        ax.set_ylabel("Mean latency per generated token (ms/token)")
        ax.set_title(f"Frame {i + 1} of {len(stages)}: input length = {int(s)} tokens\n"
                     "(same y-scale in every frame)")
        fig.tight_layout()

    anim = animation.FuncAnimation(fig, update, frames=len(stages))
    _save_html(anim, "Latency per token by library and input length", path)
    plt.close(fig)


def animation_cumulative(df, path):
    """Frames = input-length stages; observations with input length <= stage accumulate."""
    pts = df.dropna(subset=["ttft_s", "latency_per_token_ms"])
    if len(pts) < 3:
        return False
    stages = sorted(pts["input_length"].unique())
    colors = _colors(df)
    xmax, ymax = pts["ttft_s"].max() * 1.08, pts["latency_per_token_ms"].max() * 1.08
    handles = [Line2D([0], [0], marker="o", ls="", color=c, label=lib) for lib, c in colors.items()]
    fig, ax = plt.subplots(figsize=(8, 4.8))

    def update(i):
        ax.clear()
        sub = pts[pts["input_length"] <= stages[i]]
        for lib, c in colors.items():
            s = sub[sub["library"] == lib]
            ax.scatter(s["ttft_s"], s["latency_per_token_ms"], color=c, s=36, alpha=0.8)
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("TTFT (s)")
        ax.set_ylabel("Latency per generated token (ms/token)")
        ax.set_title(f"Frame {i + 1} of {len(stages)}: observations with input length <= "
                     f"{int(stages[i])} tokens\n(n = {len(sub)} of {len(pts)}; fixed axes)")
        ax.legend(handles=handles, title="Serving library", fontsize=8, loc="upper left")
        ax.grid(ls=":", alpha=0.5)
        fig.tight_layout()

    anim = animation.FuncAnimation(fig, update, frames=len(stages))
    _save_html(anim, "Cumulative TTFT vs latency per token", path)
    plt.close(fig)
    return True

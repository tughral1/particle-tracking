"""Figures for the README: what the pipeline sees, what it outputs, and where it breaks.

Physical units: 100 nm per pixel and 100 ms per frame (see config.py), so the 160 x 160 px field
is 16 x 16 um and a 60-frame video lasts 6 s.

Colours (checked for colour-blind readers): particle density uses one blue, light to dark, plus
a different marker per density. Track labels use orange (directed, solid line) and blue
(diffusive, dashed line), so they differ in line style as well as colour.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files only; no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

UM_PER_PX = 0.1
DENSITY_COLOURS = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")  # light -> dark: fewer -> more particles
DENSITY_MARKERS = ("o", "s", "^", "D")
DIRECTED, DIFFUSIVE, UNCLASSIFIED = "directed", "diffusive", "unclassified"
LABEL_STYLE = {
    DIRECTED: {"color": "#f47230", "ls": "-", "lw": 1.4},
    DIFFUSIVE: {"color": "#6aabf1", "ls": "--", "lw": 1.2},
    UNCLASSIFIED: {"color": "#ffffff", "ls": ":", "lw": 1.3},
}
SUBSET_STYLE = {  # first three validated categorical slots
    "all": {"color": "#257de0", "ls": "-", "marker": "o"},
    "isolated": {"color": "#f47230", "ls": "--", "marker": "s"},
    "crowded": {"color": "#00b894", "ls": ":", "marker": "^"},
}
TRUE_COLOUR, FOUND_COLOUR = "#6aabf1", "#f47230"
SNR_TICKS = (1.0, 1.5, 2.0, 3.0, 5.0, 8.0)
NO_NOISE_X = math.log10(8.0) + 0.3  # where "no noise" sits on the log-SNR axis, after a gap


def _style() -> None:
    """Plain, readable defaults: no top/right frame, light grid, 10 pt text."""
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "legend.fontsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#666666",
        "xtick.color": "#444444", "ytick.color": "#444444", "axes.titleweight": "bold",
        "savefig.dpi": 150, "figure.dpi": 100,
    })


def _snr_x(snr) -> np.ndarray:
    """Position on the x axis: log10(SNR), with the noise-free video placed after a gap."""
    s = np.asarray(snr, dtype=float)
    return np.where(np.isinf(s), NO_NOISE_X, np.log10(np.where(np.isinf(s), 1.0, s)))


def _snr_axis(ax) -> None:
    """SNR axis: log-spaced ticks at the grid values, plus 'no noise' after a short break."""
    ticks = [math.log10(t) for t in SNR_TICKS] + [NO_NOISE_X]
    ax.set_xticks(ticks, [f"{t:g}" for t in SNR_TICKS] + ["no\nnoise"])
    ax.set_xlim(math.log10(SNR_TICKS[0]) - 0.06, NO_NOISE_X + 0.08)
    gap = (math.log10(8.0) + NO_NOISE_X) / 2
    for dx in (-0.04, 0.04):
        ax.plot([gap + dx - 0.015, gap + dx + 0.015], [-0.03, 0.03], transform=ax.get_xaxis_transform(),
                color="#666666", lw=0.8, clip_on=False, zorder=4)
    ax.set_xlabel("signal-to-noise ratio at the spot peak (log scale)")


def plot_metrics_vs_snr(summary: pd.DataFrame, crossing: pd.DataFrame, path: str | Path, n_frames: int = 60) -> Path:
    """Seven metrics against SNR, one line per particle density, band = range over seeds.

    Accuracy points resting on fewer than 20 labelled tracks (`accuracy_ok` False) are not drawn.
    """
    _style()
    panels = [
        ("recall", "Detection recall", "share of true particles found", 1.0),
        ("precision", "Detection precision", "share of detections that are real", 1.0),
        ("rms_isolated", "Localisation error", "RMS error, isolated particles (nm)", UM_PER_PX * 1000),
        ("purity", "Identity purity", "share of track points on\nthe right particle", 1.0),
        ("recovered", "Recovered without a switch (G3)", "share of particles", 1.0),
        ("classified_points", "Track points long enough to label", "share of track points", 1.0),
        ("accuracy", "Classification accuracy", "share of labelled tracks correct", 1.0),
    ]
    fig, axes = plt.subplots(4, 2, figsize=(8.4, 12.0), sharex=True)
    key_ax = axes[3, 1]  # the eighth slot holds the legend and the notes
    densities = sorted(summary["n_particles"].unique())
    for ax, (metric, title, ylabel, scale) in zip(axes.ravel(), panels):
        for i, n in enumerate(densities):
            s = summary[summary["n_particles"] == n].sort_values("snr")
            mean, lo, hi = (s[f"{metric}_{k}"].to_numpy(dtype=float) * scale for k in ("mean", "min", "max"))
            if metric == "accuracy" and "accuracy_ok" in s.columns:
                ok = s["accuracy_ok"].to_numpy(dtype=bool)
                mean, lo, hi = (np.where(ok, v, np.nan) for v in (mean, lo, hi))
            x = _snr_x(s["snr"])
            finite = np.isfinite(s["snr"].to_numpy(dtype=float))
            c, mk = DENSITY_COLOURS[i % len(DENSITY_COLOURS)], DENSITY_MARKERS[i % 4]
            dens = s["density_per_um2"].iloc[0]
            # finite SNRs as a connected line with a band; "no noise" as its own point with a range bar
            ax.fill_between(x[finite], lo[finite], hi[finite], color=c, alpha=0.16, lw=0)
            ax.plot(x[finite], mean[finite], color=c, marker=mk, ms=4.5, lw=1.7,
                    label=f"{n} particles ({dens:.2f} per µm²)")
            ax.errorbar(x[~finite], mean[~finite], yerr=[mean[~finite] - lo[~finite], hi[~finite] - mean[~finite]],
                        color=c, marker=mk, ms=4.5, lw=0, elinewidth=1.2, capsize=0)
        ax.set_title(title, loc="left")
        ax.set_ylabel(ylabel)
        if scale == 1.0:
            ax.set_ylim(0, 1.04)
        else:
            ax.set_ylim(0, None)
        _snr_axis(ax)
    acc = axes[3, 0]
    acc.set_ylim(0.5, 1.02)
    acc.axhline(0.9, color="#444444", lw=0.9, ls=(0, (4, 3)), zorder=1)
    acc.text(_snr_x(5.0), 0.885, "90%", color="#444444", fontsize=8.5, va="top")
    for i, n in enumerate(densities):
        row = crossing[crossing["n_particles"] == n]
        if len(row) and np.isfinite(row["snr_cross"].iloc[0]):
            acc.plot(math.log10(row["snr_cross"].iloc[0]), 0.9, marker="v", ms=8, color=DENSITY_COLOURS[i % 4],
                     mec="#191919", mew=0.6, zorder=5, clip_on=False)
    lowest = summary["snr"].min()
    if "accuracy_ok" in summary.columns and not summary.loc[summary["snr"] == lowest, "accuracy_ok"].any():
        acc.text(_snr_x(lowest) - 0.04, 0.53, f"SNR {lowest:g}: too few\ntracks to label", fontsize=8,
                 color="#444444", va="bottom")
    for ax in axes[:3].ravel():
        ax.set_xlabel("")
    axes[2, 1].set_xlabel(axes[3, 0].get_xlabel())
    axes[2, 1].xaxis.set_tick_params(labelbottom=True)
    n_videos = int(summary["recall_n"].max()) if "recall_n" in summary.columns else 0
    handles, labels = axes[0, 0].get_legend_handles_labels()
    key_ax.axis("off")
    key_ax.legend(handles, labels, loc="upper left", frameon=False, title="particles in the field")
    key_ax.text(0.0, 0.38, f"Line: mean of {n_videos} videos;\nband: lowest to highest video.\n"
                "▼ = SNR where accuracy falls\nbelow 90%. Accuracy drawn only\nwhere at least 20 tracks were\nlabelled.",
                transform=key_ax.transAxes, fontsize=8.5, color="#444444", va="top")
    fig.suptitle("Down to SNR 2, crowding sets the ceiling for tracking; below it, noise takes over", x=0.02,
                 ha="left", fontsize=12, fontweight="bold")
    fig.text(0.02, 0.962, f"160 × 160 px field (16 × 16 µm), {n_frames} frames ({n_frames * 0.1:g} s). Precision is "
             "the exception: with camera noise the\ndetector marks 0.5-4 false spots per frame (most in sparse fields), so "
             "precision is lowest with few particles.\nAfter linking, the 5-point minimum track length drops them.", fontsize=8.5, color="#444444",
             va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _save(fig, path)

def plot_crowding(summary: pd.DataFrame, path: str | Path, snr: float = 8.0) -> Path:
    """At one SNR: how many particles are isolated, and recovery and accuracy for all / isolated / crowded."""
    _style()
    s = summary[summary["snr"] == snr].sort_values("n_particles")
    x = s["density_per_um2"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4))
    share = s["n_isolated_mean"] / s["n_particles"]
    axes[0].plot(x, share, color=SUBSET_STYLE["isolated"]["color"], marker="s", lw=1.8)
    axes[0].set_title("Particles that stay isolated", loc="left")
    axes[0].set_ylabel("share never within 6 px (0.6 µm)\nof another particle")
    for ax, metric, title in [(axes[1], "recovered", "Recovered without a switch"),
                              (axes[2], "accuracy", "Classification accuracy")]:
        for subset, style in SUBSET_STYLE.items():
            col = metric if subset == "all" else f"{metric}_{subset}"
            ax.plot(x, s[f"{col}_mean"], lw=1.8, ms=5, label=subset, **style)
        ax.set_title(title, loc="left")
    axes[1].set_ylabel("share of particles")
    axes[2].set_ylabel("share of labelled tracks")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, [f"{k} particles" for k in labels], loc="lower center", ncol=3, frameon=False)
    for ax in axes:
        ax.set_ylim(0, 1.04)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xlabel("particles per µm² (log scale)")
        ax.set_xticks(x, [f"{v:.2f}\n({n})" for v, n in zip(x, s["n_particles"])])
        ax.set_xlim(x.min() / 1.3, x.max() * 1.3)
    fig.suptitle(f"Isolated particles are always recovered; crowding sets the average (SNR {snr:g})",
                 x=0.02, ha="left", fontsize=11.5, fontweight="bold")
    n_videos = int(s["recall_n"].max()) if "recall_n" in s.columns else 0
    fig.text(0.02, 0.9, f"Particle count per 16 × 16 µm field in brackets. Mean of {n_videos} videos. Isolated = never "
             "within 6 px (0.6 µm) of another particle.", fontsize=8.5, color="#444444")
    fig.tight_layout(rect=(0, 0.08, 1, 0.88))
    return _save(fig, path)


def _show_frame(ax, frame: np.ndarray, extent_px: tuple[float, float, float, float] | None = None) -> None:
    """Greyscale camera frame, bright spots on dark, contrast set from the 1st-99.7th percentile."""
    lo, hi = np.percentile(frame, [1, 99.7])
    ax.imshow(frame, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest", extent=extent_px, origin="upper")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _scale_bar(ax, x0: float, y0: float, length_um: float = 2.0) -> None:
    """White bar of `length_um` micrometres, with its label, at pixel position (x0, y0)."""
    length_px = length_um / UM_PER_PX
    ax.plot([x0, x0 + length_px], [y0, y0], color="white", lw=3, solid_capstyle="butt")
    ax.text(x0 + length_px / 2, y0 - 2.5, f"{length_um:g} µm", color="white", ha="center", va="bottom", fontsize=9)


def plot_example_tracks(frame: np.ndarray, tracks: pd.DataFrame, labels: pd.DataFrame, path: str | Path,
                        title: str, subtitle: str = "") -> Path:
    """One camera frame with every track drawn over it, coloured by the label the program gave it."""
    _style()
    fig, ax = plt.subplots(figsize=(6.4, 7.0))
    _show_frame(ax, frame, extent_px=(-0.5, frame.shape[1] - 0.5, frame.shape[0] - 0.5, -0.5))
    label_of = labels.set_index("particle")["label"]
    counts = {k: 0 for k in LABEL_STYLE}
    for pid, tr in tracks.sort_values(["particle", "frame"]).groupby("particle"):
        lab = label_of.get(pid, UNCLASSIFIED)
        counts[lab] += 1
        ax.plot(tr["x"], tr["y"], **LABEL_STYLE[lab])
    _scale_bar(ax, 8, frame.shape[0] - 8)
    legend_style = {**LABEL_STYLE, UNCLASSIFIED: {**LABEL_STYLE[UNCLASSIFIED], "color": "#777777"}}  # white is invisible on paper
    handles = [plt.Line2D([], [], **legend_style[k], label=f"{k} ({counts[k]} tracks)") for k in LABEL_STYLE]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, frameon=False)
    fig.suptitle(title, x=0.03, ha="left", fontsize=11.5, fontweight="bold")
    if subtitle:
        fig.text(0.03, 0.935, subtitle, fontsize=8.5, color="#444444", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return _save(fig, path)


def plot_detection_failure(frames: list[np.ndarray], truths: list[pd.DataFrame], detections: list[pd.DataFrame],
                           titles: list[str], path: str | Path, crop: tuple[int, int, int] = (40, 40, 70)) -> Path:
    """The same patch of the same frame at falling SNR: true positions (circles) and detections (crosses)."""
    _style()
    x0, y0, size = crop
    fig, axes = plt.subplots(1, len(frames), figsize=(3.2 * len(frames), 3.75))
    axes = np.atleast_1d(axes)
    for ax, frame, truth, det, title in zip(axes, frames, truths, detections, titles):
        patch = frame[y0:y0 + size, x0:x0 + size]
        _show_frame(ax, patch, extent_px=(x0 - 0.5, x0 + size - 0.5, y0 + size - 0.5, y0 - 0.5))
        inside = lambda t: t[(t["x"] >= x0) & (t["x"] < x0 + size) & (t["y"] >= y0) & (t["y"] < y0 + size)]  # noqa: E731
        t, d = inside(truth), inside(det)
        ax.scatter(t["x"], t["y"], s=130, facecolors="none", edgecolors=TRUE_COLOUR, linewidths=1.3)
        ax.scatter(d["x"], d["y"], s=45, marker="x", color=FOUND_COLOUR, linewidths=1.6)
        ax.set_title(title, loc="left", fontsize=9.5)
        _scale_bar(ax, x0 + 4, y0 + size - 5, 1.0)
    handles = [
        plt.Line2D([], [], ls="", marker="o", mfc="none", mec=TRUE_COLOUR, ms=10, mew=1.3, label="true position"),
        plt.Line2D([], [], ls="", marker="x", color=FOUND_COLOUR, ms=7, mew=1.6, label="detection"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Below SNR 2 the spots sink into the grain (same 7 × 7 µm patch, one frame)",
                 x=0.02, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    return _save(fig, path)


def make_all(summary: pd.DataFrame, crossing: pd.DataFrame, fig_dir: Path, example_particles: int = 40,
             seed: int = 3, n_frames: int = 60) -> list[Path]:
    """Draw every README figure: two from the sweep summary, two from example videos."""
    from .config import AnalysisConfig
    from .sweep import NO_NOISE, run_pipeline, sim_config
    from .validate import evaluate, match_points

    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = [plot_metrics_vs_snr(summary, crossing, fig_dir / "metrics_vs_snr.png", n_frames)]
    crowd_snr = 8.0 if (summary["snr"] == 8.0).any() else float(summary.loc[np.isfinite(summary["snr"]), "snr"].max())
    paths.append(plot_crowding(summary, fig_dir / "crowding.png", snr=crowd_snr))

    cfg = AnalysisConfig()
    show = min(30, n_frames - 1)
    snr = 8.0
    run = run_pipeline(sim_config(example_particles, snr, seed, n_frames), True, cfg)
    m = evaluate(run["truth"], run["detections"], run["tracks"], run["labels"])
    subtitle = (f"{example_particles} particles, SNR {snr:g}. The image is frame {show} of {n_frames}; each track is drawn "
                f"over its whole life.\nLabels correct against the answer key: {m['accuracy']:.0%} of labelled tracks. "
                "Unclassified: under 20 points.")
    paths.append(plot_example_tracks(run["video"][show], run["tracks"], run["labels"], fig_dir / "example_tracks.png",
                                     "Tracks coloured by predicted motion", subtitle))

    frames, truths, dets, titles = [], [], [], []
    for level in (8.0, 1.5, 1.0):
        run = run_pipeline(sim_config(example_particles, level, seed, n_frames), level != NO_NOISE, cfg)
        truth = run["truth"][(run["truth"]["frame"] == show) & run["truth"]["visible"]]
        det = run["detections"][run["detections"]["frame"] == show]
        owner = match_points(run["truth"], det)["owner"]
        found, false = int((owner >= 0).sum()), int((owner < 0).sum())
        frames.append(run["video"][show])
        truths.append(truth)
        dets.append(det)
        titles.append(f"SNR {level:g}: {found} of {len(truth)} found,\n{false} false (whole frame)")
    paths.append(plot_detection_failure(frames, truths, dets, titles, fig_dir / "detection_failure.png"))
    return paths


def _save(fig, path: str | Path) -> Path:
    """Write the figure as PNG and close it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path

#!/usr/bin/env python3
"""Plot every numeric metric found in a MiniBind training log.

Non-JSON output (for example, SLURM and nvidia-smi text) is ignored. Metrics
named ``val_<name>`` are overlaid on the subplot for ``<name>``.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import EngFormatter, MaxNLocator, PercentFormatter
except ImportError as exc:  # pragma: no cover - depends on the local environment
    raise SystemExit(
        "matplotlib is required; install it with: pip install matplotlib"
    ) from exc


COLORS = [
    "#43D9AD",  # mint
    "#FFB86B",  # amber
    "#7AA2F7",  # blue
    "#F7768E",  # coral
    "#BB9AF7",  # violet
    "#2AC3DE",  # cyan
    "#E0AF68",  # gold
]


def load_records(path: Path) -> list[dict[str, object]]:
    """Extract JSON dictionaries from a log that may contain arbitrary text."""
    decoder = json.JSONDecoder()
    records: list[dict[str, object]] = []
    for line in path.open(encoding="utf-8", errors="replace"):
        start = line.find("{")
        while start >= 0:
            try:
                value, _ = decoder.raw_decode(line[start:])
            except json.JSONDecodeError:
                start = line.find("{", start + 1)
                continue
            if isinstance(value, dict):
                records.append(value)
                break
            start = line.find("{", start + 1)
    if not records:
        raise ValueError(f"No JSON metric dictionaries found in {path}")
    return records


def collect_series(
    records: list[dict[str, object]], step_key: str
) -> dict[str, tuple[list[float], list[float]]]:
    """Return sorted x/y values for every finite numeric metric."""
    points: defaultdict[str, list[tuple[float, float]]] = defaultdict(list)
    fallback_step = 0
    for record in records:
        raw_step = record.get(step_key, fallback_step)
        if not isinstance(raw_step, (int, float)) or isinstance(raw_step, bool):
            fallback_step += 1
            continue
        step = float(raw_step)
        for name, value in record.items():
            if name == step_key or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                points[name].append((step, float(value)))
        fallback_step += 1

    series = {}
    for name, values in points.items():
        values.sort(key=lambda pair: pair[0])
        series[name] = ([pair[0] for pair in values], [pair[1] for pair in values])
    if not series:
        raise ValueError("Metric dictionaries contained no finite numeric metrics")
    return series


def ema(values: list[float], alpha: float) -> list[float]:
    """Exponentially weighted moving average, preserving the input length."""
    smoothed: list[float] = []
    for value in values:
        smoothed.append(value if not smoothed else alpha * value + (1 - alpha) * smoothed[-1])
    return smoothed


def display_name(name: str) -> str:
    return name.replace("_", " ").title()


def compact_number(value: float) -> str:
    magnitude = abs(value)
    if magnitude == 0:
        return "0"
    if magnitude < 1e-3 or magnitude >= 1e4:
        return f"{value:.2e}"
    return f"{value:.4g}"


def grouped_metrics(series: dict[str, tuple[list[float], list[float]]]) -> list[str]:
    """Group val_x with x, keeping a predictable, useful panel order."""
    bases = {name[4:] if name.startswith("val_") else name for name in series}
    preferred = ["loss", "precision", "recall", "f1", "lr"]
    return [name for name in preferred if name in bases] + sorted(bases - set(preferred))


def plot_metrics(
    series: dict[str, tuple[list[float], list[float]]],
    source: Path,
    output: Path,
    alpha: float,
    columns: int,
    dpi: int,
    title: str | None,
    show: bool,
) -> None:
    metrics = grouped_metrics(series)
    columns = min(columns, len(metrics))
    rows = math.ceil(len(metrics) / columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(7.2 * columns, 4.25 * rows + 1.05),
        squeeze=False,
        facecolor="#0B1020",
    )
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.09, top=0.84, hspace=0.42, wspace=0.22)

    all_steps = [step for x, _ in series.values() for step in x]
    max_step = max(all_steps)
    fig.suptitle(
        title or "MiniBind Training Dashboard",
        x=0.065,
        y=0.955,
        ha="left",
        color="#F4F7FF",
        fontsize=22,
        fontweight="bold",
    )
    fig.text(
        0.065,
        0.895,
        f"{source.name}  •  {len(all_steps):,} metric observations  •  through step {max_step:,.0f}",
        color="#8E9AB8",
        fontsize=10.5,
    )

    for index, (ax, metric) in enumerate(zip(axes.flat, metrics)):
        color = COLORS[index % len(COLORS)]
        ax.set_facecolor("#121A2D")
        ax.set_title(display_name(metric), loc="left", color="#ECF2FF", fontsize=13, fontweight="bold", pad=12)

        if metric in series:
            steps, values = series[metric]
            smooth = ema(values, alpha)
            ax.plot(steps, values, color=color, alpha=0.20, linewidth=1.0, label="train · raw")
            ax.plot(steps, smooth, color=color, linewidth=2.4, label=f"train · EMA {alpha:g}")
            ax.scatter(steps[-1], smooth[-1], s=34, color=color, edgecolor="#F4F7FF", linewidth=0.8, zorder=5)
            ax.annotate(
                compact_number(smooth[-1]),
                (steps[-1], smooth[-1]),
                xytext=(-7, 9),
                textcoords="offset points",
                ha="right",
                color=color,
                fontsize=8.5,
                fontweight="bold",
            )

        val_name = f"val_{metric}"
        if val_name in series:
            val_steps, val_values = series[val_name]
            ax.plot(
                val_steps,
                val_values,
                color="#F4F7FF",
                linewidth=1.4,
                linestyle="--",
                marker="D",
                markersize=4.5,
                markerfacecolor="#0B1020",
                label="validation",
                zorder=4,
            )
            ax.annotate(
                f"val {compact_number(val_values[-1])}",
                (val_steps[-1], val_values[-1]),
                xytext=(-7, 9),
                textcoords="offset points",
                ha="right",
                color="#DCE5FA",
                fontsize=8,
            )

        ax.grid(True, color="#A9B8D6", alpha=0.10, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#91A0BF", labelsize=8.5, length=0)
        ax.set_xlabel("Training step", color="#9EABC6", fontsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.xaxis.set_major_formatter(EngFormatter(sep=""))
        if metric in {"precision", "recall", "f1", "accuracy"}:
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
            ax.set_ylim(bottom=-0.03, top=max(1.0, ax.get_ylim()[1]))
        elif metric in {"lr", "learning_rate"}:
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
        for spine in ax.spines.values():
            spine.set_color("#26324C")
        legend = ax.legend(loc="best", frameon=False, fontsize=8)
        for text in legend.get_texts():
            text.set_color("#AEBAD2")

    for ax in axes.flat[len(metrics):]:
        ax.set_visible(False)

    fig.text(
        0.98,
        0.025,
        "raw signal + exponentially smoothed trend",
        ha="right",
        color="#65718C",
        fontsize=8.5,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print(f"Saved {len(metrics)} metric panels to {output}")
    if show:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract JSON metric dictionaries from a mixed training log and plot every metric."
    )
    parser.add_argument("log", type=Path, help="Training log to parse")
    parser.add_argument("-o", "--output", type=Path, help="Output image (default: <log>_metrics.png)")
    parser.add_argument("--step-key", default="step", help="Dictionary key used for the x-axis")
    parser.add_argument("--smooth", type=float, default=0.12, metavar="ALPHA", help="EMA alpha in (0, 1]; larger values follow raw data more closely (default: 0.12)")
    parser.add_argument("--columns", type=int, default=2, help="Number of subplot columns (default: 2)")
    parser.add_argument("--dpi", type=int, default=180, help="Output resolution (default: 180)")
    parser.add_argument("--title", help="Custom dashboard title")
    parser.add_argument("--show", action="store_true", help="Also open an interactive plot window")
    args = parser.parse_args()
    if not 0 < args.smooth <= 1:
        parser.error("--smooth must be in (0, 1]")
    if args.columns < 1:
        parser.error("--columns must be at least 1")
    if args.dpi < 1:
        parser.error("--dpi must be at least 1")
    return args


def main() -> None:
    args = parse_args()
    output = args.output or args.log.with_name(f"{args.log.stem}_metrics.png")
    records = load_records(args.log)
    series = collect_series(records, args.step_key)
    plot_metrics(series, args.log, output, args.smooth, args.columns, args.dpi, args.title, args.show)


if __name__ == "__main__":
    main()

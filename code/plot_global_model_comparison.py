#!/usr/bin/env python3
"""Generate Fig. 7 as English-only boxplots (SVG + PNG) without matplotlib.

Figure title:
  Pose error comparison of different global models on the independent
  external validation set

Data source default:
  data/global_model/model_outputs/evaluation_global_models_external_pose42.yaml
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import yaml
from PIL import Image, ImageDraw, ImageFont


DEFAULT_EVAL_FILE = (
    "data/global_model/model_outputs/evaluation_global_models_external_pose42.yaml"
)
DEFAULT_OUTPUT_SVG = (
    "figures/fig7/figure_global_model_comparison_external_pose42.svg"
)
DEFAULT_OUTPUT_JSON = (
    "figures/fig7/source_global_model_comparison_external_pose42.json"
)
DEFAULT_OUTPUT_PNG = (
    "figures/fig7/figure_global_model_comparison_external_pose42.png"
)

MODEL_ORDER = ["baseline", "identified", "identified_plus_pose_residual"]
MODEL_LABELS = {
    "baseline": "Nominal",
    "identified": "Geometric ID",
    "identified_plus_pose_residual": "Geometric ID\n+ Residual",
}
MODEL_COLORS = {
    "baseline": "#d6d9de",
    "identified": "#6f93c2",
    "identified_plus_pose_residual": "#2d6f73",
}
MODEL_STROKES = {
    "baseline": "#aeb5bd",
    "identified": "#54779e",
    "identified_plus_pose_residual": "#24595d",
}

TITLE = "Pose error comparison of different global models on the independent external validation set"
SUBTITLE = "Independent external validation set, n = 11 successful samples"
MEAN_LEGEND = "Circle: mean"

POSITION_TICKS = [0, 10, 20, 30, 40, 50, 60]
ORIENTATION_TICKS = [0, 5, 10, 15, 20]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Fig. 7 boxplots.")
    parser.add_argument("--eval-file", default=DEFAULT_EVAL_FILE)
    parser.add_argument("--dataset", default="external")
    parser.add_argument("--output-svg", default=DEFAULT_OUTPUT_SVG)
    parser.add_argument("--output-json", default=DEFAULT_OUTPUT_JSON)
    parser.add_argument("--output-png", default=DEFAULT_OUTPUT_PNG)
    return parser.parse_args()


def load_eval(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid evaluation file: {path}")
    return data


def extract_samples(data: dict, dataset: str) -> Dict[str, Dict[str, List[float]]]:
    if "per_sample_errors" not in data or dataset not in data["per_sample_errors"]:
        raise KeyError(f"Dataset '{dataset}' not found under per_sample_errors.")
    source = data["per_sample_errors"][dataset]
    out: Dict[str, Dict[str, List[float]]] = {}
    for model in MODEL_ORDER:
        rows = source[model]
        out[model] = {
            "position_mm": [float(row["translation_error_m"]) * 1000.0 for row in rows],
            "orientation_deg": [float(row["rotation_error_deg"]) for row in rows],
        }
    return out


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    if len(v) == 1:
        return v[0]
    pos = (len(v) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return v[lo]
    frac = pos - lo
    return v[lo] * (1.0 - frac) + v[hi] * frac


def tukey_stats(values: List[float]) -> Dict[str, object]:
    v = sorted(values)
    q1 = percentile(v, 0.25)
    med = percentile(v, 0.50)
    q3 = percentile(v, 0.75)
    iqr = q3 - q1
    lo_fence = q1 - 1.5 * iqr
    hi_fence = q3 + 1.5 * iqr
    non_outliers = [x for x in v if lo_fence <= x <= hi_fence]
    low = min(non_outliers) if non_outliers else min(v)
    high = max(non_outliers) if non_outliers else max(v)
    outliers = [x for x in v if x < low or x > high]
    mean = sum(v) / len(v)
    return {
        "min": min(v),
        "q1": q1,
        "median": med,
        "q3": q3,
        "max": max(v),
        "mean": mean,
        "whisker_low": low,
        "whisker_high": high,
        "outliers": outliers,
        "count": len(v),
    }


def escape_xml(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def multiline_tspans(text: str, x: float, y: float, line_gap: int = 16) -> str:
    lines = text.split("\n")
    parts = []
    for i, line in enumerate(lines):
        dy = 0 if i == 0 else line_gap
        parts.append(f'<tspan x="{x:.1f}" dy="{dy}">{escape_xml(line)}</tspan>')
    return "".join(parts)


def value_to_y(value: float, tick_max: float, plot_y: float, plot_h: float) -> float:
    return plot_y + plot_h - (value / tick_max) * plot_h


def build_panel_svg(
    x0: int,
    y0: int,
    width: int,
    height: int,
    panel_title: str,
    y_label: str,
    tick_values: List[int],
    metric_key: str,
    samples: Dict[str, Dict[str, List[float]]],
) -> str:
    left_pad = 64
    right_pad = 26
    top_pad = 60
    bottom_pad = 92
    plot_x = x0 + left_pad
    plot_y = y0 + top_pad
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bottom_pad
    tick_max = tick_values[-1]
    slot_w = plot_w / len(MODEL_ORDER)
    box_w = min(72, slot_w * 0.50)
    cap_w = box_w * 0.45

    parts: List[str] = []
    parts.append(
        f'<text x="{x0 + width/2:.1f}" y="{y0 + 24}" text-anchor="middle" '
        f'font-size="20" font-weight="600" fill="#111">{escape_xml(panel_title)}</text>'
    )
    parts.append(
        f'<text x="{plot_x:.1f}" y="{y0 + 44}" text-anchor="start" '
        f'font-size="14" fill="#39424e">{escape_xml(y_label)}</text>'
    )

    for tick in tick_values:
        y = value_to_y(tick, tick_max, plot_y, plot_h)
        parts.append(
            f'<line x1="{plot_x:.1f}" y1="{y:.1f}" x2="{plot_x + plot_w:.1f}" y2="{y:.1f}" '
            f'stroke="#e3e7eb" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{plot_x - 10:.1f}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="12" fill="#5b6571">{tick}</text>'
        )

    parts.append(
        f'<line x1="{plot_x:.1f}" y1="{plot_y:.1f}" x2="{plot_x:.1f}" y2="{plot_y + plot_h:.1f}" '
        f'stroke="#55606d" stroke-width="1.5"/>'
    )
    parts.append(
        f'<line x1="{plot_x:.1f}" y1="{plot_y + plot_h:.1f}" x2="{plot_x + plot_w:.1f}" y2="{plot_y + plot_h:.1f}" '
        f'stroke="#55606d" stroke-width="1.5"/>'
    )

    for i, model in enumerate(MODEL_ORDER):
        cx = plot_x + slot_w * (i + 0.5)
        stats = tukey_stats(samples[model][metric_key])
        color = MODEL_COLORS[model]
        stroke = MODEL_STROKES[model]

        y_q1 = value_to_y(stats["q1"], tick_max, plot_y, plot_h)
        y_med = value_to_y(stats["median"], tick_max, plot_y, plot_h)
        y_q3 = value_to_y(stats["q3"], tick_max, plot_y, plot_h)
        y_low = value_to_y(stats["whisker_low"], tick_max, plot_y, plot_h)
        y_high = value_to_y(stats["whisker_high"], tick_max, plot_y, plot_h)
        y_mean = value_to_y(stats["mean"], tick_max, plot_y, plot_h)

        parts.append(
            f'<line x1="{cx:.1f}" y1="{y_high:.1f}" x2="{cx:.1f}" y2="{y_q3:.1f}" '
            f'stroke="{stroke}" stroke-width="2"/>'
        )
        parts.append(
            f'<line x1="{cx:.1f}" y1="{y_q1:.1f}" x2="{cx:.1f}" y2="{y_low:.1f}" '
            f'stroke="{stroke}" stroke-width="2"/>'
        )
        parts.append(
            f'<line x1="{cx - cap_w/2:.1f}" y1="{y_high:.1f}" x2="{cx + cap_w/2:.1f}" y2="{y_high:.1f}" '
            f'stroke="{stroke}" stroke-width="2"/>'
        )
        parts.append(
            f'<line x1="{cx - cap_w/2:.1f}" y1="{y_low:.1f}" x2="{cx + cap_w/2:.1f}" y2="{y_low:.1f}" '
            f'stroke="{stroke}" stroke-width="2"/>'
        )
        parts.append(
            f'<rect x="{cx - box_w/2:.1f}" y="{y_q3:.1f}" width="{box_w:.1f}" height="{(y_q1 - y_q3):.1f}" '
            f'rx="4" ry="4" fill="{color}" fill-opacity="0.95" stroke="{stroke}" stroke-width="1.5"/>'
        )
        parts.append(
            f'<line x1="{cx - box_w/2:.1f}" y1="{y_med:.1f}" x2="{cx + box_w/2:.1f}" y2="{y_med:.1f}" '
            f'stroke="#ffffff" stroke-width="2.2"/>'
        )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{y_mean:.1f}" r="4.3" fill="#ffffff" stroke="{stroke}" stroke-width="1.5"/>'
        )

        for outlier in stats["outliers"]:
            y_out = value_to_y(outlier, tick_max, plot_y, plot_h)
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{y_out:.1f}" r="3.4" fill="#ffffff" stroke="{stroke}" stroke-width="1.3"/>'
            )

        parts.append(
            f'<text x="{cx:.1f}" y="{plot_y + plot_h + 28:.1f}" text-anchor="middle" '
            f'font-size="12" fill="#2f3944">{multiline_tspans(MODEL_LABELS[model], cx, plot_y + plot_h + 28)}</text>'
        )

    return "\n".join(parts)


def build_svg(samples: Dict[str, Dict[str, List[float]]]) -> str:
    width = 1380
    height = 760
    margin = 42
    panel_gap = 42
    panel_w = (width - 2 * margin - panel_gap) // 2
    panel_h = 560
    top_title_y = 40
    y_panels = 88

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white"/>',
        f'<text x="{width/2:.1f}" y="{top_title_y}" text-anchor="middle" font-size="26" font-weight="700" fill="#111">{escape_xml(TITLE)}</text>',
        f'<text x="{width/2:.1f}" y="{top_title_y + 25}" text-anchor="middle" font-size="14" fill="#5b6571">{escape_xml(SUBTITLE)}</text>',
        f'<circle cx="{width - 182:.1f}" cy="{top_title_y + 23:.1f}" r="4.3" fill="#ffffff" stroke="#687481" stroke-width="1.5"/>',
        f'<text x="{width - 168:.1f}" y="{top_title_y + 27:.1f}" text-anchor="start" font-size="12" fill="#5b6571">{escape_xml(MEAN_LEGEND)}</text>',
        build_panel_svg(margin, y_panels, panel_w, panel_h, "(a) Position error", "Position error / mm", POSITION_TICKS, "position_mm", samples),
        build_panel_svg(margin + panel_w + panel_gap, y_panels, panel_w, panel_h, "(b) Orientation error", "Orientation error / deg", ORIENTATION_TICKS, "orientation_deg", samples),
        '</svg>',
    ]
    return "\n".join(parts)


def _load_font(size: int, bold: bool = False):
    candidates = []
    if bold:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        ]
    else:
        candidates += [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _text_center(draw, xy, text, font, fill="#111"):
    bbox = draw.multiline_textbbox((0, 0), text, font=font, align="center", spacing=2)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    draw.multiline_text((xy[0] - w / 2, xy[1] - h / 2), text, font=font, fill=fill, align="center", spacing=2)


def _text_right(draw, xy, text, font, fill="#111"):
    bbox = draw.textbbox((0, 0), text, font=font)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    draw.text((xy[0] - w, xy[1] - h / 2), text, font=font, fill=fill)


def _text_left(draw, xy, text, font, fill="#111"):
    bbox = draw.textbbox((0, 0), text, font=font)
    h = bbox[3] - bbox[1]
    draw.text((xy[0], xy[1] - h / 2), text, font=font, fill=fill)


def draw_panel_png(draw, x0, y0, width, height, panel_title, y_label, tick_values, metric_key, samples, fonts):
    left_pad = 64
    right_pad = 26
    top_pad = 60
    bottom_pad = 92
    plot_x = x0 + left_pad
    plot_y = y0 + top_pad
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bottom_pad
    tick_max = tick_values[-1]
    slot_w = plot_w / len(MODEL_ORDER)
    box_w = min(72, slot_w * 0.50)
    cap_w = box_w * 0.45

    _text_center(draw, (x0 + width / 2, y0 + 22), panel_title, fonts['panel'], "#111")
    _text_left(draw, (plot_x, y0 + 44), y_label, fonts['axis'], "#39424e")

    for tick in tick_values:
        y = value_to_y(tick, tick_max, plot_y, plot_h)
        draw.line((plot_x, y, plot_x + plot_w, y), fill="#e3e7eb", width=1)
        _text_right(draw, (plot_x - 10, y), str(tick), fonts['tick'], "#5b6571")

    draw.line((plot_x, plot_y, plot_x, plot_y + plot_h), fill="#55606d", width=2)
    draw.line((plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h), fill="#55606d", width=2)

    for i, model in enumerate(MODEL_ORDER):
        cx = plot_x + slot_w * (i + 0.5)
        stats = tukey_stats(samples[model][metric_key])
        color = MODEL_COLORS[model]
        stroke = MODEL_STROKES[model]

        y_q1 = value_to_y(stats['q1'], tick_max, plot_y, plot_h)
        y_med = value_to_y(stats['median'], tick_max, plot_y, plot_h)
        y_q3 = value_to_y(stats['q3'], tick_max, plot_y, plot_h)
        y_low = value_to_y(stats['whisker_low'], tick_max, plot_y, plot_h)
        y_high = value_to_y(stats['whisker_high'], tick_max, plot_y, plot_h)
        y_mean = value_to_y(stats['mean'], tick_max, plot_y, plot_h)

        draw.line((cx, y_high, cx, y_q3), fill=stroke, width=2)
        draw.line((cx, y_q1, cx, y_low), fill=stroke, width=2)
        draw.line((cx - cap_w / 2, y_high, cx + cap_w / 2, y_high), fill=stroke, width=2)
        draw.line((cx - cap_w / 2, y_low, cx + cap_w / 2, y_low), fill=stroke, width=2)
        draw.rounded_rectangle((cx - box_w / 2, y_q3, cx + box_w / 2, y_q1), radius=4, fill=color, outline=stroke, width=2)
        draw.line((cx - box_w / 2, y_med, cx + box_w / 2, y_med), fill="#ffffff", width=2)
        draw.ellipse((cx - 4.3, y_mean - 4.3, cx + 4.3, y_mean + 4.3), fill="#ffffff", outline=stroke, width=2)
        for outlier in stats['outliers']:
            y_out = value_to_y(outlier, tick_max, plot_y, plot_h)
            draw.ellipse((cx - 3.4, y_out - 3.4, cx + 3.4, y_out + 3.4), fill="#ffffff", outline=stroke, width=2)

        _text_center(draw, (cx, plot_y + plot_h + 34), MODEL_LABELS[model], fonts['tick'], "#2f3944")


def build_png(samples: Dict[str, Dict[str, List[float]]], output_png: Path) -> None:
    width = 1380
    height = 760
    margin = 42
    panel_gap = 42
    panel_w = (width - 2 * margin - panel_gap) // 2
    panel_h = 560
    top_title_y = 40
    y_panels = 88

    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    fonts = {
        'title': _load_font(26, bold=True),
        'panel': _load_font(20, bold=True),
        'axis': _load_font(14, bold=False),
        'tick': _load_font(12, bold=False),
        'note': _load_font(13, bold=False),
    }

    _text_center(draw, (width / 2, top_title_y), TITLE, fonts['title'], "#111")
    _text_center(draw, (width / 2, top_title_y + 25), SUBTITLE, fonts['axis'], "#5b6571")
    legend_cx = width - 182
    legend_cy = top_title_y + 23
    draw.ellipse((legend_cx - 4.3, legend_cy - 4.3, legend_cx + 4.3, legend_cy + 4.3), fill="#ffffff", outline="#687481", width=2)
    _text_left(draw, (width - 168, top_title_y + 25), MEAN_LEGEND, fonts['tick'], "#5b6571")
    draw_panel_png(draw, margin, y_panels, panel_w, panel_h, "(a) Position error", "Position error / mm", POSITION_TICKS, "position_mm", samples, fonts)
    draw_panel_png(draw, margin + panel_w + panel_gap, y_panels, panel_w, panel_h, "(b) Orientation error", "Orientation error / deg", ORIENTATION_TICKS, "orientation_deg", samples, fonts)
    img.save(output_png, format="PNG")


def build_metadata(args: argparse.Namespace, samples: Dict[str, Dict[str, List[float]]]) -> dict:
    metadata = {
        "title": TITLE,
        "dataset": args.dataset,
        "dataset_label": "independent external validation set",
        "eval_file": args.eval_file,
        "chart_type": "boxplot",
        "subtitle": SUBTITLE,
        "mean_marker": "circle indicates mean",
        "axes": {
            "position_ticks": POSITION_TICKS,
            "orientation_ticks": ORIENTATION_TICKS,
        },
        "models": [],
    }
    for model in MODEL_ORDER:
        pos = samples[model]["position_mm"]
        rot = samples[model]["orientation_deg"]
        metadata["models"].append(
            {
                "key": model,
                "label": MODEL_LABELS[model].replace("\n", " "),
                "position_mm": {
                    "raw": pos,
                    "stats": tukey_stats(pos),
                },
                "orientation_deg": {
                    "raw": rot,
                    "stats": tukey_stats(rot),
                },
            }
        )
    return metadata


def main() -> int:
    args = parse_args()
    data = load_eval(Path(args.eval_file))
    samples = extract_samples(data, args.dataset)
    metadata = build_metadata(args, samples)

    svg = build_svg(samples)
    Path(args.output_svg).write_text(svg, encoding="utf-8")
    Path(args.output_json).write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    build_png(samples, Path(args.output_png))

    print(f"[ok] svg: {args.output_svg}")
    print(f"[ok] json: {args.output_json}")
    print(f"[ok] png: {args.output_png}")
    for item in metadata['models']:
        p = item['position_mm']['stats']
        r = item['orientation_deg']['stats']
        print(
            f"{item['label']}: position mean={p['mean']:.3f} mm, median={p['median']:.3f} mm; "
            f"orientation mean={r['mean']:.3f} deg, median={r['median']:.3f} deg"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

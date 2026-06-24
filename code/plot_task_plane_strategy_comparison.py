#!/usr/bin/env python3
"""Generate Fig. 8 local calibration strategy comparison (SVG + PNG).

Data sources are fixed to the current task-plane validation results so that the
comparison stays on the same task-point set.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List

import yaml
from PIL import Image, ImageDraw, ImageFont

OUTPUT_SVG = "figures/fig8/figure_task_plane_strategy_comparison.svg"
OUTPUT_PNG = "figures/fig8/figure_task_plane_strategy_comparison.png"
OUTPUT_JSON = "figures/fig8/source_task_plane_strategy_comparison.json"

TITLE = "Comparison of task-plane errors under different local calibration strategies"
SUBTITLE = "Current task-plane validation set, n = 12 replay samples per strategy"
SUBTITLE_FONT_SIZE_SVG = 13
X_LABEL_LINE_GAP_SVG = 15
X_LABEL_LINE_SPACING_PNG = 4

STRATEGIES = [
    {
        "key": "global_prior_only",
        "label": "Global Prior\nOnly",
        "color": "#d7dbe0",
        "stroke": "#aeb5bd",
        "file": "data/task_level/results/evaluation_task_validation_fit12_final_strategy.yaml",
        "record_key": "identified_plus_pose_residual",
        "description": "Global prior only (no local calibration)",
    },
    {
        "key": "sparse_local_calibration",
        "label": "Sparse Local\nCalibration",
        "color": "#95a9c6",
        "stroke": "#6f86a6",
        "file": "data/task_level/results/evaluation_task_validation_fit10_sparse_local.yaml",
        "record_key": "runtime_replay",
        "description": "Sparse local calibration (fit10)",
    },
    {
        "key": "intermediate_local_calibration",
        "label": "Intermediate Local\nCalibration",
        "color": "#67a1aa",
        "stroke": "#4f8188",
        "file": "data/task_level/results/evaluation_task_validation_fit11_intermediate_local.yaml",
        "record_key": "runtime_replay",
        "description": "Intermediate local calibration (fit11)",
    },
    {
        "key": "final_adopted_strategy",
        "label": "Final Adopted\nStrategy",
        "color": "#2d6f73",
        "stroke": "#24595d",
        "file": "data/task_level/results/evaluation_task_validation_fit12_final_strategy.yaml",
        "record_key": "runtime_replay",
        "description": "Final adopted strategy (fit12)",
    },
]

MEAN_TICKS = [0, 10, 20, 30, 40, 50, 60, 70, 80]
MAX_TICKS = [0, 10, 20, 30, 40, 50, 60, 70, 80]


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def escape_xml(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def mix_hex(color_a: str, color_b: str, t: float) -> str:
    a = color_a.lstrip("#")
    b = color_b.lstrip("#")
    ar, ag, ab = int(a[0:2], 16), int(a[2:4], 16), int(a[4:6], 16)
    br, bg, bb = int(b[0:2], 16), int(b[2:4], 16), int(b[4:6], 16)
    r = round(ar * (1.0 - t) + br * t)
    g = round(ag * (1.0 - t) + bg * t)
    b = round(ab * (1.0 - t) + bb * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def multiline_tspans(text: str, x: float, line_gap: int = X_LABEL_LINE_GAP_SVG) -> str:
    lines = text.split("\n")
    out = []
    for i, line in enumerate(lines):
        dy = 0 if i == 0 else line_gap
        out.append(f'<tspan x="{x:.1f}" dy="{dy}">{escape_xml(line)}</tspan>')
    return "".join(out)


def value_to_y(value: float, tick_max: float, plot_y: float, plot_h: float) -> float:
    return plot_y + plot_h - (value / tick_max) * plot_h


def collect_data() -> dict:
    models = []
    for s in STRATEGIES:
        data = load_yaml(s["file"])
        rows = data["per_sample_errors"][s["record_key"]]
        vals = [float(r["planar_error_mm"]) for r in rows]
        models.append(
            {
                "key": s["key"],
                "label": s["label"].replace("\n", " "),
                "display_label": s["label"],
                "description": s["description"],
                "file": s["file"],
                "record_key": s["record_key"],
                "count": len(vals),
                "raw": vals,
                "mean_planar_error_mm": mean(vals),
                "std_planar_error_mm": (stdev(vals) if len(vals) > 1 else 0.0),
                "max_planar_error_mm": max(vals),
                "min_planar_error_mm": min(vals),
                "color": s["color"],
                "stroke": s["stroke"],
            }
        )
    return {
        "title": TITLE,
        "subtitle": SUBTITLE,
        "models": models,
        "mean_ticks": MEAN_TICKS,
        "max_ticks": MAX_TICKS,
    }


def build_bar_panel_svg(x0: int, y0: int, width: int, height: int, panel_title: str, y_label: str, tick_values: List[int], values: List[float], labels: List[str], colors: List[str], strokes: List[str]) -> str:
    left_pad = 64
    right_pad = 24
    top_pad = 60
    bottom_pad = 96
    plot_x = x0 + left_pad
    plot_y = y0 + top_pad
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bottom_pad
    tick_max = tick_values[-1]
    slot_w = plot_w / len(values)
    bar_w = min(76, slot_w * 0.52)

    parts = []
    parts.append(f'<text x="{x0 + width/2:.1f}" y="{y0 + 24}" text-anchor="middle" font-size="20" font-weight="600" fill="#111">{escape_xml(panel_title)}</text>')
    parts.append(f'<text x="{plot_x:.1f}" y="{y0 + 44}" text-anchor="start" font-size="14" fill="#39424e">{escape_xml(y_label)}</text>')

    for tick in tick_values:
        y = value_to_y(tick, tick_max, plot_y, plot_h)
        parts.append(f'<line x1="{plot_x:.1f}" y1="{y:.1f}" x2="{plot_x + plot_w:.1f}" y2="{y:.1f}" stroke="#e3e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{plot_x - 10:.1f}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="#5b6571">{tick}</text>')

    parts.append(f'<line x1="{plot_x:.1f}" y1="{plot_y:.1f}" x2="{plot_x:.1f}" y2="{plot_y + plot_h:.1f}" stroke="#55606d" stroke-width="1.5"/>')
    parts.append(f'<line x1="{plot_x:.1f}" y1="{plot_y + plot_h:.1f}" x2="{plot_x + plot_w:.1f}" y2="{plot_y + plot_h:.1f}" stroke="#55606d" stroke-width="1.5"/>')

    for i, value in enumerate(values):
        cx = plot_x + slot_w * (i + 0.5)
        bh = (value / tick_max) * plot_h if tick_max > 0 else 0
        bx = cx - bar_w / 2
        by = plot_y + plot_h - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" ry="4" fill="{colors[i]}" stroke="{strokes[i]}" stroke-width="1.5"/>')
        parts.append(f'<text x="{cx:.1f}" y="{by - 8:.1f}" text-anchor="middle" font-size="12" fill="#222">{value:.2f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{plot_y + plot_h + 28:.1f}" text-anchor="middle" font-size="12" fill="#2f3944">{multiline_tspans(labels[i], cx)}</text>')

    return "\n".join(parts)


def build_mean_panel_svg(
    x0: int,
    y0: int,
    width: int,
    height: int,
    panel_title: str,
    y_label: str,
    tick_values: List[int],
    means: List[float],
    stds: List[float],
    labels: List[str],
    colors: List[str],
    strokes: List[str],
) -> str:
    left_pad = 64
    right_pad = 24
    top_pad = 60
    bottom_pad = 96
    plot_x = x0 + left_pad
    plot_y = y0 + top_pad
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bottom_pad
    tick_max = tick_values[-1]
    slot_w = plot_w / len(means)
    bar_w = min(76, slot_w * 0.52)

    parts = []
    parts.append(f'<text x="{x0 + width/2:.1f}" y="{y0 + 24}" text-anchor="middle" font-size="20" font-weight="600" fill="#111">{escape_xml(panel_title)}</text>')
    parts.append(f'<text x="{plot_x:.1f}" y="{y0 + 44}" text-anchor="start" font-size="14" fill="#39424e">{escape_xml(y_label)}</text>')

    for tick in tick_values:
        y = value_to_y(tick, tick_max, plot_y, plot_h)
        parts.append(f'<line x1="{plot_x:.1f}" y1="{y:.1f}" x2="{plot_x + plot_w:.1f}" y2="{y:.1f}" stroke="#e3e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{plot_x - 10:.1f}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="#5b6571">{tick}</text>')

    parts.append(f'<line x1="{plot_x:.1f}" y1="{plot_y:.1f}" x2="{plot_x:.1f}" y2="{plot_y + plot_h:.1f}" stroke="#55606d" stroke-width="1.5"/>')
    parts.append(f'<line x1="{plot_x:.1f}" y1="{plot_y + plot_h:.1f}" x2="{plot_x + plot_w:.1f}" y2="{plot_y + plot_h:.1f}" stroke="#55606d" stroke-width="1.5"/>')

    for i, value in enumerate(means):
        cx = plot_x + slot_w * (i + 0.5)
        bh = (value / tick_max) * plot_h if tick_max > 0 else 0
        bx = cx - bar_w / 2
        by = plot_y + plot_h - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" ry="4" fill="{colors[i]}" stroke="{strokes[i]}" stroke-width="1.5"/>')

        std = stds[i]
        y_plus = value_to_y(min(tick_max, value + std), tick_max, plot_y, plot_h)
        y_minus = value_to_y(max(0.0, value - std), tick_max, plot_y, plot_h)
        cap_w = bar_w * 0.42
        error_bar_color = mix_hex(strokes[i], colors[i], 0.58)
        parts.append(f'<line x1="{cx:.1f}" y1="{y_plus:.1f}" x2="{cx:.1f}" y2="{y_minus:.1f}" stroke="{error_bar_color}" stroke-width="2"/>')
        parts.append(f'<line x1="{cx - cap_w/2:.1f}" y1="{y_plus:.1f}" x2="{cx + cap_w/2:.1f}" y2="{y_plus:.1f}" stroke="{error_bar_color}" stroke-width="2"/>')
        parts.append(f'<line x1="{cx - cap_w/2:.1f}" y1="{y_minus:.1f}" x2="{cx + cap_w/2:.1f}" y2="{y_minus:.1f}" stroke="{error_bar_color}" stroke-width="2"/>')

        parts.append(f'<text x="{cx:.1f}" y="{y_plus - 14:.1f}" text-anchor="middle" font-size="12" fill="#222">{value:.2f} ± {std:.2f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{plot_y + plot_h + 28:.1f}" text-anchor="middle" font-size="12" fill="#2f3944">{multiline_tspans(labels[i], cx)}</text>')

    return "\n".join(parts)


def build_svg(data: dict) -> str:
    width = 1460
    height = 760
    margin = 42
    panel_gap = 42
    panel_w = (width - 2 * margin - panel_gap) // 2
    panel_h = 560
    top_title_y = 40
    y_panels = 88

    labels = [m["display_label"] for m in data["models"]]
    colors = [m["color"] for m in data["models"]]
    strokes = [m["stroke"] for m in data["models"]]
    mean_values = [m["mean_planar_error_mm"] for m in data["models"]]
    std_values = [m["std_planar_error_mm"] for m in data["models"]]
    max_values = [m["max_planar_error_mm"] for m in data["models"]]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="white"/>',
        f'<text x="{width/2:.1f}" y="{top_title_y}" text-anchor="middle" font-size="26" font-weight="700" fill="#111">{escape_xml(TITLE)}</text>',
        f'<text x="{width/2:.1f}" y="{top_title_y + 25}" text-anchor="middle" font-size="{SUBTITLE_FONT_SIZE_SVG}" fill="#5b6571">{escape_xml(SUBTITLE)}</text>',
        build_mean_panel_svg(margin, y_panels, panel_w, panel_h, '(a) Mean planar error (mean ± SD)', 'Mean planar error / mm', MEAN_TICKS, mean_values, std_values, labels, colors, strokes),
        build_bar_panel_svg(margin + panel_w + panel_gap, y_panels, panel_w, panel_h, '(b) Maximum planar error', 'Maximum planar error / mm', MAX_TICKS, max_values, labels, colors, strokes),
        '</svg>',
    ]
    return "\n".join(parts)


def _load_font(size: int, bold: bool = False):
    candidates = []
    if bold:
        candidates += [
            '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
            '/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf',
        ]
    else:
        candidates += [
            '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
            '/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf',
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _text_center(draw, xy, text, font, fill='#111', spacing=2):
    bbox = draw.multiline_textbbox((0,0), text, font=font, align='center', spacing=spacing)
    w = bbox[2]-bbox[0]
    h = bbox[3]-bbox[1]
    draw.multiline_text((xy[0]-w/2, xy[1]-h/2), text, font=font, fill=fill, align='center', spacing=spacing)


def _text_left(draw, xy, text, font, fill='#111'):
    bbox = draw.textbbox((0,0), text, font=font)
    h = bbox[3]-bbox[1]
    draw.text((xy[0], xy[1]-h/2), text, font=font, fill=fill)


def _text_right(draw, xy, text, font, fill='#111'):
    bbox = draw.textbbox((0,0), text, font=font)
    w = bbox[2]-bbox[0]
    h = bbox[3]-bbox[1]
    draw.text((xy[0]-w, xy[1]-h/2), text, font=font, fill=fill)


def build_bar_panel_png(draw, x0, y0, width, height, panel_title, y_label, tick_values, values, labels, colors, strokes, fonts):
    left_pad = 64
    right_pad = 24
    top_pad = 60
    bottom_pad = 96
    plot_x = x0 + left_pad
    plot_y = y0 + top_pad
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bottom_pad
    tick_max = tick_values[-1]
    slot_w = plot_w / len(values)
    bar_w = min(76, slot_w * 0.52)

    _text_center(draw, (x0 + width/2, y0 + 22), panel_title, fonts['panel'], '#111')
    _text_left(draw, (plot_x, y0 + 44), y_label, fonts['axis'], '#39424e')

    for tick in tick_values:
        y = value_to_y(tick, tick_max, plot_y, plot_h)
        draw.line((plot_x, y, plot_x + plot_w, y), fill='#e3e7eb', width=1)
        _text_right(draw, (plot_x - 10, y), str(tick), fonts['tick'], '#5b6571')

    draw.line((plot_x, plot_y, plot_x, plot_y + plot_h), fill='#55606d', width=2)
    draw.line((plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h), fill='#55606d', width=2)

    for i, value in enumerate(values):
        cx = plot_x + slot_w * (i + 0.5)
        bh = (value / tick_max) * plot_h if tick_max > 0 else 0
        bx = cx - bar_w / 2
        by = plot_y + plot_h - bh
        draw.rounded_rectangle((bx, by, bx + bar_w, plot_y + plot_h), radius=4, fill=colors[i], outline=strokes[i], width=2)
        _text_center(draw, (cx, by - 10), f'{value:.2f}', fonts['tick'], '#222')
        _text_center(draw, (cx, plot_y + plot_h + 34), labels[i], fonts['tick'], '#2f3944', spacing=X_LABEL_LINE_SPACING_PNG)


def build_mean_panel_png(draw, x0, y0, width, height, panel_title, y_label, tick_values, means, stds, labels, colors, strokes, fonts):
    left_pad = 64
    right_pad = 24
    top_pad = 60
    bottom_pad = 96
    plot_x = x0 + left_pad
    plot_y = y0 + top_pad
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bottom_pad
    tick_max = tick_values[-1]
    slot_w = plot_w / len(means)
    bar_w = min(76, slot_w * 0.52)

    _text_center(draw, (x0 + width/2, y0 + 22), panel_title, fonts['panel'], '#111')
    _text_left(draw, (plot_x, y0 + 44), y_label, fonts['axis'], '#39424e')

    for tick in tick_values:
        y = value_to_y(tick, tick_max, plot_y, plot_h)
        draw.line((plot_x, y, plot_x + plot_w, y), fill='#e3e7eb', width=1)
        _text_right(draw, (plot_x - 10, y), str(tick), fonts['tick'], '#5b6571')

    draw.line((plot_x, plot_y, plot_x, plot_y + plot_h), fill='#55606d', width=2)
    draw.line((plot_x, plot_y + plot_h, plot_x + plot_w, plot_y + plot_h), fill='#55606d', width=2)

    for i, value in enumerate(means):
        cx = plot_x + slot_w * (i + 0.5)
        bh = (value / tick_max) * plot_h if tick_max > 0 else 0
        bx = cx - bar_w / 2
        by = plot_y + plot_h - bh
        draw.rounded_rectangle((bx, by, bx + bar_w, plot_y + plot_h), radius=4, fill=colors[i], outline=strokes[i], width=2)

        std = stds[i]
        y_plus = value_to_y(min(tick_max, value + std), tick_max, plot_y, plot_h)
        y_minus = value_to_y(max(0.0, value - std), tick_max, plot_y, plot_h)
        cap_w = bar_w * 0.42
        error_bar_color = mix_hex(strokes[i], colors[i], 0.58)
        draw.line((cx, y_plus, cx, y_minus), fill=error_bar_color, width=2)
        draw.line((cx - cap_w / 2, y_plus, cx + cap_w / 2, y_plus), fill=error_bar_color, width=2)
        draw.line((cx - cap_w / 2, y_minus, cx + cap_w / 2, y_minus), fill=error_bar_color, width=2)

        _text_center(draw, (cx, y_plus - 18), f'{value:.2f} ± {std:.2f}', fonts['tick'], '#222')
        _text_center(draw, (cx, plot_y + plot_h + 34), labels[i], fonts['tick'], '#2f3944', spacing=X_LABEL_LINE_SPACING_PNG)


def build_png(data: dict, output_png: Path) -> None:
    width = 1460
    height = 760
    margin = 42
    panel_gap = 42
    panel_w = (width - 2 * margin - panel_gap) // 2
    panel_h = 560
    top_title_y = 40
    y_panels = 88

    img = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(img)
    fonts = {
        'title': _load_font(26, bold=True),
        'panel': _load_font(20, bold=True),
        'axis': _load_font(14, bold=False),
        'subtitle': _load_font(13, bold=False),
        'tick': _load_font(12, bold=False),
    }

    labels = [m['display_label'] for m in data['models']]
    colors = [m['color'] for m in data['models']]
    strokes = [m['stroke'] for m in data['models']]
    mean_values = [m['mean_planar_error_mm'] for m in data['models']]
    std_values = [m['std_planar_error_mm'] for m in data['models']]
    max_values = [m['max_planar_error_mm'] for m in data['models']]

    _text_center(draw, (width/2, top_title_y), TITLE, fonts['title'], '#111')
    _text_center(draw, (width/2, top_title_y + 25), SUBTITLE, fonts['subtitle'], '#5b6571')
    build_mean_panel_png(draw, margin, y_panels, panel_w, panel_h, '(a) Mean planar error (mean ± SD)', 'Mean planar error / mm', MEAN_TICKS, mean_values, std_values, labels, colors, strokes, fonts)
    build_bar_panel_png(draw, margin + panel_w + panel_gap, y_panels, panel_w, panel_h, '(b) Maximum planar error', 'Maximum planar error / mm', MAX_TICKS, max_values, labels, colors, strokes, fonts)
    img.save(output_png, format='PNG')


def main() -> int:
    data = collect_data()
    Path(OUTPUT_JSON).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    Path(OUTPUT_SVG).write_text(build_svg(data), encoding='utf-8')
    build_png(data, Path(OUTPUT_PNG))
    print(f'[ok] svg: {OUTPUT_SVG}')
    print(f'[ok] png: {OUTPUT_PNG}')
    print(f'[ok] json: {OUTPUT_JSON}')
    for m in data['models']:
        print(m['label'], 'mean', round(m['mean_planar_error_mm'],3), 'max', round(m['max_planar_error_mm'],3), 'count', m['count'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

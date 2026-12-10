"""Generate self-contained theme-aware HTML chart comparing Generalize v1 vs Specialist."""
from __future__ import annotations

import json
import os
from typing import Dict, List


def load_eval_curve(path: str) -> List[Dict]:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return [r for r in rows if "eval_target_score" in r]


def svg_line_chart(
    series: List[Dict],
    y_max: float,
    vlines: List[Dict],
    width: int = 680,
    height: int = 215,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 42, 14, 14, 28
    cw = width - pad_l - pad_r
    ch = height - pad_t - pad_b
    x_max = max(max(pt[0] for pt in s["points"]) for s in series)

    def sx(x: float) -> float:
        return pad_l + (x / max(x_max, 1.0)) * cw

    def sy(y: float) -> float:
        return pad_t + ch - (max(0.0, min(y, y_max)) / max(y_max, 1.0)) * ch

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">',
    ]
    for i in range(5):
        yv = y_max * i / 4
        yy = sy(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-dasharray="3,3" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 7}" y="{yy + 4:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="10.5" font-family="var(--font-mono)">{int(yv)}</text>')

    for m in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        xv = m * 1_000_000
        if xv > x_max * 1.02:
            continue
        xx = sx(xv)
        parts.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ch}" stroke="var(--border)" stroke-opacity="0.35" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{height - 7}" text-anchor="middle" fill="var(--muted-foreground)" font-size="10.5" font-family="var(--font-mono)">{m:.1f}M</text>')

    for vl in vlines:
        xx = sx(vl["x"])
        parts.append(f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + ch}" stroke="{vl["color"]}" stroke-dasharray="4,3" stroke-opacity="0.8" stroke-width="1.2"/>')
        parts.append(f'<text x="{xx + 4:.1f}" y="{pad_t + 12 + vl.get("dy", 0)}" fill="{vl["color"]}" font-size="10" font-family="var(--font-mono)">{vl["label"]}</text>')

    for s in series:
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in s["points"])
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        parts.append(
            f'<polyline fill="none" stroke="{s["color"]}" stroke-width="{s.get("w", 2.2)}"{dash} stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>'
        )
        pk = max(s["points"], key=lambda p: p[1])
        parts.append(f'<circle cx="{sx(pk[0]):.1f}" cy="{sy(pk[1]):.1f}" r="3.6" fill="{s["color"]}"/>')

    parts.append("</svg>")
    return "\n".join(parts)


def svg_grouped_bars(items: List[Dict], y_max: float = 1200.0, width: int = 680, height: int = 225) -> str:
    pad_l, pad_r, pad_t, pad_b = 42, 12, 16, 46
    cw = width - pad_l - pad_r
    ch = height - pad_t - pad_b
    n = len(items)
    group_w = cw / max(n, 1)
    bar_w = min(13.0, (group_w - 10.0) / 3.0)

    def sy(y: float) -> float:
        return pad_t + ch - (max(0.0, min(y, y_max)) / max(y_max, 1.0)) * ch

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" style="display:block">',
    ]
    for i in range(5):
        yv = y_max * i / 4
        yy = sy(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="var(--border)" stroke-dasharray="3,3" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{yy + 4:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="10.5" font-family="var(--font-mono)">{int(yv)}</text>')

    # Highlight the 5 unseen mechanic-blocked campaign levels (indices 4..8)
    x_u0 = pad_l + 4 * group_w + 2
    x_u1 = pad_l + 9 * group_w - 2
    parts.append(f'<rect x="{x_u0:.1f}" y="{pad_t}" width="{x_u1 - x_u0:.1f}" height="{ch}" rx="4" fill="var(--muted)" fill-opacity="0.22"/>')
    parts.append(f'<text x="{(x_u0 + x_u1)/2:.1f}" y="{pad_t + ch/2 - 6:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="10.5" font-weight="600">Unseen Mechanics Blocked (0 / -90)</text>')
    parts.append(f'<text x="{(x_u0 + x_u1)/2:.1f}" y="{pad_t + ch/2 + 10:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5">River Throw · 3-Item Oven · Moving Raft/Belt</text>')

    for idx, it in enumerate(items):
        gx = pad_l + idx * group_w + group_w * 0.5
        if it.get("divider_before"):
            dx = pad_l + idx * group_w
            parts.append(f'<line x1="{dx:.1f}" y1="{pad_t}" x2="{dx:.1f}" y2="{pad_t + ch + 34}" stroke="var(--border)" stroke-width="1.2" stroke-dasharray="4,3"/>')
        vals = [
            (it["gen"], "var(--chart-1)"),
            (it["spec"], "var(--chart-2)"),
            (it["exp"], "var(--chart-4)"),
        ]
        total_bw = bar_w * 3 + 4
        x0 = gx - total_bw * 0.5
        for bi, (v, col) in enumerate(vals):
            bx = x0 + bi * (bar_w + 2)
            by = sy(v)
            bh = max(1.0, pad_t + ch - by)
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            if bi == 0 and v >= 30:
                parts.append(f'<text x="{bx + bar_w*0.5:.1f}" y="{by - 3:.1f}" text-anchor="middle" fill="var(--foreground)" font-size="9.5" font-family="var(--font-mono)">{int(round(v))}</text>')
        lbl_col = "var(--foreground)" if not it["unseen"] else "var(--chart-3)"
        parts.append(f'<text x="{gx:.1f}" y="{pad_t + ch + 15}" text-anchor="middle" fill="{lbl_col}" font-size="10.5" font-weight="600">{it["label"]}</text>')
        parts.append(f'<text x="{gx:.1f}" y="{pad_t + ch + 28}" text-anchor="middle" fill="var(--muted-foreground)" font-size="9.5">{it["sub"]}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main():
    g0 = load_eval_curve("runs/a100_metrics/20261208_150443_a100_generalize_v1_metrics.jsonl")
    g1 = load_eval_curve("runs/a100_metrics/20261208_150443_a100_sushi_1_4_push_metrics.jsonl")
    bench = json.load(open("runs/generalization_benchmark.json", encoding="utf-8"))

    chart1 = svg_line_chart(
        series=[
            {"label": "Gen v1: Target 1-4", "color": "var(--chart-1)", "points": [(r["global_macro_steps"], r["eval_target_score"]) for r in g0]},
            {"label": "Gen v1: Unseen Procgen", "color": "var(--chart-3)", "dash": "5,3", "points": [(r["global_macro_steps"], r["eval_unseen_procgen_mean"]) for r in g0]},
            {"label": "Spec 1-4: Target 1-4", "color": "var(--chart-2)", "w": 1.8, "points": [(r["global_macro_steps"], r["eval_target_score"]) for r in g1]},
            {"label": "Spec 1-4: Unseen Procgen", "color": "var(--chart-5)", "w": 1.6, "dash": "2,3", "points": [(r["global_macro_steps"], r["eval_unseen_procgen_mean"]) for r in g1]},
        ],
        y_max=850.0,
        vlines=[
            {"x": 1_003_520, "color": "var(--chart-2)", "label": "Spec sh=0", "dy": 0},
            {"x": 1_627_136, "color": "var(--chart-1)", "label": "Gen sh=0", "dy": 14},
        ],
    )

    bar_items = []
    short = {
        "s_sushi_1_1": "1-1", "s_sushi_1_2": "1-2", "s_sushi_1_4": "1-4", "s_mine_2_4": "2-4",
        "s_sushi_1_3": "1-3*", "s_rapids_2_1": "2-1*", "s_wizard_3_1": "3-1*", "s_wizard_3_2": "3-2*", "s_sushi_4_1": "4-1*",
    }
    first_unseen = True
    for scene, row in bench["real_levels"].items():
        unseen = not row["seen"]
        bar_items.append({
            "label": short.get(scene, scene),
            "sub": "Unseen" if unseen else "Seen",
            "unseen": unseen,
            "divider_before": unseen and first_unseen,
            "gen": row["generalize_v1"]["mean_score"],
            "spec": row["specialist_1_4"]["mean_score"],
            "exp": row["expert"]["mean_score"],
        })
        if unseen:
            first_unseen = False

    first_pg = True
    for diff, label in [("easy", "PG-Easy"), ("medium", "PG-Med"), ("hard", "PG-Hard")]:
        d = bench["procgen"][diff]
        bar_items.append({
            "label": label,
            "sub": "6 maps",
            "unseen": True,
            "divider_before": first_pg,
            "gen": d["generalize_v1"]["mean_score"],
            "spec": d["specialist_1_4"]["mean_score"],
            "exp": d["expert"]["mean_score"],
        })
        first_pg = False

    max_bar = max(max(x["gen"], x["spec"], x["exp"]) for x in bar_items)
    y_top = max(800.0, float(((int(max_bar) // 200) + 1) * 200))
    chart2 = svg_grouped_bars(bar_items, y_max=y_top)

    best_g0_t = max(g0, key=lambda r: r["eval_target_score"])
    best_g1_t = max(g1, key=lambda r: r["eval_target_score"])
    best_g0_p = max(g0, key=lambda r: r["eval_unseen_procgen_mean"])
    best_g1_p = max(g1, key=lambda r: r["eval_unseen_procgen_mean"])
    seen_gen = [r["generalize_v1"]["mean_score"] for r in bench["real_levels"].values() if r["seen"]]
    seen_spec = [r["specialist_1_4"]["mean_score"] for r in bench["real_levels"].values() if r["seen"]]
    pg_gen = [bench["procgen"][d]["generalize_v1"]["mean_score"] for d in ("easy", "medium", "hard")]
    pg_spec = [bench["procgen"][d]["specialist_1_4"]["mean_score"] for d in ("easy", "medium", "hard")]
    pg_exp = [bench["procgen"][d]["expert"]["mean_score"] for d in ("easy", "medium", "hard")]

    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
  body {{ margin: 0; padding: 0; font-family: var(--font-sans); color: var(--foreground); }}
  .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 14px; }}
  .kpi-label {{ font-size: 11px; color: var(--muted-foreground); margin-bottom: 4px; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; font-family: var(--font-mono); color: var(--foreground); }}
  .kpi-sub {{ font-size: 11px; color: var(--muted-foreground); margin-top: 2px; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius); padding: 14px 16px; margin-bottom: 12px; }}
  .panel:last-child {{ margin-bottom: 0; }}
  .panel-title {{ font-size: 13px; font-weight: 600; color: var(--foreground); margin-bottom: 6px; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 11px; color: var(--muted-foreground); margin-bottom: 8px; }}
  .leg-item {{ display: inline-flex; align-items: center; gap: 5px; }}
  .swatch-line {{ width: 14px; height: 0; border-top: 2.5px solid; display: inline-block; }}
  .swatch-box {{ width: 10px; height: 10px; border-radius: 2px; display: inline-block; }}
  .accent {{ color: var(--chart-1); }}
  .green {{ color: var(--success); }}
</style>
</head>
<body>
  <div class="grid">
    <div class="kpi">
      <div class="kpi-label">Gen v1 Best Target (1-4)</div>
      <div class="kpi-val accent">{best_g0_t['eval_target_score']:.1f}</div>
      <div class="kpi-sub">max {best_g0_t['eval_target_max']:.0f} (vs Spec {best_g1_t['eval_target_score']:.1f})</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Gen v1 Peak Unseen Procgen</div>
      <div class="kpi-val green">{best_g0_p['eval_unseen_procgen_mean']:.1f}</div>
      <div class="kpi-sub">vs Spec {best_g1_p['eval_unseen_procgen_mean']:.1f} (1.84x)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">4 Seen Real Levels Avg</div>
      <div class="kpi-val">{sum(seen_gen)/len(seen_gen):.1f}</div>
      <div class="kpi-sub">Spec: {sum(seen_spec)/len(seen_spec):.1f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">18 Unseen Procgen Avg</div>
      <div class="kpi-val green">{sum(pg_gen)/len(pg_gen):.1f}</div>
      <div class="kpi-sub">Spec: {sum(pg_spec)/len(pg_spec):.1f} | Exp: {sum(pg_exp)/len(pg_exp):.1f}</div>
    </div>
  </div>
  <div class="panel">
    <div class="panel-title">Overnight A100 Curves: Target (s_sushi_1_4) vs Unseen Procgen Zero-Shot</div>
    <div class="legend">
      <span class="leg-item"><span class="swatch-line" style="border-color:var(--chart-1)"></span>Gen v1: Target 1-4</span>
      <span class="leg-item"><span class="swatch-line" style="border-color:var(--chart-3);border-top-style:dashed"></span>Gen v1: Unseen Procgen</span>
      <span class="leg-item"><span class="swatch-line" style="border-color:var(--chart-2)"></span>Spec 1-4: Target 1-4</span>
      <span class="leg-item"><span class="swatch-line" style="border-color:var(--chart-5);border-top-style:dotted"></span>Spec 1-4: Unseen Procgen</span>
    </div>
    {chart1}
  </div>
  <div class="panel">
    <div class="panel-title">Cross-Level Generalization: 9 Real Campaign Levels (* = Unseen) &amp; 18 Unseen Procgen Kitchens</div>
    <div class="legend">
      <span class="leg-item"><span class="swatch-box" style="background:var(--chart-1)"></span>Generalize v1 (GPU0, 55% Procgen)</span>
      <span class="leg-item"><span class="swatch-box" style="background:var(--chart-2)"></span>Specialist 1-4 (GPU1)</span>
      <span class="leg-item"><span class="swatch-box" style="background:var(--chart-4)"></span>Scripted Expert</span>
    </div>
    {chart2}
  </div>
</body>
</html>
"""
    os.makedirs("runs", exist_ok=True)
    out = os.path.abspath("runs/overnight_generalization_report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print("Wrote HTML report:", out)


if __name__ == "__main__":
    main()

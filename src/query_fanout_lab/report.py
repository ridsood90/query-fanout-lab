"""Turn run databases into one HTML page of charts. No JavaScript and no internet needed.

Colour rule: each run keeps its own colour in every chart. Grey is always "the big model alone".
"""

import html
import math
from pathlib import Path

from .metrics import score, summarize
from .store import Store

esc = html.escape
RATIOS = [i / 10 for i in range(11)]
PRICE_MARKS = [(0.2, "by size 0.2"), (0.5, "one provider 0.5")]
MAX_RUNS = 8


# ---------- data ----------

def load_run(path: str) -> dict | None:
    """Read one run database. Returns None if it has no question with both answers."""
    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(path)
    store = Store(str(file))
    questions, subqueries = store.all_questions(), store.all_subqueries()
    stats = summarize(questions, subqueries)
    if not stats.get("questions_compared"):
        return None
    label = file.stem.removeprefix("fanout-") or file.stem
    rows = [
        {
            "id": q["id"], "text": q["text"],
            "fan": score(q["answer"], q["keywords"]),
            "base": score(q["baseline_answer"], q["keywords"]) if q["baseline_answer"] is not None else None,
        }
        for q in questions
    ]
    return {"label": label, "stats": stats, "questions": rows}


def saved_at(stats: dict, ratio: float) -> float:
    """Percent saved against the big model alone, if a small token costs `ratio` of a big one."""
    base = stats["baseline_big_tokens"]
    if not base:
        return 0.0
    return 100 * (1 - (stats["fanout_big_tokens"] + stats["fanout_small_tokens"] * ratio) / base)


def invented_rate(stats: dict) -> float:
    checked = stats["summaries_checked"]
    return 100 * stats["summaries_with_invented_numbers"] / checked if checked else 0.0


# ---------- chart helpers ----------

def nice_scale(lo: float, hi: float, target: int = 5):
    """Round the range out to tidy tick values. Returns (lo, hi, ticks)."""
    span = (hi - lo) or 1.0
    raw = span / target
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw)
    lo_n, hi_n = math.floor(lo / step) * step, math.ceil(hi / step) * step
    count = int(round((hi_n - lo_n) / step))
    return lo_n, hi_n, [lo_n + i * step for i in range(count + 1)]


def spread(ys: list[float], gap: float = 15.0) -> list[float]:
    """Push labels apart vertically so they do not overlap."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def series_var(index: int) -> str:
    return f"--series-{index + 1}"


def bar_path(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    """A bar with rounded top corners and a flat base on the axis."""
    r = max(min(r, w / 2, h), 0)
    return (f"M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z")


def line_chart(runs: list[dict]) -> str:
    """Cost saved against the ratio. Above the zero line fan-out is cheaper."""
    W, H, L, R, T, B = 760, 360, 62, 140, 30, 52
    pw, ph = W - L - R, H - T - B
    ends = [saved_at(r["stats"], x) for r in runs for x in (0.0, 1.0)]
    lo, hi, ticks = nice_scale(min(0, *ends), max(0, *ends))
    # Stagger the break-even labels by their order along the x axis, so close ones do not collide.
    rank = {i: n for n, i in enumerate(sorted(range(len(runs)), key=lambda i: runs[i]["stats"].get("break_even_ratio") or 0))}

    def X(v):
        return L + v * pw

    def Y(v):
        return T + (hi - v) / (hi - lo) * ph

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Cost saved against the small-to-big token price ratio, one line per run">']
    for t in ticks:
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="grid"/>')
        out.append(f'<text x="{L - 8}" y="{Y(t) + 4:.1f}" text-anchor="end" class="tick">{t:g}%</text>')
    out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" class="zero"/>')
    out.append(f'<text x="{L + 6}" y="{Y(0) - 6:.1f}" class="note">cheaper above</text>')
    out.append(f'<text x="{L + 6}" y="{Y(0) + 15:.1f}" class="note">costlier below</text>')
    for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
        out.append(f'<text x="{X(v):.1f}" y="{H - B + 18}" text-anchor="middle" class="tick">{v:g}</text>')
    out.append(f'<text x="{L + pw / 2:.1f}" y="{H - 8}" text-anchor="middle" class="axis-title">'
               "small-model token price ÷ big-model token price</text>")
    out.append(f'<text transform="rotate(-90 15 {T + ph / 2:.1f})" x="15" y="{T + ph / 2:.1f}" '
               'text-anchor="middle" class="axis-title">cost saved vs big model alone</text>')
    for value, name in PRICE_MARKS:
        out.append(f'<line x1="{X(value):.1f}" x2="{X(value):.1f}" y1="{T}" y2="{H - B}" class="mark"/>')
        out.append(f'<text x="{X(value):.1f}" y="{T - 10}" text-anchor="middle" class="note">{esc(name)}</text>')

    for i, run in enumerate(runs):
        var, s = series_var(i), run["stats"]
        out.append(f'<polyline points="{X(0):.1f},{Y(saved_at(s, 0)):.1f} {X(1):.1f},{Y(saved_at(s, 1)):.1f}" '
                   f'fill="none" style="stroke:var({var})" stroke-width="2" stroke-linecap="round"/>')
        for r in (0.2, 0.5, 1.0):
            out.append(f'<circle cx="{X(r):.1f}" cy="{Y(saved_at(s, r)):.1f}" r="4" '
                       f'style="fill:var({var});stroke:var(--surface-1)" stroke-width="2"/>')
        for r in RATIOS:
            tip = f'{run["label"]} at ratio {r:g}: {saved_at(s, r):.1f}% saved'
            out.append(f'<circle cx="{X(r):.1f}" cy="{Y(saved_at(s, r)):.1f}" r="11" fill="transparent">'
                       f'<title>{esc(tip)}</title></circle>')
        be = s.get("break_even_ratio")
        if be is not None and 0 < be <= 1:
            out.append(f'<circle cx="{X(be):.1f}" cy="{Y(0):.1f}" r="5" style="fill:var(--surface-1);stroke:var({var})" '
                       f'stroke-width="2"><title>{esc(run["label"])} break-even ratio {be:.2f}</title></circle>')
            out.append(f'<text x="{X(be):.1f}" y="{Y(0) + 32 + 13 * (rank[i] % 2):.1f}" text-anchor="middle" class="label">{be:.2f}</text>')

    label_y = spread([Y(saved_at(r["stats"], 1.0)) for r in runs])
    for i, run in enumerate(runs):
        out.append(f'<text x="{X(1) + 12:.1f}" y="{label_y[i] + 4:.1f}" class="label">'
                   f'{esc(run["label"])} {saved_at(run["stats"], 1.0):.0f}%</text>')
    out.append("</svg>")
    return "\n".join(out)


def bar_chart(groups: list[dict], fmt, y_max: float | None = None, label: str = "", min_top: float = 0) -> str:
    """Grouped bars. groups: [{"label": str, "bars": [(value, css_var, tooltip), ...]}]."""
    W, H, L, R, T, B = 400, 290, 58, 14, 22, 44
    pw, ph = W - L - R, H - T - B
    top = y_max or max(max((v for g in groups for v, _, _ in g["bars"]), default=1) * 1.12, min_top) or 1
    lo, hi, ticks = nice_scale(0, top)
    band = pw / len(groups)

    def Y(v):
        return T + (hi - v) / (hi - lo) * ph

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{esc(label)}">']
    for t in ticks:
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" class="{"zero" if t == 0 else "grid"}"/>')
        out.append(f'<text x="{L - 8}" y="{Y(t) + 4:.1f}" text-anchor="end" class="tick">{fmt(t)}</text>')
    gap = 4
    for gi, group in enumerate(groups):
        bars = group["bars"]
        bw = min(40.0, (band * 0.72 - gap * (len(bars) - 1)) / len(bars))
        cx = L + band * (gi + 0.5)
        start = cx - (len(bars) * bw + gap * (len(bars) - 1)) / 2
        for bi, (value, var, tip) in enumerate(bars):
            x = start + bi * (bw + gap)
            h = max(Y(0) - Y(value), 0)
            if h > 0:
                out.append(f'<path d="{bar_path(x, Y(value), bw, h)}" style="fill:var({var})" class="bar">'
                           f'<title>{esc(tip)}</title></path>')
            out.append(f'<text x="{x + bw / 2:.1f}" y="{Y(value) - 6:.1f}" text-anchor="middle" class="label">{fmt(value)}</text>')
        out.append(f'<text x="{cx:.1f}" y="{H - B + 18}" text-anchor="middle" class="tick">{esc(group["label"])}</text>')
    out.append("</svg>")
    return "\n".join(out)


# ---------- page ----------

CSS = """
:root{color-scheme:light;--surface-1:#fff;--page:#f9f9f9;--text-primary:#191919;--text-secondary:#666;
--grid:#e7e7e7;--axis:#c2c2c2;--baseline:#9a9a9a;
--series-1:#257de0;--series-2:#f47230;--series-3:#00b894;--series-4:#f2a600;
--series-5:#ee7fac;--series-6:#008a17;--series-7:#6a4ce2;--series-8:#ec4647}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--surface-1:#191919;--page:#0b0b0b;
--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#303030;--axis:#474747;--baseline:#7d7d7d;
--series-1:#338ced;--series-2:#e76624;--series-3:#00a888;--series-4:#d28e05;
--series-5:#e24d8b;--series-6:#0aac23;--series-7:#9887ef;--series-8:#eb6263}}
body{margin:0;background:var(--page);color:var(--text-primary);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1000px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:0 0 2px}
.sub,.cap{color:var(--text-secondary);margin:0 0 12px;font-size:14px}
.card{background:var(--surface-1);border:1px solid var(--grid);border-radius:10px;padding:16px 18px;margin:16px 0}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}
.grid2 .card{margin:0}
.legend{display:flex;flex-wrap:wrap;gap:6px 18px;margin:14px 0 0;color:var(--text-secondary);font-size:14px}
.key i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
svg{width:100%;height:auto;display:block}
.grid{stroke:var(--grid);stroke-width:1}.zero{stroke:var(--axis);stroke-width:1.5}
.mark{stroke:var(--axis);stroke-width:1;stroke-dasharray:4 4}
.tick,.note,.axis-title{fill:var(--text-secondary);font-size:12px}
.label{fill:var(--text-primary);font-size:12px;font-weight:600}
.bar:hover{opacity:.8}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--text-secondary);font-weight:600}td.num,th.num{text-align:right}
td.miss{font-weight:700}
details{margin:16px 0}summary{cursor:pointer;font-weight:600;padding:6px 0}
ul{margin:6px 0 0;padding-left:20px;color:var(--text-secondary);font-size:14px}
"""

STAT_ROWS = [
    ("Questions compared", "questions_compared", "{:g}"),
    ("Failed lookups", "failed_subqueries", "{:g}"),
    ("Summaries with invented numbers", "summaries_with_invented_numbers", "{:g}"),
    ("Summaries checked", "summaries_checked", "{:g}"),
    ("Fan-out big-model tokens", "fanout_big_tokens", "{:,.0f}"),
    ("Fan-out small-model tokens", "fanout_small_tokens", "{:,.0f}"),
    ("Baseline big-model tokens", "baseline_big_tokens", "{:,.0f}"),
    ("Big-model tokens saved %", "big_tokens_saved_pct", "{:.1f}"),
    ("Saved % if ratio 0.2", "saved_pct_if_ratio_0.2", "{:.1f}"),
    ("Saved % if ratio 0.5", "saved_pct_if_ratio_0.5", "{:.1f}"),
    ("Saved % if ratio 1.0", "saved_pct_if_ratio_1.0", "{:.1f}"),
    ("Break-even ratio", "break_even_ratio", "{:.2f}"),
    ("Fan-out score", "fanout_score", "{:.2f}"),
    ("Baseline score", "baseline_score", "{:.2f}"),
    ("Plan seconds (sum)", "plan_s_total", "{:.1f}"),
    ("Fetch + summarise seconds (sum)", "fetch_s_total", "{:.1f}"),
    ("Collate seconds (sum)", "collate_s_total", "{:.1f}"),
    ("Baseline seconds (sum)", "baseline_s_total", "{:.1f}"),
]


def _group(runs, value_of, base_of, fmt_tip):
    """One group per run: a coloured bar for fan-out and (optionally) a grey bar for the baseline."""
    groups = []
    for i, run in enumerate(runs):
        bars = [(value_of(run), series_var(i), f'{run["label"]} fan-out: {fmt_tip(value_of(run))}')]
        if base_of:
            bars.append((base_of(run), "--baseline", f'{run["label"]} big model alone: {fmt_tip(base_of(run))}'))
        groups.append({"label": run["label"], "bars": bars})
    return groups


def build_html(runs: list[dict]) -> str:
    if not runs:
        raise ValueError("no runs to report")
    runs = runs[:MAX_RUNS]
    n = lambda v: f"{v:,.0f}"  # noqa: E731
    score_fmt = lambda v: f"{v:.2f}"  # noqa: E731
    pct = lambda v: f"{v:.0f}%"  # noqa: E731

    legend = "".join(
        f'<span class="key"><i style="background:var({series_var(i)})"></i>{esc(r["label"])}</span>'
        for i, r in enumerate(runs)
    ) + '<span class="key"><i style="background:var(--baseline)"></i>big model alone (baseline)</span>'

    panels = [
        ("Big-model tokens", "Fan-out spends fewer big-model tokens than reading the raw text.",
         bar_chart(_group(runs, lambda r: r["stats"]["fanout_big_tokens"], lambda r: r["stats"]["baseline_big_tokens"], n),
                   n, label="Big-model tokens per run, fan-out against baseline")),
        ("Small-model tokens", "The small model reads the raw text instead. Priced at the ratio above, this is the cost that is added.",
         bar_chart(_group(runs, lambda r: r["stats"]["fanout_small_tokens"], None, n), n,
                   label="Small-model tokens per run")),
        ("Answer score", "Share of expected keywords found in the answer (a rough fact check). Higher is better.",
         bar_chart(_group(runs, lambda r: r["stats"]["fanout_score"], lambda r: r["stats"]["baseline_score"], score_fmt),
                   score_fmt, y_max=1.0, label="Answer score per run, fan-out against baseline")),
        ("Summaries with an invented number", "Share of small-model summaries containing a number that is not in their source text. Lower is better.",
         bar_chart(_group(runs, lambda r: invented_rate(r["stats"]), None, pct), pct, min_top=10,
                   label="Share of summaries with an invented number per run")),
    ]
    panel_html = "".join(
        f'<div class="card"><h2>{esc(title)}</h2><p class="cap">{esc(cap)}</p>{svg}</div>'
        for title, cap, svg in panels
    )

    head = "".join(f"<th class=\"num\">{esc(r['label'])}</th>" for r in runs)
    stat_rows = []
    for name, key, fmt in STAT_ROWS:
        cells = []
        for r in runs:
            v = r["stats"].get(key)
            cells.append(f'<td class="num">{fmt.format(v) if v is not None else "–"}</td>')
        stat_rows.append(f"<tr><td>{esc(name)}</td>{''.join(cells)}</tr>")

    question_rows = []
    for idx, q in enumerate(runs[0]["questions"]):
        cells = []
        for r in runs:
            row = r["questions"][idx] if idx < len(r["questions"]) else None
            if not row or row["base"] is None:
                cells.append('<td class="num">–</td>')
                continue
            miss = row["fan"] < row["base"]
            mark = "▼ " if miss else ""
            cells.append(f'<td class="num{" miss" if miss else ""}">{mark}{row["fan"]:.2f} / {row["base"]:.2f}</td>')
        question_rows.append(f"<tr><td>{esc(q['text'])}</td>{''.join(cells)}</tr>")

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>query-fanout-lab: run comparison</title><style>{CSS}</style></head>
<body><main>
<h1>Query fan-out against the big model alone</h1>
<p class="sub">{len(runs)} run(s). Each colour is one run (the small model used). Grey is the big model reading the same fetched text.</p>
<div class="legend">{legend}</div>

<div class="card">
<h2>Where does fan-out start to save money?</h2>
<p class="cap">Cost saved against the baseline, for every possible price of a small-model token relative to a big-model token.
Above the zero line fan-out is cheaper. The ringed number is the break-even ratio, the highest price at which it still wins.</p>
{line_chart(runs)}
</div>

<div class="grid2">{panel_html}</div>

<details><summary>Table view: all numbers</summary>
<div class="card"><table><tr><th>Metric</th>{head}</tr>{''.join(stat_rows)}</table></div></details>

<details><summary>Table view: score per question (fan-out / baseline)</summary>
<div class="card"><table><tr><th>Question</th>{head}</tr>{''.join(question_rows)}</table>
<ul><li>▼ marks a question where fan-out found fewer expected keywords than the baseline.</li></ul></div></details>

<ul>
<li>The cost ratio is a price assumption, which is why the first chart shows every ratio instead of one.</li>
<li>The score is a keyword check, not a real quality grade. The invented-number check misses a real number attached to the wrong claim.</li>
</ul>
</main></body></html>
"""

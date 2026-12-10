#!/usr/bin/env python3
"""Draw the blog figures as SVG from the run files in results/.

Every number in a figure is read here from results/; nothing is typed in by hand.
Run from anywhere:  python3 docs/figures/make_figures.py
Writes docs/figures/{speed,time,quality,pruning}.svg. Standard library only.

Style: one accent (rust, the exact final), everything else in warm greys; values written on the marks;
one strong baseline; near-invisible grid; no legends. Colours and fonts are CSS variables with fallbacks,
so an inlined SVG takes the page's values and a standalone SVG still renders.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIAG = ROOT / "results" / "_diag"
OUT = Path(__file__).resolve().parent

# ---- palette ----
PAPER, INK, SOFT, RULE = "#F3EEE3", "#2F2721", "#6F6255", "#E3DAC9"
ACCENT = "#8A3B2B"            # the exact final, everywhere
GREIGE, GREIGE_DK = "#D9D0BF", "#B9AC96"
# stage fills, adjacent order validated (CVD and normal-vision separation): decode, preprocess, ViT, LLM, transfer
DECODE, PREPROC, VIT, LLM, XFER = "#C59D3A", "#857565", "#4C4E96", "#8E90C4", "#CFC4B0"

FONT = "'EB Garamond', Georgia, serif"
NUM = "font-feature-settings:'lnum','tnum';"
W = 720
MINUS = "−"


def v(name: str, fallback: str) -> str:
    return f"var(--fig-{name}, {fallback})"


def signed(x: float, nd: int = 4) -> str:
    s = f"{x:+.{nd}f}"
    return s.replace("-", MINUS)


# ---- reading the run files ----

def runs(job: str) -> dict[str, Path]:
    with open(DIAG / f"{job}-runs.tsv") as f:
        return {r["arm"]: ROOT / r["run_dir"] for r in csv.DictReader(f, delimiter="\t") if r["run_dir"] != "-"}


def metrics(run: Path) -> dict:
    return json.loads((run / "metrics.json").read_text())


def boot(name: str) -> dict:
    return json.loads((DIAG / f"75801-bootstrap_desc_{name}.json").read_text())["runs"][0]


def stage_split(run: Path) -> tuple[dict[str, float], dict[str, float], int]:
    """Per-video seconds from the CUDA-synchronised stage pass.

    Returns (critical path, worker side, n_videos). In the fast pipeline the decode workers report their own
    decode and CPU preprocess times; those rows come before `transfer` in each video's group and run in parallel
    with the GPU. In the card recipe everything runs in sequence on the main thread.
    """
    rows = list(csv.DictReader(open(run / "stages.csv")))
    assert {r["iteration"] for r in rows} == {"0"}, "expected one stage pass"
    path: dict[str, float] = defaultdict(float)
    worker: dict[str, float] = defaultdict(float)
    fast = metrics(run)["pipeline"] != "baseline"
    n, seen_transfer = 0, False
    for r in rows:
        s, t = r["stage"], float(r["seconds"])
        if s == "decode":
            n, seen_transfer = n + 1, False
        if s == "transfer":
            seen_transfer = True
        if fast and not seen_transfer and s in ("decode", "preprocess"):
            worker[s] += t
        else:
            path[s] += t
    return {k: x / n for k, x in path.items()}, {k: x / n for k, x in worker.items()}, n


# ---- SVG helpers ----

def text(x, y, s, size: float = 15, fill=None, anchor="start", weight=400, style="", title=None) -> str:
    fill = fill or v("ink", INK)
    t = f"<title>{escape(title)}</title>" if title else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-family="{FONT}" font-weight="{weight}" '
            f'text-anchor="{anchor}" style="fill:{fill};{NUM}{style}">{t}{escape(s)}</text>')


def line(x1, y1, x2, y2, stroke, width=1.0, extra="") -> str:
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'style="stroke:{stroke};stroke-width:{width}{extra}"/>')


def hbar(x0, x1, y, h, fill, round_end=True, title=None) -> str:
    """Horizontal bar anchored at x0, 3 px rounded data end on the right."""
    r = min(3.0, max(x1 - x0, 0), h / 2) if round_end else 0.0
    d = (f"M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} V{y + h - r:.1f} "
         f"Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z")
    t = f"<title>{escape(title)}</title>" if title else ""
    return f'<path d="{d}" style="fill:{fill}">{t}</path>'


def vbar(x, w, y_base, y_top, fill, title=None) -> str:
    """Vertical bar standing on the baseline, 3 px rounded top."""
    r = min(3.0, w / 2, max(y_base - y_top, 0))
    d = (f"M{x:.1f},{y_base:.1f} V{y_top + r:.1f} Q{x:.1f},{y_top:.1f} {x + r:.1f},{y_top:.1f} "
         f"H{x + w - r:.1f} Q{x + w:.1f},{y_top:.1f} {x + w:.1f},{y_top + r:.1f} V{y_base:.1f} Z")
    t = f"<title>{escape(title)}</title>" if title else ""
    return f'<path d="{d}" style="fill:{fill}">{t}</path>'


def svg(h: float, body: list[str], label: str, defs: str = "") -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h:.0f}" width="{W}" height="{h:.0f}" '
            f'role="img" aria-label="{escape(label)}">\n{defs}'
            f'<rect width="{W}" height="{h:.0f}" style="fill:{v("paper", PAPER)}"/>\n' + "\n".join(body) + "\n</svg>\n")


def header(title: str, sub: str) -> list[str]:
    return [text(24, 34, title, size=21, weight=500), text(24, 58, sub, size=15, fill=v("soft", SOFT))]


# ---- figure 1: speed ----

def fig_speed() -> str:
    r = runs("75801")
    rows = [("H1", "Model card recipe", v("greige", GREIGE)),
            ("H2", "Exact final", v("accent", ACCENT)),
            ("H3", "Lossy final", v("greige-dk", GREIGE_DK))]
    m = {k: metrics(r[k]) for k, *_ in rows}
    base = m["H1"]["throughput"]["videos_per_sec"]
    n_vid = m["H1"]["workload"]["n_videos"]
    reps = {mm["timing"]["repeats"] for mm in m.values()}
    assert len(reps) == 1
    y_base, plot_h, vmax = 300, 190, 0.8
    bw, gap = 120, 70
    x_start = (W - (3 * bw + 2 * gap)) / 2
    body = header("Throughput", f"Videos encoded per second on one NVIDIA L40S, {n_vid} FineVideo videos, "
                                f"median of {reps.pop()} passes")
    for i, (k, name, col) in enumerate(rows):
        vps = m[k]["throughput"]["videos_per_sec"]
        x = x_start + i * (bw + gap)
        y_top = y_base - plot_h * vps / vmax
        body.append(vbar(x, bw, y_base, y_top, col, title=f"{name}: {vps:.3f} videos/s, {vps / base:.2f}×"))
        body.append(text(x + bw / 2, y_top - 26, f"{vps / base:.2f}×", size=22, anchor="middle", weight=500))
        body.append(text(x + bw / 2, y_top - 8, f"{vps:.3f} videos/s", size=14, anchor="middle",
                         fill=v("soft", SOFT)))
        body.append(text(x + bw / 2, y_base + 24, name, size=16, anchor="middle"))
    body.append(line(x_start - 20, y_base, W - x_start + 20, y_base, v("ink", INK), 1.5))
    return svg(y_base + 44, body, "Videos per second: card recipe, exact final, lossy final")


# ---- figure 2: where the time went ----

def fig_time() -> str:
    r = runs("75453")
    rows = [("dH1", "Model card recipe"), ("dH2", "Exact final"), ("dH3", "Lossy final")]
    segs = [("decode", "Decode", v("decode", DECODE), INK), ("preprocess", "Preprocess", v("preproc", PREPROC), PAPER),
            ("vit", "ViT", v("vit", VIT), PAPER), ("llm", "LLM", v("llm", LLM), INK),
            ("other", "Transfer", v("xfer", XFER), INK)]
    workers = 4
    for k in ("dH2", "dH3"):  # pipeline_args.fast.overlap.workers in the run's config.yaml
        assert f"workers: {workers}" in (r[k] / "config.yaml").read_text()
    data = {}
    for k, _ in rows:
        path, worker, n = stage_split(r[k])
        path["other"] = path.pop("transfer", 0.0) + path.pop("pool", 0.0)
        data[k] = (path, worker, n)
    n_vid = data["dH1"][2]
    x0, x1, smax = 190, 660, 7.0
    px = (x1 - x0) / smax
    bh = 30
    body = header("Where the time goes", f"Seconds per video by stage, {n_vid} videos, "
                                         f"one CUDA-synchronised pass per pipeline")
    top = 96
    ys = {"dH1": top + 22, "dH2": top + 86, "dH3": top + 158}
    bot = ys["dH3"] + bh + 40
    for s in range(1, 8):
        body.append(line(x0 + s * px, top + 6, x0 + s * px, bot - 18, v("rule", RULE), 1))
        body.append(text(x0 + s * px, bot - 2, f"{s} s", size=13, anchor="middle", fill=v("soft", SOFT)))
    for k, name in rows:
        path, worker, _ = data[k]
        y = ys[k]
        body.append(text(24, y + bh / 2 + 5, name, size=16))
        xs = x0
        present = [s for s in segs if path.get(s[0], 0) > 0]
        for j, (key, lab, col, tcol) in enumerate(present):
            w = path[key] * px
            last = j == len(present) - 1
            body.append(hbar(xs, xs + w - (0 if last else 2), y, bh, col, round_end=last,
                             title=f"{name}, {lab}: {path[key]:.2f} s per video"))
            label = f"{lab} {path[key]:.2f} s" if k == "dH1" and w > 120 else lab
            if w - 2 > 7.4 * len(label) + 10:  # label fits inside the segment
                body.append(text(xs + 8, y + bh / 2 + 5, label, size=13.5, fill=v("ink" if tcol == INK else "paper", tcol)))
            elif k == "dH1" and key == "preprocess":  # narrow: label above with a short leader
                cx = xs + w / 2
                body.append(line(cx, y - 2, cx, y - 9, v("soft", SOFT), 0.75))
                body.append(text(cx, y - 13, lab, size=13, anchor="middle", fill=v("soft", SOFT)))
            xs += w
        total = sum(path.values())
        body.append(text(xs + 10, y + bh / 2 + 6, f"{total:.2f} s", size=17, weight=500))
        if worker:
            cpu = sum(worker.values())
            wall = cpu / workers
            yy = y + bh + 4
            body.append(f'<rect x="{x0:.1f}" y="{yy:.1f}" width="{wall * px:.1f}" height="8" '
                        f'style="fill:url(#hatch);stroke:{v("decode", DECODE)};stroke-width:0.75"><title>{escape(name)}: '
                        f'decode, {cpu:.2f} CPU-seconds per video over {workers} workers</title></rect>')
            if k == "dH2":
                body.append(text(x0 + wall * px + 10, yy + 8,
                                 f"Decode moved to {workers} CPU workers, running alongside the GPU",
                                 size=13.5, fill=v("soft", SOFT)))
    body.append(line(x0, top + 6, x0, bot - 18, v("ink", INK), 1.5))
    defs = (f'<defs><pattern id="hatch" width="5" height="5" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><rect width="5" height="5" style="fill:{v("paper", PAPER)}"/>'
            f'<line x1="0" y1="0" x2="0" y2="5" style="stroke:{v("decode", DECODE)};stroke-width:2"/></pattern></defs>\n')
    return svg(bot + 12, body, "Seconds per video by stage for the three pipelines", defs)


# ---- figures 3 and 4: change in NDCG@10 ----

def ci_mark(sc, y, d, lo, hi, col, hollow, title) -> list[str]:
    t = f"<title>{escape(title)}</title>"
    fill = v("paper", PAPER) if hollow else col
    return [f'<line x1="{sc(lo):.1f}" x2="{sc(hi):.1f}" y1="{y:.1f}" y2="{y:.1f}" '
            f'style="stroke:{col};stroke-width:1.5;stroke-linecap:round;opacity:.55">{t}</line>',
            f'<circle cx="{sc(d):.1f}" cy="{y:.1f}" r="4.5" style="fill:{fill};stroke:{col};stroke-width:1.5">{t}</circle>']


def fig_quality() -> str:
    rows = [("H2-H1_ownq", "Exact final", v("accent", ACCENT)), ("H3-H1_ownq", "Lossy final", v("soft", SOFT))]
    b = {k: boot(k) for k, *_ in rows}
    first = next(iter(b.values()))
    x0, x1, lim = 170, 470, 0.004
    sc = lambda t: x0 + (x1 - x0) * (t + lim) / (2 * lim)
    body = header("Retrieval quality", "Change in NDCG@10 against the model card recipe, with 95% intervals")
    top, rh = 104, 38
    bot = top + rh * len(rows)
    for t in (-0.004, -0.002, 0.002, 0.004):
        body.append(line(sc(t), top - 10, sc(t), bot - 8, v("rule", RULE), 1))
        body.append(text(sc(t), bot + 10, signed(t, 3), size=13, anchor="middle", fill=v("soft", SOFT)))
    body.append(line(sc(0), top - 14, sc(0), bot - 8, v("ink", INK), 1.5))
    body.append(text(sc(0), top - 20, f"card recipe, {first['ndcg10_base']:.4f}", size=13.5, anchor="middle",
                     fill=v("soft", SOFT)))
    for i, (k, name, col) in enumerate(rows):
        y = top + 8 + i * rh
        d, (lo, hi) = b[k]["delta_ndcg10"], b[k]["ci"]
        body.append(text(24, y + 5, name, size=16))
        body += ci_mark(sc, y, d, lo, hi, col, False, f"{name}: {signed(d)} [{signed(lo)}, {signed(hi)}]")
        body.append(text(x1 + 24, y + 5, signed(d), size=16, weight=500))
        body.append(text(x1 + 100, y + 5, f"{signed(lo)} to {signed(hi)}", size=14, fill=v("soft", SOFT)))
    return svg(bot + 24, body, "Change in NDCG@10 with 95 percent intervals")


ARMS = [  # arm, label (the family is part of the label, so no legend is needed)
    ("F1", "1 fps"), ("Ppix", "Pixel change, before ViT"), ("Plen", "Pixel change, length-aware, before ViT"),
    ("Pmv", "Motion vectors, before ViT"), ("Prand", "Random, before ViT"), ("Ppost", "Pixel change, after ViT"),
    ("Epost", "Embedding similarity, after ViT"),
    ("F05", "0.5 fps"), ("S1", "1 fps + pixel change"),
    ("F025", "0.25 fps"), ("S05", "0.5 fps + pixel change"),
]
HIGHLIGHT = "Epost"  # the variant the text discusses


def fig_pruning() -> str:
    b = {a: boot(f"{a}-F2") for a, _ in ARMS}
    first = next(iter(b.values()))
    groups: dict[float, list] = defaultdict(list)
    for a, lab in ARMS:
        groups[round(b[a]["video_token_ratio"], 3)].append((a, lab))
    x0, x1, lim = 330, 630, 0.025
    sc = lambda t: x0 + (x1 - x0) * (t + lim) / (2 * lim)
    body = header("Fewer video tokens", "Change in NDCG@10 against the lossy final at 2 fps; "
                                        "hollow dots: the 95% interval crosses zero")
    top = 104
    y = top + 4
    marks = []
    for ratio in sorted(groups, reverse=True):
        marks.append(line(24, y, W - 24, y, v("rule", RULE), 1))
        marks.append(text(24, y + 20, f"{ratio:.0%} of the tokens", size=17, fill=v("soft", SOFT),
                          style="font-variant-caps:all-small-caps;letter-spacing:.06em;"))
        y += 42
        for a, lab in groups[ratio]:
            d, (lo, hi) = b[a]["delta_ndcg10"], b[a]["ci"]
            col = v("accent", ACCENT) if a == HIGHLIGHT else v("ink", INK)
            hollow = lo <= 0 <= hi
            marks.append(text(24, y + 5, lab, size=15.5))
            marks += ci_mark(sc, y, d, lo, hi, col, hollow,
                             f"{lab}: {signed(d)} [{signed(lo)}, {signed(hi)}], NDCG@10 {b[a]['ndcg10_run']:.4f}")
            marks.append(text(x1 + 18, y + 5, signed(d), size=14.5, fill=v("soft", SOFT)))
            y += 26
        y += 6
    bot = y + 4
    for t in (-0.02, -0.01, 0.01, 0.02):
        body.append(line(sc(t), top - 10, sc(t), bot - 12, v("rule", RULE), 1))
        body.append(text(sc(t), bot + 6, signed(t, 2), size=13, anchor="middle", fill=v("soft", SOFT)))
    body.append(line(sc(0), top - 14, sc(0), bot - 12, v("ink", INK), 1.5))
    body.append(text(sc(0), top - 20, f"2 fps, {first['ndcg10_base']:.4f}", size=13.5, anchor="middle",
                     fill=v("soft", SOFT)))
    return svg(bot + 20, body + marks, "Change in NDCG@10 for eleven pruning and frame-rate variants")


def main() -> None:
    for name, fn in [("speed", fig_speed), ("time", fig_time), ("quality", fig_quality), ("pruning", fig_pruning)]:
        (OUT / f"{name}.svg").write_text(fn())
        print("wrote", (OUT / f"{name}.svg").relative_to(ROOT))


if __name__ == "__main__":
    main()

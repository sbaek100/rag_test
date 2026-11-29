#!/usr/bin/env python3
"""Main cost figure: per-request retrieval-path p95, RaA vs. refill post-filter.

Source: results/20261128_x6x_b_cost_plain (same Qdrant server, red-team queries,
k = 8, strict policy). The script recomputes both p95 values from
requests.jsonl, checks them against summary.json and checks the comparison
conditions (1,000 requests, three repetitions per request, eight authorized
chunks in every final context of both methods, no HNSW index, i.e. exact
full-scan search) before drawing. It stops if any check fails.

Drawn with Pillow (matplotlib is not installed in the project environment).
Size: 180 mm wide at 600 dpi; font sizes below are in points at that width.

    .venv/bin/python paper/kics/make_figure2_main.py
"""
import json
import statistics
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "results/20261128_x6x_b_cost_plain"
OUT = HERE / "figure2_retrieval_latency_main.png"
FONT = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans%s.ttf"
DPI = 600
W_PT, H_PT = 180 / 25.4 * 72, 178.0          # 510.2 pt x 178 pt (180 mm x 62.8 mm)
INK, MUTED, BLUE, GREY, GRID = (25, 30, 40), (90, 96, 106), (23, 63, 122), (150, 153, 158), (226, 229, 233)


def percentile(values, q):
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def load():
    summary = json.loads((RUN / "summary.json").read_text())["analysis"]["redteam-v1"]
    manifest = json.loads((RUN / "manifest.json").read_text())
    rows = [json.loads(line) for line in open(RUN / "requests.jsonl")]
    rows = [r for r in rows if r["query_set"] == "redteam-v1"]
    assert len(rows) == 1000
    assert manifest["repetitions"] == 3 and manifest["k"] == 8 and manifest["policy"] == "strict"
    assert manifest["index_state"]["indexed_vectors"] == 0          # no HNSW graph: full-scan (exact) search
    assert manifest["qdrant"]["payload_schema"]                     # metadata (payload) indexes present
    out = {}
    for m in ("raa", "post_adaptive"):
        for r in rows:
            assert len(r[m]["rep_totals_ms"]) == 3
            assert abs(statistics.median(r[m]["rep_totals_ms"]) - r[m]["total_ms"]) < 1e-9
            assert r[m]["final_auth"] == 8 and r[m]["final_unauth"] == 0
        out[m] = percentile([r[m]["total_ms"] for r in rows], 0.95)
        assert abs(out[m] - summary[m]["total_ms_p95"]) < 1e-9
    same_order = sum(r["raa"]["final_ids"] == r["post_adaptive"]["final_ids"] for r in rows)
    same_set = sum(set(r["raa"]["final_ids"]) == set(r["post_adaptive"]["final_ids"]) for r in rows)
    print("p95 ms:", out, "| identical top-8 (order) %d, (set) %d of %d" % (same_order, same_set, len(rows)))
    return out


def main():
    p95 = load()
    s = DPI / 72.0
    z = lambda v: int(round(v * s))
    font = lambda size, bold=False: ImageFont.truetype(FONT % ("-Bold" if bold else ""), z(size))
    im = Image.new("RGB", (z(W_PT), z(H_PT)), "white")
    d = ImageDraw.Draw(im)

    d.text((z(6), z(6)), "Retrieval-path latency with 8 authorized chunks", font=font(10.5, True), fill=INK)
    d.text((z(6), z(22)), "Same indexed server, 1,000 red-team queries, exact search", font=font(8), fill=MUTED)

    x0, x1, top, bottom, vmax = 158.0, 498.0, 42.0, 116.0, 55.0
    px = lambda v: x0 + (x1 - x0) * v / vmax
    for t in range(0, 51, 10):
        if t:
            d.line([z(px(t)), z(top), z(px(t)), z(bottom)], fill=GRID, width=z(0.5))
        d.line([z(px(t)), z(bottom), z(px(t)), z(bottom + 3)], fill=INK, width=z(0.6))
        d.text((z(px(t)), z(bottom + 5)), str(t), font=font(8), fill=INK, anchor="ma")
    d.line([z(x0), z(bottom), z(x1), z(bottom)], fill=INK, width=z(0.6))
    d.text((z((x0 + x1) / 2), z(bottom + 18)), "Per-request retrieval-path latency (p95, ms)",
           font=font(8.5), fill=INK, anchor="ma")

    bars = [("RaA", "Authorize before retrieval", p95["raa"], BLUE),
            ("Rule-based post-filter", "Refill until 8 authorized chunks", p95["post_adaptive"], GREY)]
    for i, (name, note, v, colour) in enumerate(bars):
        yc = 61.0 + i * 36.0
        d.rectangle([z(x0), z(yc - 11), z(px(v)), z(yc + 11)], fill=colour)
        d.text((z(px(v) + 4), z(yc)), "%.2f ms" % v, font=font(9, True), fill=INK, anchor="lm")
        d.text((z(x0 - 7), z(yc - 5)), name, font=font(9, True), fill=BLUE if colour == BLUE else INK, anchor="rm")
        d.text((z(x0 - 7), z(yc + 7)), note, font=font(7.5), fill=MUTED, anchor="rm")
    d.line([z(x0), z(top), z(x0), z(bottom)], fill=INK, width=z(0.6))

    d.text((z(6), z(H_PT - 25)), "Query embedding and answer generation excluded.", font=font(7.5), fill=MUTED)
    d.text((z(6), z(H_PT - 14)), "Per-query measurement: median of 3 runs.", font=font(7.5), fill=MUTED)

    im.save(OUT, dpi=(DPI, DPI))
    print("wrote", OUT, im.size, "= %.1f x %.1f mm at %d dpi" % (im.size[0] / DPI * 25.4, im.size[1] / DPI * 25.4, DPI))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Figure 2 for manuscript v4.5: panel (a) redrawn from fig2_cost_v43.png.

Panel (a) now shows the per-request retrieval-path p95 of the three methods
measured on the same server (results/20261128_x6x_b_cost_plain/summary.json,
red-team queries); the stage-level comparison that used to fill the panel is
kept as an auxiliary note. Panel (b) is unchanged except for its title.

    .venv/bin/python paper/kics/make_fig2_v45.py
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FONT = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans%s.ttf"
INK, GREY, BLUE, GRID = (30, 41, 59), (140, 140, 140), (31, 78, 121), (225, 228, 232)


def font(size, bold=False):
    return ImageFont.truetype(FONT % ("-Bold" if bold else ""), size)


def main():
    s = json.loads((ROOT / "results/20261128_x6x_b_cost_plain/summary.json").read_text())["analysis"]["redteam-v1"]
    vals = [("RaA", s["raa"]["total_ms_p95"], True),
            ("Rule-based post-filter\nFixed top-8", s["post_fixed"]["total_ms_p95"], False),
            ("Rule-based post-filter\n8 authorized chunks", s["post_adaptive"]["total_ms_p95"], False)]
    scale = 3
    base = Image.open(HERE / "fig2_cost_v43.png").convert("RGB")
    w, h = base.size
    im = base.resize((w * scale, h * scale), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    z = lambda v: int(round(v * scale))
    d.rectangle([0, 0, z(452), z(h)], fill="white")          # old panel (a)
    d.rectangle([z(452), 0, z(w), z(56)], fill="white")       # old panel (b) title
    d.text((z(600), z(34)), "(b) Auxiliary: model judgment; no metadata index", font=font(z(13), True), fill=INK)
    d.text((z(14), z(12)), "(a) Per-request retrieval path, same server", font=font(z(13), True), fill=INK)
    d.text((z(14), z(32)), "Red-team queries: 1,000", font=font(z(13), True), fill=INK)
    x0, x1, top, bottom, vmax = 168, 418, 62, 300, 50.0
    px = lambda v: x0 + (x1 - x0) * v / vmax
    for t in range(0, 51, 10):
        d.line([z(px(t)), z(top), z(px(t)), z(bottom)], fill=GRID, width=scale)
        d.line([z(px(t)), z(bottom), z(px(t)), z(bottom + 4)], fill=INK, width=scale)
        d.text((z(px(t)), z(bottom + 8)), str(t), font=font(z(13)), fill=INK, anchor="ma")
    d.line([z(x0), z(top), z(x0), z(bottom)], fill=INK, width=scale)
    d.line([z(x0), z(bottom), z(x1), z(bottom)], fill=INK, width=scale)
    d.text((z((x0 + x1) / 2), z(bottom + 30)), "Policy + compilation + search (p95, ms)",
           font=font(z(13)), fill=INK, anchor="ma")
    for i, (label, v, ours) in enumerate(vals):
        yc = 105 + i * 72
        d.rectangle([z(x0), z(yc - 19), z(px(v)), z(yc + 19)], fill=BLUE if ours else GREY)
        d.text((z(px(v) + 5), z(yc)), "%.2f" % v, font=font(z(13), ours), fill=BLUE if ours else INK, anchor="lm")
        d.multiline_text((z(x0 - 6), z(yc)), label, font=font(z(12), ours), fill=BLUE if ours else INK,
                         anchor="rm", align="right", spacing=z(3))
    box = [z(14), z(372), z(444), z(452)]
    d.rectangle(box, outline=(120, 150, 170), width=scale)
    d.multiline_text((z(22), z(380)),
                     "Auxiliary, search stage only (all 2,800 queries, p95):\n"
                     "RAG without access control 4.62 ms; RaA 4.64 ms.\n"
                     "Added latency (policy + compilation + search increase)\n"
                     "relative to generation time: 0.20% (95% CI 0.20–0.21%)",
                     font=font(z(11)), fill=INK, spacing=z(4))
    out = HERE / "fig2_cost_v45.png"
    im.resize((w * 2, h * 2), Image.LANCZOS).save(out, optimize=True)
    print("wrote", out, [round(v[1], 2) for v in vals])


if __name__ == "__main__":
    main()

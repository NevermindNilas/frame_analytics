"""Draw figures/vship.svg: speed, VRAM and RAM against vship 5.1.2 on CUDA.

    python bench/plot_vship.py
    rsvg-convert -z 2 bench/figures/vship.svg -o bench/figures/vship.png

RTX 3090, uint8 RGB frames in host memory, upload included. Speed: each library at
its best thread count, ours from bench_vship.py, vship from its own test/speedtest.cpp
(with 24 fps instead of 0 for ColorVideoVDP, which makes it score a clip as we do).
Memory: peak of the whole process, VRAM from nvidia-smi and RAM from VmHWM, with the
fewest threads that come within 2% of that speed.
"""

from pathlib import Path

OUT = Path(__file__).resolve().parent / "figures" / "vship.svg"
NAMES = ("SSIMULACRA 2", "Butteraugli", "ColorVideoVDP clip")
#           (ours, vship) for each metric
COLS = [("Speed", "frames per second, higher is better", "fps", True,
         {"1080p": [(1918, 1187), (1360, 189), (874, 309)], "4K": [(482, 239), (356, 45), (244, 50)]}),
        ("VRAM", "whole process, lower is better", "MiB", False,
         {"1080p": [(336, 1608), (558, 1060), (522, 820)], "4K": [(504, 3014), (1012, 4452), (878, 2744)]}),
        ("RAM", "whole process, lower is better", "MiB", False,
         {"1080p": [(904, 245), (906, 246), (1067, 246)], "4K": [(972, 281), (970, 282), (1225, 279)]})]
OURS, THEIRS = "#2a78d6", "#eb6834"
INK, SOFT, LINE, BG = "#0b0b0b", "#52514e", "#c3c2b7", "#fcfcfb"
W, H, X0, ZERO, STEP, ROOM, BAR = 1240, 716, 32, 178, 356, 220, 20
TOP = {"1080p": 180, "4K": 420}
o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
     f'font-family="Inter, Segoe UI, Helvetica, Arial, sans-serif">', f'<rect width="{W}" height="{H}" fill="{BG}"/>']


def text(x, y, s, size=14, fill=INK, weight=400, anchor="start"):
    o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
             f'text-anchor="{anchor}">{s}</text>')


def bar(x, y, w, color):       # square at the baseline, rounded at the end
    r = min(4, w / 2)
    o.append(f'<path d="M{x},{y}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{BAR - 2 * r}a{r},{r} 0 0 1 -{r},{r}h-{w - r:.1f}z" fill="{color}"/>')


text(X0, 42, "frame_analytics 0.11 against vship: faster, less VRAM, more RAM", 22, weight=600)
text(X0, 66, "The three metrics both have, on an RTX 3090. Bold marks the better one.", 14, SOFT)
for x, c, s in ((X0, OURS, "frame_analytics 0.11"), (X0 + 190, THEIRS, "vship 5.1.2")):
    o.append(f'<rect x="{x}" y="86" width="12" height="12" rx="2" fill="{c}"/>')
    text(x + 18, 97, s)
for q, (title, sub, unit, high, data) in enumerate(COLS):
    zero = ZERO + q * STEP
    text(zero, 136, title, 16, weight=600)
    text(zero, 155, sub, 12, SOFT)
    for size, rows in data.items():
        y0 = TOP[size]
        top = max(max(r) for r in rows)
        if q == 0:
            text(X0, y0 + 10, size, 16, weight=600)
        for i, pair in enumerate(rows):
            y = y0 + 20 + i * 66
            if q == 0:
                text(zero - 12, y + BAR + 6, NAMES[i], 14, anchor="end")
            for k, v in enumerate(pair):
                w = ROOM * v / top
                bar(zero, y + k * (BAR + 2), w, (OURS, THEIRS)[k])
                shown = f"{round(v, -1) if v >= 1000 else v:,}"
                best = v == (max(pair) if high else min(pair))
                text(zero + w + 7, y + k * (BAR + 2) + 15, f"{shown} {unit}", 13, weight=600 if best else 400)
        o.append(f'<line x1="{zero}" x2="{zero}" y1="{y0 + 14}" y2="{y0 + 20 + 2 * 66 + 2 * BAR + 8}" stroke="{LINE}"/>')
text(X0, 666, "uint8 RGB frames in host memory, upload included, each library at the thread count that suits it best. "
     "Every panel has its own scale.", 12, SOFT)
text(X0, 684, "About 875 MiB of our RAM is Python and PyTorch, before anything is scored; vship was run from a small C++ program, its own speed test.", 12, SOFT)
o.append("</svg>")
OUT.write_text("\n".join(o), encoding="utf-8")

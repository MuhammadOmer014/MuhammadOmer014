"""Draws the profile artwork.  pip install fonttools brotli uharfbuzz numpy contourpy && python source/build.py

Text is converted to outlines, so it looks the same everywhere and the README
depends on no outside service. Edit the words in the CONFIG block and re-run.
"""
import io, json
from pathlib import Path
import contourpy
import numpy as np
import uharfbuzz as hb
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

# ---------- CONFIG ----------
NAME = "Umer Iftikhar"
SKILLS = [("AI and ML", ["PyTorch", "ONNX Runtime", "OpenCV", "Azure OpenAI", "Whisper"]),
          ("Backend", ["Python", "PHP", "Laravel", "MySQL"]),
          ("Apps", ["React", "React Native", "TypeScript", "Kotlin"]),
          ("Running it", ["Docker", "Kubernetes", "Prometheus", "Microsoft Azure"])]
# ----------------------------

HERE = Path(__file__).parent
OUT = HERE.parent / "assets"
# colours follow the heatmaps used to plot model output, dark to bright
NIGHT, PLUM, VIOLET, ROSE, ORANGE, CREAM, LILAC = "#150A2E", "#2A1557", "#5B21A6", "#D13C78", "#FF8A4C", "#FFF0B8", "#CDBDF2"
WHITE, VIOLET2 = "#FFFFFF", "#A06BFF"

_fonts = {}
def font(key):
    if key not in _fonts:
        f = TTFont(HERE / "fonts" / f"{key}.woff2"); f.flavor = None
        b = io.BytesIO(); f.save(b)
        _fonts[key] = (f.getGlyphSet(), f.getGlyphOrder(), hb.Font(hb.Face(b.getvalue())), f["head"].unitsPerEm)
    return _fonts[key]

def text(s, x, y, size, fill, w=500, anchor="start", track=0):
    gs, order, hf, upm = font("latin-" + str(w))
    buf = hb.Buffer(); buf.add_str(s); buf.guess_segment_properties(); hb.shape(hf, buf)
    k = size / upm
    width = sum(p.x_advance * k + track for p in buf.glyph_positions)
    cx = x - {"start": 0, "middle": width / 2, "end": width}[anchor]
    pen = SVGPathPen(gs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
    for i, p in zip(buf.glyph_infos, buf.glyph_positions):
        assert i.codepoint, f"missing glyph in {s!r}"
        gs[order[i.codepoint]].draw(TransformPen(pen, (k, 0, 0, -k, cx + p.x_offset * k, y - p.y_offset * k)))
        cx += p.x_advance * k + track
    return f'<path fill="{fill}" d="{pen.getCommands()}"/>'

def rect(x, y, w, h, r, fill, extra=""):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" {extra}/>'

def save(name, w, h, title, body, css=""):
    (OUT / name).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img">'
        f'<title>{title}</title><style>{css}@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}</style>'
        f'<clipPath id="f"><rect width="{w}" height="{h}" rx="14"/></clipPath><g clip-path="url(#f)">{body}</g></svg>', "utf-8")

def line(x, y, w, c, h=8):
    return rect(x, y, w, h, h / 2, c)

# ---------- header: real snapshots of a network learning my name (source/train.py) ----------
def layers(frame, ox, oy, coarse, smooth=False):
    z = np.array(frame, float) / 99
    if coarse: z = z[::3, ::3]
    k = 6 if coarse else 2
    if smooth: z = sum(np.roll(z, d, (0, 1)) * w for d, w in (((0, 0), .36), ((1, 0), .16), ((-1, 0), .16), ((0, 1), .16), ((0, -1), .16)))
    z = np.pad(z, 1); out = ""
    for lv, c in ((.16, "#3B1A7D"), (.32, VIOLET), (.46, ROSE), (.6, ORANGE), (.76, CREAM)):
        polys, offs = contourpy.contour_generator(z=z, fill_type="OuterOffset").filled(lv, 9)
        d = ""
        for pts, off in zip(polys, offs):
            for i, j in zip(off[:-1], off[1:]):
                ring = pts[i:j - 1]
                if len(ring) < 4: continue
                q = np.round((ring - 1) * k + (ox, oy)).astype(int) if coarse else np.round((ring - 1) * k + (ox, oy), 1)
                d += "M" + " ".join(f"{x:g} {y:g}" for x, y in q) + "z"
        out += f'<path fill="{c}" fill-rule="evenodd" d="{d}"/>'
    return out

def learned(data, ox, oy, label_xy, curve_box, size):
    n = len(data["frames"]); cyc, run = 13, 5.6          # seconds: whole cycle, learning part
    css = f"@keyframes last{{0%,{run/cyc*100:.2f}%{{opacity:0}}{run/cyc*100+.01:.2f}%,100%{{opacity:1}}}}.last{{animation:last {cyc}s linear 3 both}}"
    o = ""
    x, y, w, h = curve_box
    lx = lambda t: x + np.log10(max(t, 1)) / np.log10(data["steps"][-1]) * w
    lo, hi = np.log10(min(v for _, v in data["curve"])), np.log10(data["curve"][0][1])
    ly = lambda v: y + (hi - np.log10(v)) / (hi - lo) * h
    o += f'<path d="M{x} {y+h+10}H{x+w}" stroke="{VIOLET}" stroke-width="2"/><path d="M{"L".join(f"{lx(t):.1f} {ly(v):.1f}" for t, v in data["curve"])}" fill="none" stroke="{ROSE}" stroke-width="3" stroke-linejoin="round"/>'
    for i, (st, ls, fr) in enumerate(zip(data["steps"], data["loss_at"], data["frames"])):
        last = i == n - 1
        a, b = i * run / (n - 1) / cyc * 100, (i + 1) * run / (n - 1) / cyc * 100
        if not last:
            css += f"@keyframes f{i}{{0%{{opacity:{int(i==0)}}}" + (f"{a-.01:.2f}%{{opacity:0}}{a:.2f}%{{opacity:1}}" if i else "") + f"{b:.2f}%{{opacity:1}}{b+.01:.2f}%,100%{{opacity:0}}}}.f{i}{{opacity:0;animation:f{i} {cyc}s linear 3 both}}"
        g = layers(fr, ox, oy, st < 14, last)
        if last:  # keep an earlier step glowing behind the finished one
            g = f'<g opacity=".7">{layers(data["frames"][5], ox, oy, False)}</g>' + g
        g += text(f"Training step {st:,}, error {ls:.{4 if last else 3}f}", *label_xy, size, LILAC, 500, "end" if curve_box[0] > 300 else "start")
        g += f'<circle cx="{lx(st):.1f}" cy="{ly(ls):.1f}" r="7" fill="{CREAM}"/>'
        o += f'<g class="{"last" if last else f"f{i}"}">{g}</g>'
    return o, css

load = lambda n: json.loads((HERE / "data" / f"{n}.json").read_text())
g, css = learned(load("name"), 0, 34, (840, 372), (600, 266, 240, 66), 15)
save("hero.svg", 880, 400, NAME, rect(0, 0, 880, 400, 0, NIGHT) + g
     + text("I'm learning AI and machine learning,", 42, 296, 25, WHITE, 700) + text("and building with it as I go.", 42, 328, 25, WHITE, 700)
     + text("M.Sc. student at TU Ilmenau, Germany", 42, 372, 17, LILAC), css)
g, css = learned(load("name-mobile"), 0, 16, (24, 474), (24, 386, 352, 56), 14.5)
save("hero-mobile.svg", 400, 496, NAME, rect(0, 0, 400, 496, 0, NIGHT) + g
     + text("I'm learning AI and machine", 24, 276, 22, WHITE, 700) + text("learning, and building with it.", 24, 303, 22, WHITE, 700)
     + text("M.Sc. student at TU Ilmenau, Germany", 24, 336, 16.5, LILAC), css)

# ---------- smart glasses: what the camera sees, what the wearer hears ----------
SEE_CSS = """
.b1,.b2{animation:see 8s linear 3 both}.b2{animation-delay:1.2s}
@keyframes see{0%,8%{opacity:0}10%,100%{opacity:1}}
"""
LENS = "M34 0H330C352 0 364 14 362 38L350 150C345 190 318 212 280 212H92C52 212 24 190 18 150L2 38C-1 14 12 0 34 0Z"
def box(x, y, w, h, label, cls):
    t = 12 + len(label) * 10.5
    return (f'<g class="{cls}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="none" stroke="{CREAM}" stroke-width="4"/>'
            + rect(x - 2, y - 30, t, 30, 5, CREAM) + text(label, x + 7, y - 9, 18, NIGHT, 700) + "</g>")
def stairs():
    o = rect(-10, -10, 390, 240, 0, "#3A1C78") + f'<path d="M-10 150H380V230H-10Z" fill="{PLUM}"/>' + rect(28, 24, 52, 78, 4, VIOLET) + rect(300, 24, 44, 78, 4, VIOLET)
    for i in range(6):
        w = 236 - i * 22; y = 178 - i * 22
        o += rect(182 - w / 2, y, w, 22, 0, ("#B8336F", "#8E2A86")[i % 2]) + rect(182 - w / 2, y, w, 5, 0, ORANGE)
    return o + box(64, 60, 236, 142, "stairs", "b1")
def person():
    o = rect(-10, -10, 390, 240, 0, "#3A1C78") + f'<path d="M-10 230L130 96H236L380 230Z" fill="{PLUM}"/><path d="M-10 -10L130 40V96L-10 230ZM380 -10L236 40V96L380 230Z" fill="#48238F"/>'
    o += f'<path d="M166 142L160 204M198 142L206 204" stroke="{VIOLET}" stroke-width="18" stroke-linecap="round"/><rect x="152" y="78" width="60" height="76" rx="22" fill="{ORANGE}"/><circle cx="182" cy="56" r="18" fill="{CREAM}"/>'
    return f'{o[:o.index("<path d=\"M166")]}<g transform="translate(0 14)">{o[o.index("<path d=\"M166"):]}</g>' + box(134, 46, 98, 180, "person", "b2")
def lens(x, y, s, scene, i):
    return (f'<g transform="translate({x} {y}) scale({s})"><clipPath id="l{i}"><path d="{LENS}"/></clipPath><g clip-path="url(#l{i})">{scene}</g>'
            f'<path d="{LENS}" fill="none" stroke="#0A0418" stroke-width="16"/><path d="{LENS}" fill="none" stroke="{LILAC}" stroke-width="2.5" transform="translate(-9 -5.3) scale(1.05)"/></g>')
def says(x, y, s, size):
    bars = "".join(f'<path d="M{x+i*8} {y-size*.32-h/2}v{h}" stroke="{ORANGE}" stroke-width="4" stroke-linecap="round"/>' for i, h in enumerate((8, 18, 26, 14, 22, 10)))
    return bars + text(s, x + 58, y, size, WHITE, 700)
save("glasses.svg", 880, 340, "Smart glasses detecting stairs and a person, and speaking a warning for each", rect(0, 0, 880, 340, 0, PLUM)
     + f'<path d="M405 82Q440 58 475 82" fill="none" stroke="#0A0418" stroke-width="18"/>' + lens(48, 40, 1, stairs(), 1) + lens(470, 40, 1, person(), 2)
     + says(118, 308, "Stairs ahead", 25) + says(530, 308, "Someone approaching", 25), SEE_CSS)
save("glasses-mobile.svg", 400, 560, "Smart glasses detecting stairs and a person, and speaking a warning for each", rect(0, 0, 400, 560, 0, PLUM)
     + lens(27, 30, .95, stairs(), 1) + says(60, 268, "Stairs ahead", 23) + lens(27, 300, .95, person(), 2) + says(60, 538, "Someone approaching", 23), SEE_CSS)

# ---------- skills ----------
def column(x, y, w, head, items, hot):
    o = rect(x, y, w, 4, 2, ORANGE if hot else VIOLET) + text(head, x, y + 38, 25, ORANGE if hot else CREAM, 800)
    return o + "".join(text(t, x, y + 70 + i * 27, 18, WHITE) for i, t in enumerate(items))
alt = "; ".join(f"{h}: {', '.join(i)}" for h, i in SKILLS)
save("skills.svg", 880, 254, alt, rect(0, 0, 880, 254, 0, NIGHT) + "".join(column(40 + i * 206, 40, 182, h, t, i == 0) for i, (h, t) in enumerate(SKILLS)))
save("skills-mobile.svg", 400, 450, alt, rect(0, 0, 400, 450, 0, NIGHT) + "".join(column(24 + (i % 2) * 184, 30 + (i // 2) * 220, 166, h, t, i == 0) for i, (h, t) in enumerate(SKILLS)))

# ---------- autoscaler: the recorded runs, replayed ----------
def series(n):
    d = json.loads((HERE / "data" / f"{n}.json").read_text())["latency"]
    return [(t, v) for t, v in zip(d["t"], d["v"]) if v is not None and v == v and t >= 90]
RUNS = {n: series(n) for n in ("hpa_90", "hpa_70", "custom_autoscaler")}
CHART_CSS = """
.line{stroke-dasharray:1;animation:draw 7s linear 1 both}
@keyframes draw{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}
"""
def chart(name, w, h, x0, x1, y0, y1, head, fs, mobile):
    X = lambda t: x0 + (t - 90) / (780 - 90) * (x1 - x0)
    Y = lambda v: y1 - v / 10 * (y1 - y0)
    o = rect(0, 0, w, h, 0, NIGHT) + head
    for v, l in ((0, "0"), (5, "5 s"), (10, "10 s")):
        o += f'<path d="M{x0} {Y(v):.1f}H{x1}" stroke="#3B1A7D"/>' + text(l, x0 - 9, Y(v) + 5, fs, LILAC, 500, "end")
    for m in ((3, 6, 9, 12) if mobile else (2, 4, 6, 8, 10, 12)):
        o += text(f"{m} min", X(m * 60), y1 + 26, fs, LILAC, 500, "middle")
    o += f'<path d="M{x0} {Y(.5):.1f}H{x1}" stroke="{WHITE}" stroke-dasharray="5 5" opacity=".75"/>'
    o += text("0.5 s" if mobile else "0.5 s target", x1, Y(.5) - 8, fs, WHITE, 500, "end")
    # full line underneath at low strength, so the chart reads even if motion never plays
    for n, c, sw in (("hpa_90", VIOLET2, 3), ("hpa_70", LILAC, 3), ("custom_autoscaler", ORANGE, 5)):
        d = f'd="M{"L".join(f"{X(t):.1f} {Y(v):.1f}" for t, v in RUNS[n])}" fill="none" stroke="{c}" stroke-width="{sw}" stroke-linejoin="round"'
        o += f'<path {d} opacity=".45"/><path class="line" pathLength="1" {d}/>'
    b = fs + 2
    o += text("Kubernetes HPA", X(375), Y(7.6), b, LILAC, 700, "end") + text("70% CPU target", X(375), Y(7.6) + b * 1.25, b, LILAC, 700, "end")
    if mobile:
        o += text("90%", X(684), Y(7.6), b, VIOLET2, 700)
    else:
        o += text("HPA, 90%", X(684), Y(7.6), b, VIOLET2, 700) + text("CPU target", X(684), Y(7.6) + b * 1.25, b, VIOLET2, 700)
    o += text("Our autoscaler", X(100), Y(1.75) if mobile else Y(1.25), b + 2, ORANGE, 700)
    save(name, w, h, "p99 latency of three autoscalers under the same traffic", o, CHART_CSS)
chart("autoscaler.svg", 880, 420, 76, 846, 122, 362,
      text("Serving a model through a traffic spike", 40, 54, 30, WHITE, 800) + text("p99 latency on the same traffic trace, from the recorded runs", 40, 82, 17, LILAC), 14, False)
chart("autoscaler-mobile.svg", 400, 400, 50, 384, 122, 346,
      text("Serving through a spike", 18, 42, 24, WHITE, 800) + text("p99 latency, same traffic trace", 18, 68, 15.5, LILAC), 13, True)

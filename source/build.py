"""Draws the profile artwork.  pip install fonttools brotli uharfbuzz && python source/build.py

Text is converted to outlines, so it looks the same everywhere and the README
depends on no outside service. Edit the words in the CONFIG block and re-run.
"""
import io, json, math
from pathlib import Path
import uharfbuzz as hb
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

# ---------- CONFIG ----------
FIRST, LAST = "Umer", "Iftikhar"
ROLE = "Laravel and React developer"
TAGLINE = "M.Sc. student at TU Ilmenau, open to Werkstudent roles"
TAGLINE_MOBILE = ["M.Sc. student at TU Ilmenau,", "open to Werkstudent roles"]
SKILLS = [("Backend", ["PHP", "Laravel", "MySQL", "Python"]),
          ("Frontend", ["React", "Next.js", "TypeScript", "Tailwind CSS"]),
          ("Mobile", ["React Native", "Expo", "Kotlin"]),
          ("Cloud", ["Microsoft Azure", "Docker", "Kubernetes", "CI/CD"])]
# ----------------------------

HERE = Path(__file__).parent
OUT = HERE.parent / "assets"
COBALT, MIDNIGHT, MIST, APRICOT, WHITE = "#2438E8", "#10164A", "#E6EAFF", "#FFB37A", "#FFFFFF"
SKY, IRIS = "#C3CEFF", "#8294FF"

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

# ---------- hero: the three things I build, joined up ----------
HERO_CSS = """
.pulse{stroke-dasharray:12 300;animation:go 3.5s linear 4 both}
@keyframes go{from{stroke-dashoffset:12}to{stroke-dashoffset:-240}}
"""
def line(x, y, w, c, h=8):
    return rect(x, y, w, h, h / 2, c)
def scene(x, y, s=1):
    """Browser window, phone and server stack, linked by one path."""
    wire = 'd="M80 160V252H215" fill="none" stroke-linejoin="round" stroke-linecap="round"'
    o = f'<path {wire} stroke="{SKY}" stroke-width="3" opacity=".55"/><path class="pulse" {wire} stroke="{APRICOT}" stroke-width="6"/>'
    # browser
    o += rect(0, 0, 248, 168, 12, WHITE) + "".join(f'<circle cx="{18+i*15}" cy="17" r="4.5" fill="{c}"/>' for i, c in enumerate((APRICOT, SKY, SKY)))
    o += rect(0, 33, 248, 1.5, 0, "#D5DBFA") + line(18, 54, 104, MIDNIGHT, 13) + line(18, 78, 78, SKY) + line(18, 94, 90, SKY)
    o += rect(18, 120, 74, 27, 7, COBALT) + rect(140, 52, 90, 95, 9, MIST) + f'<path d="M140 138l28-34 20 20 14-16 28 32v-2a9 9 0 0 1-9 9h-72a9 9 0 0 1-9-9z" fill="{IRIS}"/><circle cx="208" cy="76" r="9" fill="{APRICOT}"/>'
    # phone
    o += rect(206, 104, 104, 196, 19, MIDNIGHT) + rect(213, 111, 90, 182, 13, "#1B2468") + line(244, 118, 28, MIDNIGHT, 6)
    o += f'<circle cx="236" cy="150" r="12" fill="{APRICOT}"/>' + line(254, 141, 36, WHITE, 7) + line(254, 154, 24, IRIS, 6)
    o += "".join(rect(223, 175 + i * 28, 70, 21, 6, "#2C3680") + line(230, 182 + i * 28, (42, 30, 48)[i], SKY, 6) for i in range(3)) + rect(223, 263, 70, 20, 6, WHITE)
    # servers
    for i in range(3):
        yy = 238 + i * 34
        o += rect(6, yy, 148, 28, 7, MIDNIGHT) + f'<circle cx="22" cy="{yy+14}" r="4.5" fill="{APRICOT}"/>' + line(38, yy + 10.5, (70, 52, 62)[i], IRIS, 7)
    return f'<g transform="translate({x} {y}) scale({s})">{o}</g>'

save("hero.svg", 880, 400, f"{FIRST} {LAST}", rect(0, 0, 880, 400, 0, COBALT) + scene(546, 34, .99)
     + text(FIRST, 42, 142, 108, WHITE, 800, track=-3) + text(LAST, 42, 242, 108, WHITE, 800, track=0.5)
     + text(ROLE, 46, 310, 27, APRICOT, 700) + text(TAGLINE, 46, 342, 19, WHITE), HERO_CSS)
save("hero-mobile.svg", 400, 610, f"{FIRST} {LAST}", rect(0, 0, 400, 610, 0, COBALT) + scene(46, 268)
     + text(FIRST, 22, 78, 70, WHITE, 800, track=-2) + text(LAST, 22, 144, 70, WHITE, 800, track=0.4)
     + text(ROLE, 24, 188, 22, APRICOT, 700) + "".join(text(l, 24, 215 + i * 23, 18, WHITE) for i, l in enumerate(TAGLINE_MOBILE)), HERO_CSS)

# ---------- skills ----------
def column(x, y, w, head, items, k=1):
    o = rect(x, y, w, 3, 1.5, COBALT) + text(head, x, y + 36 * k, 25 * k, COBALT, 800)
    return o + "".join(text(t, x, y + (68 + i * 27) * k, 18 * k, MIDNIGHT) for i, t in enumerate(items))
save("skills.svg", 880, 232, "Skills: " + "; ".join(f"{h}: {', '.join(i)}" for h, i in SKILLS), rect(0, 0, 880, 232, 0, MIST)
     + "".join(column(40 + i * 206, 40, 182, h, t) for i, (h, t) in enumerate(SKILLS)))
save("skills-mobile.svg", 400, 420, "Skills", rect(0, 0, 400, 420, 0, MIST)
     + "".join(column(22 + (i % 2) * 186, 28 + (i // 2) * 198, 168, h, t) for i, (h, t) in enumerate(SKILLS)))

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
    o = rect(0, 0, w, h, 0, MIDNIGHT) + head
    for v, l in ((0, "0"), (5, "5 s"), (10, "10 s")):
        o += f'<path d="M{x0} {Y(v):.1f}H{x1}" stroke="#2C3680"/>' + text(l, x0 - 9, Y(v) + 5, fs, SKY, 500, "end")
    for m in ((3, 6, 9, 12) if mobile else (2, 4, 6, 8, 10, 12)):
        o += text(f"{m} min", X(m * 60), y1 + 26, fs, SKY, 500, "middle")
    o += f'<path d="M{x0} {Y(.5):.1f}H{x1}" stroke="{WHITE}" stroke-dasharray="5 5" opacity=".75"/>'
    o += text("0.5 s" if mobile else "0.5 s target", x1, Y(.5) - 8, fs, WHITE, 500, "end")
    # full line underneath at low strength, so the chart reads even if motion never plays
    for n, c, sw in (("hpa_90", IRIS, 3), ("hpa_70", SKY, 3), ("custom_autoscaler", APRICOT, 5)):
        d = f'd="M{"L".join(f"{X(t):.1f} {Y(v):.1f}" for t, v in RUNS[n])}" fill="none" stroke="{c}" stroke-width="{sw}" stroke-linejoin="round"'
        o += f'<path {d} opacity=".45"/><path class="line" pathLength="1" {d}/>'
    b = fs + 2
    o += text("Kubernetes HPA", X(375), Y(7.6), b, SKY, 700, "end") + text("70% CPU target", X(375), Y(7.6) + b * 1.25, b, SKY, 700, "end")
    if mobile:
        o += text("90%", X(684), Y(7.6), b, IRIS, 700)
    else:
        o += text("HPA, 90%", X(684), Y(7.6), b, IRIS, 700) + text("CPU target", X(684), Y(7.6) + b * 1.25, b, IRIS, 700)
    o += text("Our autoscaler", X(100), Y(1.75) if mobile else Y(1.25), b + 2, APRICOT, 700)
    save(name, w, h, "p99 latency of three autoscalers under the same traffic", o, CHART_CSS)
chart("autoscaler.svg", 880, 420, 76, 846, 122, 362,
      text("Autoscaler: calm under a traffic spike", 40, 54, 30, WHITE, 800) + text("p99 latency on the same traffic trace, from the recorded runs", 40, 82, 17, SKY), 14, False)
chart("autoscaler-mobile.svg", 400, 400, 50, 384, 122, 346,
      text("Calm under a traffic spike", 18, 42, 24, WHITE, 800) + text("p99 latency, same traffic trace", 18, 68, 15.5, SKY), 13, True)

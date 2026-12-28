"""Draws the profile artwork.  pip install fonttools brotli uharfbuzz numpy contourpy scipy && python source/build.py

Text is converted to outlines, so it looks the same everywhere and the README
depends on no outside service. Edit the words in the CONFIG block and re-run.
"""
import base64, io, json
from pathlib import Path
import contourpy
from scipy.spatial import Delaunay
import numpy as np
import uharfbuzz as hb
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

# ---------- CONFIG ----------
NAME = "Umer Iftikhar"
ROLES = ["Learning AI and machine learning", "Building apps for smart glasses", "Serving models on Kubernetes", "Laravel and React developer"]
FACTS = [("3+", "years of Laravel"), ("0.09 s", "worst latency"), ("3", "AI projects"), ("20 h", "a week, available")]
PROJECTS = [("AI vision assistant", ["Smart glasses that warn blind", "people about stairs and people."], "React Native, Kotlin, vision AI", "eye"),
            ("Model autoscaler", ["Keeps an image classifier fast", "when traffic suddenly jumps."], "PyTorch, ONNX, Kubernetes", "chart"),
            ("AI health assistant", ["Chat, voice and document", "summaries in two languages."], "Azure OpenAI, Whisper", "pulse")]
TOOLS = [("AI and ML", ["Python", "PyTorch", "ONNX Runtime", "OpenCV", "Azure OpenAI", "Whisper"]),
         ("Web and backend", ["PHP", "Laravel", "MySQL", "React", "Next.js", "TypeScript"]),
         ("Mobile", ["React Native", "Expo", "Kotlin"]),
         ("Cloud", ["Docker", "Kubernetes", "Prometheus", "Azure"])]
# ----------------------------

HERE = Path(__file__).parent
OUT = HERE.parent / "assets"
# navy to teal. The names describe each colour's job.
NIGHT, PLUM, VIOLET, ROSE, ORANGE, CREAM, LILAC = "#050B1F", "#0A1B3F", "#1B4FB8", "#3B8BFF", "#1FE5C3", "#E6FEFF", "#A9C6EC"
WHITE, VIOLET2 = "#FFFFFF", "#5A9BFF"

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

CARD, EDGE = "#0B1939", "#20407C"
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
    for lv, c in ((.16, "#12317A"), (.32, VIOLET), (.46, ROSE), (.6, ORANGE), (.76, CREAM)):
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

# ---------- shared pieces of the scenes ----------
def ground(w, h, gx, gy):
    """Dark panel with a faint grid, a glow behind the subject and a lit edge."""
    grid = "".join(f"M{x} 0V{h}" for x in range(40, w, 40)) + "".join(f"M0 {y}H{w}" for y in range(40, h, 40))
    return (f'<defs><radialGradient id="g" gradientUnits="userSpaceOnUse" cx="{gx}" cy="{gy}" r="330"><stop stop-color="#1767E0" stop-opacity=".6"/><stop offset="1" stop-color="#1767E0" stop-opacity="0"/></radialGradient>'
            f'<linearGradient id="e" x2="1" y2="1"><stop stop-color="{ROSE}"/><stop offset=".5" stop-color="{EDGE}"/><stop offset="1" stop-color="{ORANGE}"/></linearGradient></defs>'
            + rect(0, 0, w, h, 0, NIGHT) + f'<path d="{grid}" stroke="#fff" opacity=".035"/>' + rect(0, 0, w, h, 0, "url(#g)")
            + f'<rect x="1" y="1" width="{w-2}" height="{h-2}" rx="13" fill="none" stroke="url(#e)" stroke-width="2"/>')
def card(x, y, w, h, r=12, edge=EDGE):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{CARD}" stroke="{edge}" stroke-width="1.5"/>'
def brain(cx, cy, k):
    """A brain in side view, drawn as a network: random points inside an outline, joined up."""
    rng = np.random.default_rng(8)
    P = np.array([(-100,8),(-96,-30),(-74,-60),(-40,-80),(0,-88),(42,-80),(76,-58),(98,-24),(100,14),(84,42),(52,52),(46,72),(24,78),(14,56),(-20,56),(-52,54),(-84,40)], float)
    t = np.linspace(0, 1, len(P) + 1)[:-1]; u = np.linspace(0, 1, 34, endpoint=False)
    edge = np.stack([np.interp(u, np.r_[t, 1], np.r_[P[:, i], P[0, i]]) for i in (0, 1)], 1)
    def inside(q):
        x, y = q; c = False
        for (x1, y1), (x2, y2) in zip(P, np.roll(P, 1, 0)):
            if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1: c = not c
        return c
    pts = list(edge)
    while len(pts) < 92:
        q = rng.uniform((-100, -88), (100, 78))
        if inside(q) and min(np.hypot(*(q - p)) for p in pts) > 12: pts.append(q)
    pts = np.array(pts); L = set()
    for tri in Delaunay(pts).simplices:
        if inside(pts[tri].mean(0)): L |= {tuple(sorted((tri[i], tri[i - 1]))) for i in range(3)}
    X = lambda p: (cx + p[0] * k, cy + p[1] * k); o = ""
    for c, side in ((VIOLET2, -1), (ORANGE, 1)):
        d = "".join("M%.1f %.1fL%.1f %.1f" % (*X(pts[i]), *X(pts[j])) for i, j in sorted(L) if (pts[i][0] + pts[j][0] > 0) == (side > 0))
        o += f'<path d="{d}" stroke="{c}" stroke-width="1.1" opacity=".55"/>'
    for n, p in enumerate(pts):
        o += f'<circle class="n{n%4}" cx="{X(p)[0]:.1f}" cy="{X(p)[1]:.1f}" r="{(2.6, 3.8, 2.2, 3.1)[n%4]}" fill="{ORANGE if p[0] > 0 else VIOLET2}"/>'
    return o
NET_CSS = "".join(f".n{i}{{animation:tw 3.2s ease-in-out {i*.8}s 9}}" for i in range(4)) + "@keyframes tw{0%,100%{opacity:1}50%{opacity:.3}}"
PIC = base64.b64encode((HERE / "portrait.webp").read_bytes()).decode()
def portrait(x, y, w, h, i="p"):
    return (f'<clipPath id="{i}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12"/></clipPath>'
            f'<image clip-path="url(#{i})" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMax slice" href="data:image/webp;base64,{PIC}"/>')
def frame(x, y, w, h):
    k = 24
    return f'<path d="M{x} {y+k}V{y}H{x+k}M{x+w-k} {y}H{x+w}V{y+k}M{x+w} {y+h-k}V{y+h}H{x+w-k}M{x+k} {y+h}H{x}V{y+h-k}" fill="none" stroke="{ORANGE}" stroke-width="2.5"/>'
def roles(x, y, w, size):
    n, each = len(ROLES), 2.6; cyc = n * each; css = ""; o = card(x, y, w, size * 2.3, 9) + f'<circle cx="{x+18}" cy="{y+size*1.15}" r="4.5" fill="{ORANGE}"/>'
    for i, r in enumerate(ROLES):
        a, b = i / n * 100, (i + 1) / n * 100
        css += (f"@keyframes r{i}{{0%{{opacity:{int(i==0)}}}" + (f"{a-.1:.1f}%{{opacity:0}}{a+2:.1f}%{{opacity:1}}" if i else "") + f"{b-3:.1f}%{{opacity:1}}{b-.1:.1f}%{{opacity:0}}" + ("99.9%{opacity:0}100%{opacity:1}}" if i == 0 else "100%{opacity:0}}") +
                f".r{i}{{opacity:{int(i==0)};animation:r{i} {cyc}s linear 6}}")
        o += f'<g class="r{i}">{text(r, x + 34, y + size * 1.5, size, WHITE, "mono", track=-.3)}</g>'
    return o, css
def facts(x, y, w, gap, cols, h=66):
    return "".join(card(x + (i % cols) * (w + gap), y + (i // cols) * (h + gap), w, h, 10) + rect(x + 12 + (i % cols) * (w + gap), y - 1 + (i // cols) * (h + gap), 26, 3, 1.5, (ROSE, ORANGE, VIOLET2, CREAM)[i])
                   + text(n, x + 12 + (i % cols) * (w + gap), y + 31 + (i // cols) * (h + gap), 23, WHITE, 800) + text(l, x + 12 + (i % cols) * (w + gap), y + 52 + (i // cols) * (h + gap), 11.6, LILAC)
                   for i, (n, l) in enumerate(FACTS))

def header(name, w, h, data, k, nx, ny, box, pw, body):
    g, css = learned(load(data), 0, 0, (-999, -999), (-900, -900, 100, 50), 10)
    rl, rcss = body[0]
    save(name, w, h, NAME, ground(w, h, box[0] + box[2] / 2, box[1] + box[3] / 2) + f'<g transform="translate({nx} {ny}) scale({k})">{g}</g>'
         + brain(box[0] + box[2] / 2, box[1] + 146, 1.52) + f'<defs><linearGradient id="s"><stop stop-color="#000"/><stop offset=".2" stop-color="#fff"/><stop offset=".8" stop-color="#fff"/><stop offset="1" stop-color="#000"/></linearGradient><mask id="m"><rect x="{box[0]+box[2]/2-pw/2}" y="0" width="{pw}" height="{h}" fill="url(#s)"/></mask></defs><g mask="url(#m)"><image x="{box[0]+box[2]/2-pw/2}" y="{h-2-pw*.9925:.1f}" width="{pw}" height="{pw*.9925:.1f}" href="data:image/webp;base64,{PIC}"/></g>' + rl + body[1], css + rcss + NET_CSS)
header("hero.svg", 880, 400, "name", .6, 14, 44, (552, 20, 310, 340), 310, (roles(36, 218, 474, 16),
       text('umer@ilmenau:~$', 36, 46, 14, ORANGE, "mono") + text('python train.py', 174, 46, 14, LILAC, "mono")
       + text("M.Sc. student at TU Ilmenau, moving from Laravel into AI.", 36, 196, 17, WHITE) + facts(36, 284, 112, 9, 4)))
header("hero-mobile.svg", 400, 858, "name-mobile", 1, 6, 40, (50, 506, 300, 300), 296, (roles(20, 268, 360, 14.5),
       text('umer@ilmenau:~$', 22, 38, 13.5, ORANGE, "mono") + text('python train.py', 152, 38, 13.5, LILAC, "mono")
       + text("M.Sc. student at TU Ilmenau, into AI and ML.", 22, 252, 16, WHITE) + facts(20, 320, 176, 8, 2, 76)))

# ---------- projects ----------
ICONS = {"eye": '<path d="M4 16Q16 3 28 16Q16 29 4 16Z"/><circle cx="16" cy="16" r="4"/>', "chart": '<path d="M5 5V27H27M9 22L14 15L19 18L26 8"/>',
         "pulse": '<path d="M3 17H9L13 7L18 26L22 14L24 17H29"/>', "card": '<rect x="3" y="7" width="26" height="18" rx="3"/><path d="M8 19H15M8 13H12"/>'}
def project(x, y, w, h, p, c, i, tall=False):
    n, d, st, ic = p; t = 50 if tall else 0      # tall: title sits under the icon
    return (card(x, y, w, h, 14) + f'<rect class="lit l{i}" x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="none" stroke="{c}" stroke-width="2.5"/>'
            + f'<rect x="{x+18}" y="{y+18}" width="44" height="44" rx="11" fill="{c}" opacity=".18"/><g transform="translate({x+24} {y+24})" fill="none" stroke="{c}" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">{ICONS[ic]}</g>'
            + text(n, x + (20 if tall else 76), y + (94 if tall else 48), 22, WHITE, 800) + "".join(text(l, x + 20, y + 90 + t * .7 + j * 23, 16.5 if tall else 17, LILAC) for j, l in enumerate(d))
            + rect(x + 20, y + 128 + t * .8, w - 40, 1, 0, EDGE) + text(st, x + 20, y + 150 + t * .9, 12.6 if tall else 13, c, "mono", track=-.4))
LIT_CSS = ".lit{animation:lit 6s linear 5 both}@keyframes lit{0%,33%{opacity:1}38%,100%{opacity:0}}" + "".join(f".l{i}{{animation-delay:{i*2}s}}" for i in range(3))
PC = (ORANGE, ROSE, VIOLET2, CREAM)
alt = "Projects: " + ", ".join(p[0] for p in PROJECTS)
save("projects.svg", 880, 262, alt, ground(880, 262, 440, 131) + "".join(project(24 + i * 281, 24, 270, 214, p, PC[i], i, True) for i, p in enumerate(PROJECTS)), LIT_CSS)
save("projects-mobile.svg", 400, 570, alt, ground(400, 570, 200, 285) + "".join(project(16, 18 + i * 181, 368, 170, p, PC[i], i) for i, p in enumerate(PROJECTS)), LIT_CSS)

# ---------- tools: a scanning beam lights each group ----------
def tools(x, y, cols, w, gap, label):
    o, row, k = "", 0, 0
    for gi, (g, items) in enumerate(TOOLS):
        c = PC[gi]
        o += text(g, x, y + row + 18, 19, c, 800); 
        if label: x0, y0 = x + label, y + row - 8
        else: x0, y0 = x, y + row + 30
        for i, t in enumerate(items):
            cx, cy = x0 + (i % cols) * (w + gap), y0 + (i // cols) * 46
            o += card(cx, cy, w, 38, 9) + f'<rect class="chip" style="animation-delay:{k*.16:.2f}s" x="{cx}" y="{cy}" width="{w}" height="38" rx="9" fill="{c}" fill-opacity=".16" stroke="{c}" stroke-width="1.5"/>'
            o += f'<circle cx="{cx+15}" cy="{cy+19}" r="4" fill="{c}"/>' + text(t, cx + 27, cy + 24.5, 15.5, WHITE, 700); k += 1
        row += (0 if label else 38) + -(-len(items) // cols) * 46 + 14
    return o
CHIP = ".chip{animation:chip 5s ease-out 3 both}@keyframes chip{0%{opacity:0}6%{opacity:1}60%,100%{opacity:.55}}"
alt = "Tools. " + ". ".join(f"{g}: {', '.join(i)}" for g, i in TOOLS)
save("tools.svg", 880, 356, alt, ground(880, 356, 160, 178) + tools(36, 40, 4, 146, 9, 196), CHIP)
save("tools-mobile.svg", 400, 690, alt, ground(400, 690, 200, 200) + tools(20, 26, 2, 175, 10, 0), CHIP)

# ---------- ID badge and path so far ----------
SWING = ".swing{transform-origin:150px -40px;animation:swing 5s ease-in-out 6}@keyframes swing{0%,100%{transform:rotate(0)}25%{transform:rotate(2.6deg)}75%{transform:rotate(-2.6deg)}}"
def badge():
    o = f'<path d="M136 -60H164L160 40H140Z" fill="{ROSE}"/>' + rect(134, 34, 32, 12, 4, LILAC) + f'<circle cx="150" cy="54" r="9" fill="none" stroke="{LILAC}" stroke-width="4"/>'
    o += card(40, 64, 220, 304, 18, ROSE) + rect(128, 72, 44, 8, 4, NIGHT)
    o += rect(84, 92, 132, 132, 14, VIOLET) + portrait(84, 92, 132, 132, "b") + f'<rect x="84" y="92" width="132" height="132" rx="14" fill="none" stroke="{ORANGE}" stroke-width="2.5"/>'
    o += text(NAME, 150, 256, 23, WHITE, 800, "middle") + text("AI and ML student", 150, 279, 15.5, ORANGE, 700, "middle") + rect(62, 292, 176, 1, 0, EDGE)
    return o + text("Ilmenau, Germany", 150, 316, 15, LILAC, 500, "middle") + "".join(rect(76 + i * 7.6, 330, (2, 4, 3, 5)[i * 7 % 4], 22, 0, LILAC) for i in range(20))
PATH = [("2026", "TU Ilmenau, Germany", "M.Sc. Computer and Systems Engineering", ORANGE), ("2023", "Tapy, Dubai", "Laravel Developer, until 2026", ROSE),
        ("2022", "Unity Logic, Sialkot", "Laravel Developer, until 2023", VIOLET2), ("2017", "University of Gujrat", "B.Sc. Computer Science, until 2021", LILAC)]
def path(x, y, k, step):
    P = PATH
    o = f'<path d="M{x+76*k} {y}V{y+step*(len(P)-1)}" stroke="{EDGE}" stroke-width="3"/>'
    for i, (yr, a, b, c) in enumerate(P):
        yy = y + i * step
        o += text(yr, x, yy + 7, 19 * k, c, 800) + f'<circle cx="{x+76*k}" cy="{yy}" r="8" fill="{NIGHT}" stroke="{c}" stroke-width="4"/>' + text(a, x + 102 * k, yy + 2, 21 * k, WHITE, 800) + text(b, x + 102 * k, yy + 25, 16.5 * k, LILAC)
    return o
alt = "Umer Iftikhar, AI and ML student in Ilmenau. TU Ilmenau since 2026, Tapy 2023 to 2026, Unity Logic 2022 to 2023, University of Gujrat 2017 to 2021."
save("badge.svg", 880, 392, alt, ground(880, 392, 170, 200) + f'<g transform="translate(18 0)"><g class="swing">{badge()}</g></g>' + path(350, 66, 1, 84), SWING + NET_CSS)
save("badge-mobile.svg", 400, 700, alt, ground(400, 700, 200, 200) + f'<g transform="translate(50 0)"><g class="swing">{badge()}</g></g>' + path(22, 414, .9, 76), SWING + NET_CSS)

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
    o = rect(-10, -10, 390, 240, 0, "#123064") + f'<path d="M-10 150H380V230H-10Z" fill="{PLUM}"/>' + rect(28, 24, 52, 78, 4, VIOLET) + rect(300, 24, 44, 78, 4, VIOLET)
    for i in range(6):
        w = 236 - i * 22; y = 178 - i * 22
        o += rect(182 - w / 2, y, w, 22, 0, ("#2463D6", "#1B4DAE")[i % 2]) + rect(182 - w / 2, y, w, 5, 0, ORANGE)
    return o + box(64, 60, 236, 142, "stairs", "b1")
def person():
    o = rect(-10, -10, 390, 240, 0, "#123064") + f'<path d="M-10 230L130 96H236L380 230Z" fill="{PLUM}"/><path d="M-10 -10L130 40V96L-10 230ZM380 -10L236 40V96L380 230Z" fill="#18407F"/>'
    o += f'<path d="M166 142L160 204M198 142L206 204" stroke="{VIOLET}" stroke-width="18" stroke-linecap="round"/><rect x="152" y="78" width="60" height="76" rx="22" fill="{ORANGE}"/><circle cx="182" cy="56" r="18" fill="{CREAM}"/>'
    return f'{o[:o.index("<path d=\"M166")]}<g transform="translate(0 14)">{o[o.index("<path d=\"M166"):]}</g>' + box(134, 46, 98, 180, "person", "b2")
def lens(x, y, s, scene, i):
    return (f'<g transform="translate({x} {y}) scale({s})"><clipPath id="l{i}"><path d="{LENS}"/></clipPath><g clip-path="url(#l{i})">{scene}</g>'
            f'<path d="{LENS}" fill="none" stroke="#02050F" stroke-width="16"/><path d="{LENS}" fill="none" stroke="{LILAC}" stroke-width="2.5" transform="translate(-9 -5.3) scale(1.05)"/></g>')
def says(x, y, s, size):
    bars = "".join(f'<path d="M{x+i*8} {y-size*.32-h/2}v{h}" stroke="{ORANGE}" stroke-width="4" stroke-linecap="round"/>' for i, h in enumerate((8, 18, 26, 14, 22, 10)))
    return bars + text(s, x + 58, y, size, WHITE, 700)
save("glasses.svg", 880, 340, "Smart glasses detecting stairs and a person, and speaking a warning for each", rect(0, 0, 880, 340, 0, PLUM)
     + f'<path d="M405 82Q440 58 475 82" fill="none" stroke="#02050F" stroke-width="18"/>' + lens(48, 40, 1, stairs(), 1) + lens(470, 40, 1, person(), 2)
     + says(118, 308, "Stairs ahead", 25) + says(530, 308, "Someone approaching", 25), SEE_CSS)
save("glasses-mobile.svg", 400, 560, "Smart glasses detecting stairs and a person, and speaking a warning for each", rect(0, 0, 400, 560, 0, PLUM)
     + lens(27, 30, .95, stairs(), 1) + says(60, 268, "Stairs ahead", 23) + lens(27, 300, .95, person(), 2) + says(60, 538, "Someone approaching", 23), SEE_CSS)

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
        o += f'<path d="M{x0} {Y(v):.1f}H{x1}" stroke="#12317A"/>' + text(l, x0 - 9, Y(v) + 5, fs, LILAC, 500, "end")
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

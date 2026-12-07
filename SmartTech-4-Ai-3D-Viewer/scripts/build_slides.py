"""Build the presentation (docs/AI_3D_Reconstruction_Viewer.pptx, Norwegian, simple) with python-pptx."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "docs" / "figures"
OUT = ROOT / "docs" / "AI_3D_Reconstruction_Viewer.pptx"
R = json.loads((ROOT / "docs" / "results.json").read_text())

# Palette: deep teal dominates, a vessel-red accent, a cool blue for "AI" elements
DARK = RGBColor(0x0B, 0x3C, 0x49)
TEAL = RGBColor(0x1B, 0x6F, 0x7A)
RED = RGBColor(0xD9, 0x48, 0x3B)
BLUE = RGBColor(0x2E, 0x86, 0xDE)
PURPLE = RGBColor(0x8E, 0x44, 0xAD)
INK = RGBColor(0x22, 0x2B, 0x30)
MUTED = RGBColor(0x5F, 0x6B, 0x73)
TINT = RGBColor(0xE8, 0xF1, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5


# ------------------------------------------------------------------ helpers
def bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def text(slide, x, y, w, h, content, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, italic=False):
    """Text box; ``content`` is a string or a list of (text, options) paragraphs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    paras = content if isinstance(content, list) else [(content, {})]
    for i, (t, o) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = o.get("align", align)
        p.space_after = Pt(o.get("after", 6))
        run = p.add_run()
        run.text = (u"•  " if o.get("bullet") else "") + t
        f = run.font
        f.size = Pt(o.get("size", size))
        f.bold = o.get("bold", bold)
        f.italic = o.get("italic", italic)
        f.name = o.get("font", font)
        f.color.rgb = o.get("color", color)
    return tb


def title(slide, t, sub=None, dark=False):
    text(slide, 0.6, 0.35, W - 1.2, 0.8, t, size=32, bold=True, font=HEAD, color=WHITE if dark else DARK)
    if sub:
        text(slide, 0.6, 1.1, W - 1.2, 0.5, sub, size=16, color=TINT if dark else MUTED, italic=True)


def card(slide, x, y, w, h, fill=TINT, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
    s.shadow.inherit = False
    return s


def picture(slide, name, x, y, w=None, h=None):
    """Insert a figure scaled to fit inside the (w, h) box, centred, keeping aspect ratio."""
    from PIL import Image

    path = FIG / name
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def stat(slide, x, y, w, big, label, color=DARK):
    text(slide, x, y, w, 0.9, big, size=40, bold=True, font=HEAD, color=color)
    text(slide, x, y + 0.85, w, 0.7, label, size=13, color=MUTED)


def table(slide, x, y, w, rows, col_w=None, size=13, header_fill=DARK):
    nr, nc = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(0.38 * nr))
    tbl = shape.table
    if col_w:
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(cw)
    for r in range(nr):
        for c in range(nc):
            cell = tbl.cell(r, c)
            cell.text = str(rows[r][c])
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            para = cell.text_frame.paragraphs[0]
            para.font.size = Pt(size)
            para.font.name = BODY
            para.font.bold = r == 0
            para.font.color.rgb = WHITE if r == 0 else INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if r == 0 else (TINT if r % 2 else WHITE)
    return shape


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def box(slide, x, y, w, h, label, fill, fg=WHITE, size=13):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.15
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.06)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    lines = label.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = ln
        r.font.size = Pt(size if i == 0 else size - 2)
        r.font.bold = i == 0
        r.font.name = BODY
        r.font.color.rgb = fg
    return s


def arrow(slide, x1, y1, x2, y2, color=MUTED):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(2)
    ln = c.line._get_or_add_ln()
    from pptx.oxml.ns import qn

    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle"})
    ln.append(tail)
    return c


def f1(v):
    return f"{v:.1f}"


def f2(v):
    return f"{v:.2f}"


pc = R["phantom_classical"]
mra, vent = R["mra"], R["ventricles"]
sam = R.get("sam2", {})
llm = R.get("llm", {}).get("ollama", {})
pb = R.get("partb", {})


def lecture_tag(slide, label):
    """Small reference to the course lecture in the top-right corner (e.g. 'F3 Segmentation')."""
    text(slide, 0.6, 1.05, 8.0, 0.4, "Fra faget: " + label, size=13, color=TEAL, italic=True)


# ------------------------------------------------------------------ 1 tittel
s = prs.slides.add_slide(BLANK)
bg(s, DARK)
text(s, 0.8, 1.7, 12.0, 1.3, "AI-powered 3D Reconstruction Viewer", size=44, bold=True, font=HEAD, color=WHITE)
text(s, 0.8, 3.0, 11.6, 1.6,
     "Klikk på et organ eller et kar i MR/CT-bilder → segmenter det i 2D og 3D → mål volumet i ml → "
     "bruk KI til å forbedre og kontrollere. Del b: 3D-modell fra 1…N bilder med generativ KI.",
     size=20, color=TINT)
text(s, 0.8, 5.6, 11.5, 0.9, [("Smart Teknologi · del a (60 p) + del b (40 p)", {"size": 16, "color": TINT}),
                              ("Brede Grønningen · kjører lokalt på en 8 GB MacBook", {"size": 16, "color": TINT})])
notes(s, "Åpningssetning: Jeg har laget en app som tar en bunke MR- eller CT-bilder, lar brukeren klikke på et organ eller et kar, "
         "segmenterer det i 2D og 3D med klassisk bildebehandling, måler volumet på to måter og bruker KI til å forbedre og kontrollere "
         "segmenteringen. I del b lager generativ KI en 3D-modell fra 1 til N bilder – og jeg viser hvorfor ett bilde ikke er nok.")

# ------------------------------------------------------------------ 2 agenda / oversikt
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Oversikt: fra bilder til volum, med KI på toppen")
steps = [("1 Data", "DICOM-snitt\n→ 3D-blokk"), ("2 Klikk", "frøpunkt"), ("3 Regionvekst", "2D eller 3D"),
         ("4 Etterbehandling", "rydde masken"), ("5 Volum", "ml, to metoder")]
bw, gap = 2.2, 0.32
for i, (a, b) in enumerate(steps):
    x = 0.6 + i * (bw + gap)
    box(s, x, 1.8, bw, 1.15, f"{a}\n{b}", TEAL, size=15)
    if i < len(steps) - 1:
        arrow(s, x + bw, 2.37, x + bw + gap, 2.37)
text(s, 0.6, 3.35, 6, 0.5, "Del a – KI forbedrer og kontrollerer", size=18, bold=True, color=DARK, font=HEAD)
box(s, 0.6, 3.9, 5.8, 1.0, "KI 1: SAM2\nferdigtrent segmenterings-KI (F3, F5)", BLUE, size=15)
box(s, 6.8, 3.9, 5.9, 1.0, "KI 2: språkmodell (generativ)\nvurderer masken – koden sjekker svaret (F5)", RED, size=15)
text(s, 0.6, 5.2, 6, 0.5, "Del b – 3D-modell fra 1…N bilder", size=18, bold=True, color=DARK, font=HEAD)
box(s, 0.6, 5.75, 5.8, 1.0, "Mange snitt\nterskel (Otsu / KI-plan) → 3D-overflate", DARK, size=15)
box(s, 6.8, 5.75, 5.9, 1.0, "Ett snitt\nTripoSR gjetter dybden (generativ KI)", PURPLE, size=15)
notes(s, "Agenda: data, klassisk segmentering, volum, to KI-deler, og del b. Ryggraden er klassisk og målbar; KI kommer i tillegg "
         "og blir alltid kontrollert.")

# ------------------------------------------------------------------ 3 data
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Dataene: en bunke 2D-snitt blir en 3D-blokk")
lecture_tag(s, "F6 datakube · tidligere Smart Tech-oppgaver (Huffman, pyramider)")
text(s, 0.6, 1.6, 6.2, 5.4, [
    ("Snitt legges oppå hverandre → voksler (3D-piksler) med størrelse i mm", {"bullet": True}),
    ("Volum = antall voksler × størrelsen på én voksel", {"bullet": True}),
    ("CT har fast skala (Hounsfield: vann 0, luft −1000). MR har ingen fast skala", {"bullet": True}),
    ("Snittene sorteres etter posisjon i kroppen, ikke filnavn", {"bullet": True}),
    ("Koblinger til faget:", {"bold": True, "color": DARK, "after": 2}),
    ("3D-blokk = samme idé som datakuben i F6", {"bullet": True}),
    ("Filene er JPEG-lossless: tapsfri koding med Huffman", {"bullet": True}),
    ("640² → 320² ved snitt av 2×2 piksler = ett pyramidenivå", {"bullet": True}),
], size=17)
picture(s, "mra_mesh.png", 7.0, 1.6, 5.8, 4.6)
text(s, 7.0, 6.3, 5.8, 0.6, "MRA av halsen: 69 snitt. Venstre: alle 69 snitt sett forfra som ett bilde (MIP). Høyre: segmenterte kar i 3D.", size=12, color=MUTED, italic=True)
notes(s, "En undersøkelse er mange 2D-bilder. Stablet blir de en 3D-blokk av voksler. Volum er antall voksler ganger voksel-størrelsen. "
         "CT har Hounsfield-skala, MR har ingen fast skala, så terskler må velges per serie. Koblinger: datakuben i forelesning 6, "
         "Huffman/tapsfri koding fra våre tidligere oppgaver, og pyramide-nedskalering. Personvern: bare tekniske felt vises, aldri navn eller dato.")

# ------------------------------------------------------------------ 4 regionvekst
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Klassisk segmentering: terskling og regionvekst")
lecture_tag(s, "F3 · Segmentation")
rg = [("1 Initialization", "brukeren klikker et frø"), ("2 Pixel selection", "se på naboene"),
      ("3 Similarity", "intensitet innenfor intervallet?"), ("4 Expansion", "legg til, gjenta"),
      ("5 Termination", "stopp når ingen flere passer")]
for i, (a, b) in enumerate(rg):
    y = 1.65 + i * 0.98
    box(s, 0.6, y, 2.6, 0.8, a, TEAL, size=14)
    text(s, 3.35, y + 0.12, 3.6, 0.6, b, size=15, anchor=MSO_ANCHOR.MIDDLE)
picture(s, "mra_connectivity.png", 7.0, 1.6, 5.8, 3.6)
text(s, 7.0, 5.3, 5.8, 1.7, [
    ("Terskling alene tar med alt med riktig intensitet; regionvekst bare det som henger sammen med klikket", {"bullet": True, "size": 14}),
    ("Naboskap 6 (flater) vs 26 (også hjørner): 26 følger tynne kar, men lekker lettere", {"bullet": True, "size": 14}),
], size=14)
notes(s, "Stegene er de samme som på lysbildet 'Steps in Region Growing' i forelesning 3: initialization (klikket), pixel selection (naboene), "
         "similarity criterion (intensiteten i intervallet), region expansion og termination. 2D-modus vokser bare i snittet og gir areal; 3D-modus vokser "
         "gjennom hele bunken og gir volum. Figuren: samme frø, bare naboskapet endres – 6-naboskap mister det tynne karet (0,41 ml), 26 følger det (0,87 ml).")

# ------------------------------------------------------------------ 5 lekkasje
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Lekkasje: én terskel kan gi 85 ml eller 2,9 ml")
lecture_tag(s, "F3 · post-processing")
picture(s, "mra_threshold_leak.png", 0.5, 1.55, 12.3, 4.25)
text(s, 0.6, 5.95, 12.2, 1.2, [
    (f"For lav terskel → regionen vokser ut i hele karreet ({mra['leak_ml']:.0f} ml). Riktig terskel → bare vertebral- og basilararteriene "
     f"({mra['voxel_ml']:.1f} ml).", {"bullet": True}),
    ("Etterbehandling (F3: «post-process the binary image»): åpning kutter tynne broer, lukking og hullfylling tetter hull – men kan også spise tynne kar.",
     {"bullet": True}),
], size=15)
notes(s, "Viktigste fenomen å vise: lekkasje. Klassiske metoder er gjennomsiktige og raske, men følsomme for parametre. Det er derfor KI kommer inn senere. "
         "Midtre bilde: åpning med 1 mm kutter lekkasjen, men tar også bort mye av karet.")

# ------------------------------------------------------------------ 6 volum
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Volum på to måter – testet mot fasit")
lecture_tag(s, "F2 · feature-vektor")
card(s, 0.6, 1.6, 5.9, 1.45)
text(s, 0.8, 1.7, 5.5, 1.3, [("1  Vokseltelling", {"bold": True, "color": DARK, "size": 18, "font": HEAD}),
                             ("antall voksler × voksel-størrelse → ml", {"size": 15})])
card(s, 0.6, 3.25, 5.9, 1.45)
text(s, 0.8, 3.35, 5.5, 1.3, [("2  3D-overflate (mesh)", {"bold": True, "color": DARK, "size": 18, "font": HEAD}),
                             ("skall av trekanter rundt masken → volumet innenfor", {"size": 15})])
rows = [["fantom", "fasit", "telling", "mesh"]]
for name, lab in (("sphere", "kule"), ("ellipsoid", "ellipsoide")):
    d = pc[name]["midpoint threshold"]
    rows.append([lab, f"{pc[name]['truth_ml']:.2f} ml", f"{d['voxel_ml']:.2f} ({d['err_voxel_pct']:+.1f} %)", f"{d['mesh_ml']:.2f} ({d['err_mesh_pct']:+.1f} %)"])
table(s, 0.6, 4.95, 5.9, rows, col_w=[1.4, 1.2, 1.65, 1.65], size=14)
picture(s, "phantom_segmentation.png", 7.0, 1.55, 5.8, 4.9)
text(s, 7.0, 6.5, 5.8, 0.6, "Kantvoksler er delvis objekt → telling og mesh avviker litt (partialvolum)", size=12, color=MUTED, italic=True)
notes(s, "To uavhengige volummetoder. På pasientdata finnes ingen fasit, så jeg laget et kunstig fantom (kule og ellipsoide) der volumet kan regnes med formel. "
         "Begge metodene treffer innenfor 0,3 %. Forskjellen mellom metodene skyldes partialvolum: kantvoksler er delvis organ og delvis bakgrunn. "
         "Volum, areal og posisjon er en feature-vektor som i forelesning 2.")

# ------------------------------------------------------------------ 7 ekte data
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Ekte MR-data: kar og ventrikler")
picture(s, "ventricles.png", 0.5, 1.55, 8.2, 3.3)
stat(s, 9.1, 1.7, 3.9, f"{mra['voxel_ml']:.1f} ml", "vertebral- og basilararteriene (MRA)", RED)
stat(s, 9.1, 3.3, 3.9, f"{vent['voxel_ml']:.0f} ml", "laterale ventrikler (T2) – normalt 7–30 ml", BLUE)
text(s, 0.6, 5.1, 12.2, 1.8, [
    (f"Ventriklene: for lav terskel + naboskap 26 lekker ut i all spinalvæske ({vent['leak26_ml']:.0f} ml)", {"bullet": True}),
    ("Kar er tynne rør: en riktig segmentering ser ut som en buktet «pølse» i 3D", {"bullet": True}),
], size=16)
notes(s, "To ekte strukturer: tynne kar på en MRA og ventrikler på T2 med tykke snitt (4,4 mm). Ventrikkelvolumet ligger innenfor normalområdet. "
         "Lekkasjeeksempelet på 391 ml brukes senere til å teste språkmodellen.")

# ------------------------------------------------------------------ 8 SAM2
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "KI 1 – SAM2: ett klikk blir en 3D-maske")
lecture_tag(s, "F3 trender · F5 transformere")
text(s, 0.6, 1.6, 5.9, 3.7, [
    ("Ferdigtrent KI fra Meta (transformer), trent på ~11 mill. bilder + video", {"bullet": True}),
    ("Vi importerte pakken; vi skrev «limet»", {"bullet": True}),
    ("Klikket = prompt; snittene behandles som en film; modellen husker objektet fra snitt til snitt", {"bullet": True}),
    ("Ikke generativ – den lager masker, ikke nytt innhold", {"bullet": True, "bold": True, "color": DARK}),
], size=16)
rows = [["sammenlignet med regionvekst", "Dice"]]
for key, label in (("phantom_ellipsoid", "fantom (ellipsoide)"), ("mra", "MRA-kar"), ("ventricles", "ventrikler")):
    if key in sam:
        rows.append([label, f"{sam[key]['dice']:.2f}"])
table(s, 0.6, 4.75, 5.9, rows, col_w=[4.4, 1.5], size=14)
picture(s, "sam2_comparison.png", 6.8, 1.6, 6.1, 3.6)
text(s, 6.8, 4.75, 6.0, 1.7, "Dice = overlapp mellom to masker (1 = like). Sammenlignes med regionveksten fra side 1, samme klikk. "
     "Uten fasit måler Dice enighet, ikke riktighet.", size=14)
notes(s, "SAM2 = Segment Anything Model 2 fra Meta. Det er KI: et transformer-nettverk som er ferdigtrent. Vi har importert pakken og den minste modellen "
         "og skrevet koden rundt: bildene gjøres om, klikket brukes som instruks, snittene kjøres som en film, og maskene settes sammen til 3D. "
         "Forelesning 3 nevner CNN+transformere i medisinsk segmentering som trenden. Den er ikke generativ. Resultat: nesten perfekt på fantomet, "
         "men den mister tynne kar og sprer seg mellom tykke snitt.")

# ------------------------------------------------------------------ 9 språkmodell
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "KI 2 – generativ språkmodell vurderer masken")
lecture_tag(s, "F5 · transformere / generativ KI")
if (FIG / "llm_input_ollama.png").exists():
    picture(s, "llm_input_ollama.png", 0.5, 1.55, 6.0, 4.5)
text(s, 0.5, 6.15, 6.0, 0.8, "Nøkkelsnitt: 4–5 utvalgte snitt med maskens kant tegnet i rødt", size=12, color=MUTED, italic=True)
text(s, 6.9, 1.6, 5.9, 5.4, [
    ("Qwen2.5-VL (3 mrd. parametre) kjører lokalt – bildene forlater ikke maskinen", {"bullet": True}),
    ("Modellen får se:", {"bold": True, "color": DARK}),
    ("nøkkelsnitt med maskekontur", {"bullet": True}),
    ("MIP: lyseste voksel langs hver stråle → alle kar i ett bilde", {"bullet": True}),
    ("tall vi har målt + normalverdier", {"bullet": True}),
    ("Svarer i fast JSON-format: kvalitet, lekkasjer, nytt intervall, rapport", {"bold": True, "color": DARK}),
], size=16)
notes(s, "Språkmodellen er den generative delen av del a – samme type transformer som GPT. Den kan ikke se alle 69 snittene, så den får nøkkelsnitt "
         "med maskens kant tegnet i rødt, og et MIP-bilde: for hver stråle gjennom bunken tas den lyseste vokselen, slik at alle kar vises i ett bilde "
         "(som en angiografi; skanneren lager selv slike eMIP-serier). I tillegg får den tall vi har målt og en tabell med normalvolum.")

# ------------------------------------------------------------------ 10 hallusinasjon
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Hallusinasjon fanget av kontroll i koden")
lecture_tag(s, "F5 · risiko ved generativ KI")
ans = llm.get("answer") or {}
before, after = llm.get("before_ml", vent["leak26_ml"]), llm.get("after_apply_voxel_ml") or vent["voxel_ml"]
card(s, 0.6, 1.6, 3.9, 3.2, fill=RGBColor(0xFD, 0xEC, 0xEA))
text(s, 0.8, 1.7, 3.5, 3.0, [("KI-en sa", {"bold": True, "color": RED, "size": 20, "font": HEAD}),
                             (f"«{ans.get('quality', 'good')}» om en lekkasje på {before:.0f} ml", {"bullet": True, "size": 15}),
                             ("«391 ml er innenfor 7–30 ml»", {"bullet": True, "size": 15})])
card(s, 4.75, 1.6, 3.9, 3.2)
text(s, 4.95, 1.7, 3.5, 3.0, [("Koden fant", {"bold": True, "color": DARK, "size": 20, "font": HEAD}),
                              ("volumet er for stort", {"bullet": True, "size": 15}),
                              ("kvalitet «good» motsier lekkasjevarselet", {"bullet": True, "size": 15}),
                              ("foreslått intervall er ubrukelig", {"bullet": True, "size": 15})])
card(s, 8.9, 1.6, 3.9, 3.2)
text(s, 9.1, 1.7, 3.5, 3.0, [("Mennesket valgte", {"bold": True, "color": TEAL, "size": 20, "font": HEAD}),
                             (f"{before:.0f} ml → {after:.0f} ml", {"size": 30, "bold": True, "color": TEAL, "font": HEAD}),
                             ("med ett klikk på «Apply»", {"size": 15})])
text(s, 0.6, 5.2, 12.2, 1.8, [
    ("Gyldig format ≠ riktig innhold: modellen svarer sikkert, men feil (hallusinasjon)", {"bullet": True}),
    ("KI foreslår → koden kontrollerer → mennesket bestemmer", {"bullet": True, "bold": True, "color": DARK}),
], size=17)
notes(s, "Det viktigste funnet: den lille lokale modellen ga gyldig JSON, men feil innhold. Den kalte en lekkasje på 391 ml 'good' og skrev at 391 ml er "
         "innenfor 7 til 30 ml. Kontroller i koden (guardrails) sjekker alle tallene og viser motsigelsene. Brukeren bestemmer selv om forslaget brukes. "
         "Forelesning 5 diskuterer risikoen ved generativ KI – her er et konkret, målt eksempel.")

# ------------------------------------------------------------------ 11 del b mange snitt
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Del b: mange snitt – 3D finnes allerede i dataene")
lecture_tag(s, "F3 · Otsu")
picture(s, "partb_auto_mra.png", 0.5, 1.55, 7.3, 5.2)
auto = pb.get("auto_mra", {})
text(s, 8.1, 1.7, 4.8, 5.3, [
    ("Språkmodellen foreslår hva som skal bygges og hvilken terskel", {"bullet": True}),
    ("Den valgte bakgrunnen (45 % av alle voksler) → avvist av koden", {"bullet": True, "color": RED}),
    (f"Otsu (F3) finner terskelen automatisk → hele karreet, {auto.get('voxel_ml', 0):.0f} ml", {"bullet": True}),
    ("Geometrien er alltid målt, aldri gjettet", {"bullet": True, "bold": True, "color": DARK}),
], size=16)
notes(s, "Med mange snitt finnes 3D-informasjonen allerede. KI-ens jobb er bare å automatisere valgene. Den lokale modellen valgte bakgrunnen; "
         "kontrollen avviste planen og Otsu-terskling fra forelesning 3 ble brukt. Otsu deler histogrammet i to grupper med minst mulig variasjon innad.")

# ------------------------------------------------------------------ 12 del b ett snitt
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Del b: ett snitt – generativ KI gjetter dybden")
lecture_tag(s, "F5 · generativ KI")
picture(s, "partb_triposr_vs_truth.png", 0.4, 1.5, 7.6, 5.5)
rows = [["", "generert", "fasit", "feil"]]
for key, label in (("triposr_phantom_ellipsoid", "ellipsoide"), ("triposr_ventricles", "ventrikkel")):
    if key in pb:
        d = pb[key]
        rows.append([label, f"{d['generated_ml']:.1f} ml", f"{d['ground_truth_ml']:.1f} ml", f"{d['error_pct']:+.0f} %"])
table(s, 8.3, 1.7, 4.6, rows, col_w=[1.4, 1.1, 1.1, 1.0], size=14)
text(s, 8.3, 3.1, 4.6, 3.9, [
    ("TripoSR: bilde inn, 3D-modell ut (trent på hverdagsobjekter)", {"bullet": True}),
    ("Ett tverrsnitt passer med uendelig mange 3D-former – en sirkel kan være kule, sylinder eller linse", {"bullet": True}),
    ("Ser plausibelt ut, men er hallusinert – ingen diagnostisk verdi", {"bullet": True, "bold": True, "color": RED}),
], size=15)
notes(s, "TripoSR er en generativ modell: bilde inn, 3D-modell ut. Fra ett snitt mangler all dybdeinformasjon, så modellen gjetter ut fra det den har sett "
         "før – hverdagsobjekter, ikke anatomi. Ellipsen ble en flat plate (−61 %), ventrikkelen en tynn stav (−97 %). Det er poenget: 3D fra ett snitt er et "
         "problem uten entydig løsning (ill-posed).")

# ------------------------------------------------------------------ 13 begrensninger
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Begrensninger")
items = [
    ("Ingen fasit på pasientdata", "Dice måler enighet mellom metoder, ikke riktighet"),
    ("MR har ingen fast skala", "terskler må velges på nytt for hver serie"),
    ("Liten lokal språkmodell", "hallusinerer – derfor kontrollene i koden"),
    ("SAM2 og TripoSR", "trent på hverdagsbilder, ikke medisinske bilder"),
    ("Ikke klinisk bruk", "et læringsverktøy, ikke et diagnoseverktøy"),
]
for i, (h, b) in enumerate(items):
    y = 1.6 + i * 1.08
    card(s, 0.6, y, 12.1, 0.95)
    text(s, 0.85, y + 0.12, 4.0, 0.75, h, size=17, bold=True, color=DARK, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 4.9, y + 0.12, 7.6, 0.75, b, size=16, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Si begrensningene selv før sensor spør. Ingenting her er for klinisk bruk.")

# ------------------------------------------------------------------ 14 konklusjon
s = prs.slides.add_slide(BLANK)
bg(s, DARK)
text(s, 0.8, 0.8, 11.5, 0.9, "Konklusjon", size=40, bold=True, font=HEAD, color=WHITE)
text(s, 0.8, 2.0, 11.7, 4.5, [
    ("Klassisk bildebehandling fra faget (terskling, regionvekst, etterbehandling) er ryggraden – og validert mot fasit", {"bullet": True, "color": WHITE}),
    ("KI (SAM2) gjør ett klikk om til en 3D-maske, men må kontrolleres", {"bullet": True, "color": WHITE}),
    ("Generativ KI er nyttig som assistent, men hallusinerer – koden kontrollerer, mennesket bestemmer", {"bullet": True, "color": WHITE}),
    ("3D fra ett snitt viser hva KI kan «forestille seg» – og hvorfor det ikke er en måling", {"bullet": True, "color": WHITE}),
], size=21)
notes(s, "Oppsummer i tre setninger: klassisk og målbar ryggrad, KI som hjelper, generativ KI som må kontrolleres.")


def check_bounds() -> list[str]:
    """Every shape must lie inside the slide (catches layout mistakes before rendering)."""
    problems = []
    for i, sl in enumerate(prs.slides, 1):
        for sh in sl.shapes:
            if sh.left < 0 or sh.top < 0 or sh.left + sh.width > prs.slide_width + Emu(10) or sh.top + sh.height > prs.slide_height + Emu(10):
                problems.append(f"slide {i}: shape '{sh.name}' outside the slide")
    return problems


if __name__ == "__main__":
    probs = check_bounds()
    prs.save(OUT)
    print(f"saved {OUT} with {len(prs.slides)} slides")
    for p in probs:
        print("WARNING", p)
    sys.exit(1 if probs else 0)

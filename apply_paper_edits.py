"""
apply_paper_edits.py
====================
Applies the reviewer revisions to POSResearch.docx.

The untouched original stays at POSResearch_BACKUP_original.docx. This script
reads that backup and writes POSResearch.docx, so it can be run again safely.

What it does
  1  adds the architecture figure and its subsection to the Methodology
  2  adds the real-dataset methodology, the live-network results subsection,
     the two figures and the metric table that go with them
  3  adds the ablation study as its own section, with a table and a figure
  4  removes the repeated passages the review lists, where it lists them
  5  restructures the Conclusion around the seven requested points
  6  replaces every long dash with a plain hyphen
  7  renumbers the figures that shift because a figure is inserted earlier
"""

import copy
import csv
import os
import re

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches
from docx.text.paragraph import Paragraph

SRC = "POSResearch_BACKUP_original.docx"
DST = "POSResearch.docx"
FIG_WIDTH = Inches(6.2)
W_T = qn("w:t")
MRISK = "Mrisk"          # plain capital M, see normalise_letterforms


# ---------------------------------------------------------------------------
# Finding paragraphs
# ---------------------------------------------------------------------------

def find(doc, prefix, start=0):
    key = prefix.strip()
    for i in range(start, len(doc.paragraphs)):
        if doc.paragraphs[i].text.strip().startswith(key):
            return i
    raise LookupError(f"paragraph not found by prefix: {prefix[:70]!r}")


def find_contains(doc, needle, start=0):
    for i in range(start, len(doc.paragraphs)):
        if needle in doc.paragraphs[i].text:
            return i
    raise LookupError(f"paragraph not found by substring: {needle[:70]!r}")


def find_exact(doc, text, start=0):
    key = text.strip()
    for i in range(start, len(doc.paragraphs)):
        if doc.paragraphs[i].text.strip() == key:
            return i
    raise LookupError(f"paragraph not found exactly: {text[:70]!r}")


# ---------------------------------------------------------------------------
# Editing paragraphs
# ---------------------------------------------------------------------------

def set_text(par, text):
    """
    Replace a paragraph's whole text while keeping its formatting.

    The prose paragraphs here are split into many runs by the spell checker,
    all carrying identical formatting, so writing into the first run and
    dropping the rest leaves the appearance unchanged.
    """
    runs = par.runs
    if not runs:
        par.add_run(text)
        return par
    runs[0].text = text
    for r in runs[1:]:
        r._element.getparent().remove(r._element)
    for t in par._p.iter(W_T):
        t.set(qn("xml:space"), "preserve")
    return par


def replace_spans(par, pattern, repl_fn):
    """
    Regex-replace inside a paragraph even when a match straddles two runs.

    Word often splits a phrase across runs, so a per-run substitution misses
    matches such as "Fig. " followed by "10" in the next run. This walks the
    concatenated text, then writes each replacement into the first text node of
    its match and clears the matched characters from the nodes after it, which
    keeps every other run's formatting untouched.
    """
    nodes = list(par._p.iter(W_T))
    if not nodes:
        return 0
    texts = [n.text or "" for n in nodes]
    matches = list(pattern.finditer("".join(texts)))
    if not matches:
        return 0

    def offsets():
        out, pos = [], 0
        for s in texts:
            out.append(pos)
            pos += len(s)
        return out

    def locate(off, starts):
        for k in range(len(texts) - 1, -1, -1):
            if starts[k] <= off:
                return k, off - starts[k]
        return 0, off

    for m in reversed(matches):
        starts = offsets()
        rep = repl_fn(m)
        ki, oi = locate(m.start(), starts)
        kj, oj = locate(m.end() - 1, starts)
        if ki == kj:
            texts[ki] = texts[ki][:oi] + rep + texts[ki][oj + 1:]
        else:
            texts[ki] = texts[ki][:oi] + rep
            for k in range(ki + 1, kj):
                texts[k] = ""
            texts[kj] = texts[kj][oj + 1:]

    for n, s in zip(nodes, texts):
        n.text = s
        n.set(qn("xml:space"), "preserve")
    return len(matches)


def drop(par):
    par._element.getparent().remove(par._element)


def clone_after(anchor, template, text=None):
    """Deep-copy a template paragraph, place it after anchor, set its text."""
    new_p = copy.deepcopy(template._p)
    _element_of(anchor).addnext(new_p)
    par = Paragraph(new_p, template._parent)
    for r in par.runs[1:]:
        r._element.getparent().remove(r._element)
    if text is not None:
        set_text(par, text)
    return par


def clone_block_after(anchor, template, texts):
    out, cur = [], anchor
    for t in texts:
        cur = clone_after(cur, template, t)
        out.append(cur)
    return out


def _element_of(anchor):
    return anchor if hasattr(anchor, "addnext") else anchor._p


def clone_labelled_after(anchor, template, label, body):
    """
    Clone a limitation paragraph, whose format is a bold label then plain prose.

    The template's first run carries the bold label and a later run carries the
    body, so both are kept and rewritten rather than collapsed into one run,
    which would render the whole paragraph bold.
    """
    new_p = copy.deepcopy(template._p)
    _element_of(anchor).addnext(new_p)
    par = Paragraph(new_p, template._parent)
    runs = par.runs
    bold_runs = [r for r in runs if r.bold]
    plain_runs = [r for r in runs if not r.bold]
    if not bold_runs or not plain_runs:
        # the copy above is already in the document, so drop it before handing
        # over, otherwise it is left behind as a duplicate of the template
        new_p.getparent().remove(new_p)
        return clone_after(anchor, template, label + " " + body)
    bold_runs[0].text = label
    for r in bold_runs[1:]:
        r._element.getparent().remove(r._element)
    plain_runs[0].text = " " + body
    for r in plain_runs[1:]:
        r._element.getparent().remove(r._element)
    for t in par._p.iter(W_T):
        t.set(qn("xml:space"), "preserve")
    return par


def append_to_labelled(par, extra):
    """
    Append a sentence to a paragraph that begins with a bold label.

    set_text would fold the whole paragraph into its first run, which for these
    paragraphs is the bold label, turning the entire entry bold. Writing into
    the last non-bold run instead leaves the label bold and the body plain.
    """
    plain = [r for r in par.runs if not r.bold]
    if not plain:
        return set_text(par, par.text.rstrip() + extra)
    plain[-1].text = plain[-1].text.rstrip() + extra
    for t in par._p.iter(W_T):
        t.set(qn("xml:space"), "preserve")
    return par


def insert_figure_after(anchor, fig_template, image_path, width=FIG_WIDTH):
    """Insert a centred image paragraph modelled on an existing figure."""
    new_p = copy.deepcopy(fig_template._p)
    _element_of(anchor).addnext(new_p)
    par = Paragraph(new_p, fig_template._parent)
    for r in list(par.runs):
        r._element.getparent().remove(r._element)
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.add_run().add_picture(image_path, width=width)
    return par



# ---------------------------------------------------------------------------
# Decorative letterforms
# ---------------------------------------------------------------------------

# Blackboard-bold and script capitals read as decoration rather than notation,
# and the review asked for plain letters throughout. Greek stays as it is:
# theta, tau, phi and the rest are ordinary mathematical notation, not
# ornament.
LETTERFORMS = {
    "\u2133": "M",   # script capital M, the geodesic risk
    "\u2112": "L",   # script capital L, the governance loss
    "\u211d": "R",   # double-struck capital R, Euclidean space
    "\u2102": "C",   # double-struck capital C, the complex numbers
    "\u2115": "N",   # double-struck capital N
    "\u2124": "Z",   # double-struck capital Z
    "\u211a": "Q",   # double-struck capital Q
    "\u1d54a": "S",  # double-struck capital S, the sphere
    "\U0001d4ae": "S",  # script capital S, the simplex
    "\U0001d49e": "C",  # script capital C, the danger region
    "\U0001d4a2": "G",
    "\U0001d4dd": "N",
}


def normalise_letterforms(doc):
    """Replace decorative capitals in running text with plain ones."""
    n = 0
    for t in doc.element.body.iter(W_T):
        if not t.text:
            continue
        new = t.text
        for a, b in LETTERFORMS.items():
            new = new.replace(a, b)
        if new != t.text:
            t.text = new
            t.set(qn("xml:space"), "preserve")
            n += 1
    return n


# Equations in this document are flat images, not Word math objects, so a
# symbol inside one can only be changed by rendering the equation again.
# render_equations.py redraws the affected ones in the same typeface; this maps
# each replacement onto the image it stands in for.
#
# Display equations are keyed by the number printed beside them. Inline
# fragments are keyed by a stable phrase from their paragraph plus the position
# of the image within that paragraph, which survives the renumbering and the
# text edits made earlier in this script.
EQ_DISPLAY = {"(1)": "eq1", "(2)": "eq2", "(6)": "eq6",
              "(7)": "eq7", "(9)": "eq9", "(10)": "eq10"}

EQ_INLINE = [
    ("Chentsov", 0, "inline05"),                      # S_{N-1}
    ("coordinate transformation", 0, "inline06"),      # S^{N-1}(r=2)
    ("Theorem 1 (Spherical Isometry)", 0, "inline07"),  # (S_{N-1}, g^FIM)
    ("Theorem 1 (Spherical Isometry)", 1, "inline08"),  # S^{N-1}(2) subset R^N
    ("We define a continuous security metric", 0, "inline09"),   # C_tau
    ("is the boundary of the danger region", 0, "inline10"),     # partial C_tau
    ("Geodesic distance to singularity", 0, "inline11"),         # C_50%
    ("Geodesic distance to singularity", 1, "inline12"),         # C_67%
]

EQ_RENDER_DPI = 1200      # must match render_equations.py
A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
WP_NS = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"


def _swap_image(doc, blip, png):
    """
    Point one picture at a new file and rescale its frame.

    The frame is set to the image's true physical size, pixels divided by the
    render DPI. Forcing the old frame instead would rescale the glyphs, because
    matplotlib and LaTeX size delimiters differently and so the bounding boxes
    do not agree even when the type does. render_equations.py calibrates the
    font size so this true-size placement reproduces the original type size.
    """
    from PIL import Image
    new_w, new_h = Image.open(png).size
    rid, _img = doc.part.get_or_add_image(png)
    blip.set(R_NS + "embed", rid)

    drawing = blip
    while drawing is not None and not drawing.tag.endswith("}drawing"):
        drawing = drawing.getparent()
    if drawing is None:
        return
    cx = int(round(new_w / EQ_RENDER_DPI * 914400))
    cy = int(round(new_h / EQ_RENDER_DPI * 914400))
    for ext in list(drawing.iter(WP_NS + "extent")) + \
               list(drawing.iter(A_NS + "ext")):
        ext.set("cx", str(cx))
        ext.set("cy", str(cy))
    return True


def swap_equation_images(doc, folder="output/equations"):
    """Replace the equation images that carried decorative letterforms."""
    done = []
    for i, p in enumerate(doc.paragraphs):
        blips = p._p.findall(".//" + A_NS + "blip")
        if not blips:
            continue
        key = p.text.strip()
        if key in EQ_DISPLAY and len(key) <= 4:
            png = os.path.join(folder, EQ_DISPLAY[key] + ".png")
            if os.path.exists(png) and _swap_image(doc, blips[0], png):
                done.append(f"equation {key}")
            continue
        for phrase, idx, name in EQ_INLINE:
            if phrase in p.text and idx < len(blips):
                png = os.path.join(folder, name + ".png")
                if os.path.exists(png) and _swap_image(doc, blips[idx], png):
                    done.append(name)
    return done


# Figures were placed at up to 5.9 inches tall, which on a 9-inch text column
# means a single figure can eat two thirds of a page. These caps keep every
# figure large enough to read while giving the page budget back. Width follows
# the cap proportionally, so nothing is distorted.
FIGURE_MAX_HEIGHT_IN = {
    "default": 3.6,
    "Fig. 1.": 3.9,    # single ternary heatmap, mostly colour field
    "Fig. 2.": 3.7,    # single 3D plot
    "Fig. 3.": 4.5,    # architecture, drawn at true size so it stays large
    "Fig. 6.": 4.3,    # six-panel dashboard
    "Fig. 11:": 4.3,   # six-panel dashboard
    "Fig. 5.": 2.0,    # already compact
    "Fig. 7 ": 2.3,    # already compact
    "Fig. 4.": 2.4,
}


def shrink_figures(doc):
    """Cap figure heights, scaling width to match so nothing is distorted."""
    changed, saved = [], 0.0
    for i, par in enumerate(doc.paragraphs):
        exts = list(par._p.iter(WP_NS + "extent")) + \
               list(par._p.iter(A_NS + "ext"))
        if not exts:
            continue
        cy = max(int(e.get("cy")) for e in exts)
        if cy / 914400 < 1.0:            # inline symbols, leave alone
            continue
        cap = ""
        for j in range(i, min(i + 3, len(doc.paragraphs))):
            t = doc.paragraphs[j].text.strip()
            if t.startswith("Fig."):
                cap = t
                break
        limit = FIGURE_MAX_HEIGHT_IN["default"]
        for key, v in FIGURE_MAX_HEIGHT_IN.items():
            if key != "default" and cap.startswith(key):
                limit = v
                break
        cur_h = cy / 914400
        if cur_h <= limit + 1e-6:
            continue
        scale = limit / cur_h
        for e in exts:
            e.set("cx", str(int(round(int(e.get("cx")) * scale))))
            e.set("cy", str(int(round(int(e.get("cy")) * scale))))
        saved += cur_h - limit
        changed.append(f"{cap.split('.')[0]}.{cap.split('.')[1][:2] if '.' in cap else ''}"
                       f" {cur_h:.2f}->{limit:.2f}in")
    return changed, saved


# The simulation figures embedded in the backup carry section signs in their
# titles, pointing at the numbering of an older draft (2.3, 4.2, 7.3) that no
# longer exists in this paper. simulation_pt1.py and simulation_pt2.py were
# edited to drop those, and re-running them reproduced all ten recorded CSVs
# byte for byte, so only the labels moved. These are the regenerated files,
# keyed by a phrase from the caption that survives renumbering.
FIGURE_SWAPS = [
    ("Trace of the Fisher Information Metric", "01_fisher_metric_weights.png"),
    ("The staking simplex mapped to the positive orthant",
     "03_spherical_isometry_3d.png"),
    ("Left: Bar chart comparing four distance metrics", "02_whale_vs_sybil.png"),
    ("Geodesic distance to singularity", "06_mrisk_heatmap.png"),
    ("Phase transition detection across six metrics", "08_phase_transition.png"),
    ("Amplitudes of the Jacobi fields", "09_jacobi_fields.png"),
    ("NGD vs. Euclidean SGD for convergence",
     "10_ngd_vs_sgd_convergence.png"),
    ("Replicator dynamics on the 3-validator simplex",
     "11_replicator_dynamics.png"),
    ("The Metric comparison dashboard for Progressive",
     "12_metric_comparison_dashboard.png"),
    ("All the metrics shown in a simulation where 10 validators",
     "13_full_simulation_dashboard.png"),
]


def swap_simulation_figures(doc, folder="output"):
    """Replace the simulation figures with the versions free of section signs."""
    from PIL import Image
    done = []
    for i, par in enumerate(doc.paragraphs):
        blips = par._p.findall(".//" + A_NS + "blip")
        if not blips:
            continue
        # A caption paragraph carries its own inline symbols, so skip it;
        # otherwise the caption would match itself and a tiny inline glyph
        # would be overwritten with the whole figure.
        if par.text.strip().startswith("Fig."):
            continue
        exts = list(par._p.iter(WP_NS + "extent"))
        if not exts or max(int(e.get("cy")) for e in exts) / 914400 < 1.0:
            continue
        cap = ""
        for j in range(i + 1, min(i + 3, len(doc.paragraphs))):
            t = doc.paragraphs[j].text.strip()
            if t.startswith("Fig."):
                cap = t
                break
        if not cap:
            continue
        for phrase, name in FIGURE_SWAPS:
            if phrase not in cap:
                continue
            png = os.path.join(folder, name)
            if not os.path.exists(png):
                continue
            new_w, new_h = Image.open(png).size
            rid, _ = doc.part.get_or_add_image(png)
            blips[0].set(R_NS + "embed", rid)
            drawing = blips[0]
            while drawing is not None and not drawing.tag.endswith("}drawing"):
                drawing = drawing.getparent()
            if drawing is not None:
                for ext in list(drawing.iter(WP_NS + "extent")) + \
                           list(drawing.iter(A_NS + "ext")):
                    cx = int(ext.get("cx"))
                    ext.set("cy", str(int(round(cx * new_h / new_w))))
            done.append(name.split("_")[0])
            break
    return done


# ---------------------------------------------------------------------------
# Tables, matching the three already in the document
# ---------------------------------------------------------------------------

TBL_XML = (
    '<w:tbl xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    "<w:tblPr>"
    '<w:tblW w:w="0" w:type="auto"/><w:jc w:val="center"/>'
    '<w:tblLook w:val="04A0" w:firstRow="1" w:lastRow="0" w:firstColumn="1"'
    ' w:lastColumn="0" w:noHBand="0" w:noVBand="1"/>'
    "</w:tblPr>{grid}{rows}</w:tbl>"
)


def _esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _cell(text, width, *, bold=False, italic=False, align="left",
          top=None, bottom=None, size=18):
    borders = ""
    if top or bottom:
        borders = "<w:tcBorders>"
        if top:
            borders += f'<w:top w:val="single" w:sz="{top}" w:space="0" w:color="000000"/>'
        if bottom:
            borders += f'<w:bottom w:val="single" w:sz="{bottom}" w:space="0" w:color="000000"/>'
        borders += "</w:tcBorders>"
    ppr = f'<w:pPr><w:jc w:val="{align}"/></w:pPr>' if align != "left" else ""
    rpr = '<w:rPr><w:rFonts w:cs="Times New Roman"/>'
    if bold:
        rpr += "<w:b/>"
    if italic:
        rpr += "<w:i/>"
    rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/></w:rPr>'
    return (
        f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{borders}</w:tcPr>'
        f"<w:p>{ppr}<w:r>{rpr}"
        f'<w:t xml:space="preserve">{_esc(text)}</w:t></w:r></w:p></w:tc>'
    )


def build_table(anchor, widths, rows, aligns=None):
    """
    rows is a list of (kind, cells):
      head   bold header row, heavy rule above and light rule below
      group   bold italic sub-heading row
      body    ordinary row
      last    ordinary row that also carries the closing heavy rule
    """
    aligns = aligns or (["left"] + ["right"] * (len(widths) - 1))
    grid = ("<w:tblGrid>"
            + "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
            + "</w:tblGrid>")
    xml_rows = []
    for kind, cells in rows:
        top = 12 if kind == "head" else None
        bottom = 6 if kind == "head" else (12 if kind == "last" else None)
        tcs = [
            _cell(txt, w,
                  bold=(kind in ("head", "group")),
                  italic=(kind == "group"),
                  align=("left" if j == 0 else aligns[j]),
                  top=top, bottom=bottom)
            for j, (txt, w) in enumerate(zip(cells, widths))
        ]
        xml_rows.append('<w:tr><w:trPr><w:jc w:val="center"/></w:trPr>'
                        + "".join(tcs) + "</w:tr>")
    tbl = parse_xml(TBL_XML.format(grid=grid, rows="".join(xml_rows)))
    _element_of(anchor).addnext(tbl)
    return tbl


# ---------------------------------------------------------------------------
# Document-wide passes
# ---------------------------------------------------------------------------

DASHES = {"—": "-", "–": "-", "‒": "-", "―": "-",
          "−": "-", "﹘": "-", "－": "-", "﹣": "-"}

FIG_REF = re.compile("(Fig(?:ure)?\\.?[\\s\u00a0]+)(\\d+)\\b")


def normalise_dashes(doc):
    n = 0
    targets = [doc.element.body]
    for s in doc.sections:
        targets += [s.header._element, s.footer._element]
    for root in targets:
        for t in root.iter(W_T):
            if not t.text:
                continue
            new = t.text
            for a, b in DASHES.items():
                new = new.replace(a, b)
            if new != t.text:
                t.text = new
                t.set(qn("xml:space"), "preserve")
                n += 1
    return n


def renumber_figures(doc, first, last, delta=1):
    """Shift every reference to figures first..last by delta."""
    touched = 0

    def repl(m):
        k = int(m.group(2))
        return m.group(1) + (str(k + delta) if first <= k <= last else m.group(2))

    for p in doc.paragraphs:
        if FIG_REF.search(p.text):
            touched += replace_spans(p, FIG_REF, repl)
    return touched


def renumber_table(doc, old, new):
    """
    Rename one table, in its label, its caption and every reference to it.

    Tables have to be numbered in order of appearance, and a table is about to
    be inserted in Section V ahead of the two that Section VI already carries,
    so those two move down. Called from the highest number first so the renames
    cannot collide.
    """
    touched = 0
    pat = re.compile(f"\\b(TABLE|Table)[\\s\u00a0]+{old}\\b")
    for p in doc.paragraphs:
        if pat.search(p.text):
            touched += replace_spans(
                p, pat, lambda m: f"{m.group(1)} {new}")
    return touched


# ---------------------------------------------------------------------------

def load_numbers():
    snap = {}
    with open("output/csv/14_real_network_snapshots.csv") as fh:
        for r in csv.DictReader(fh):
            snap[r["chain"]] = r
    return snap


def load_shock_fim_trace(pre=249, post=251):
    """FIM trace either side of the shock, read from the recorded 500-epoch run."""
    out = {}
    with open("output/csv/13_full_simulation.csv") as fh:
        for r in csv.DictReader(fh):
            e = int(r["Epoch"])
            if e in (pre, post):
                out[e] = float(r["FIM_Trace"])
    return out[pre], out[post]


def main():
    if not os.path.exists(SRC):
        raise SystemExit(f"missing backup {SRC}")
    doc = docx.Document(SRC)
    snap = load_numbers()
    eth, sol = snap["Ethereum"], snap["Solana"]
    log = []

    # =====================================================================
    # 0  Renumber first, while the old numbering is still the only one
    #    present. A figure is about to be inserted at the head of Section IV,
    #    so what were Fig. 3 to Fig. 10 become Fig. 4 to Fig. 11.
    # =====================================================================
    log.append(f"figure references shifted 3-10 to 4-11 "
               f"({renumber_figures(doc, 3, 10)} paragraphs touched)")
    # A table is about to be inserted in Section V-G, ahead of the two that
    # Section VI carries, so those two move down by one.
    n_tab = renumber_table(doc, "III", "IV") + renumber_table(doc, "II", "III")
    log.append(f"table references shifted II-III to III-IV "
               f"({n_tab} paragraphs touched)")

    # Templates cloned for new content, captured after renumbering
    P = doc.paragraphs
    # the dominant body format in this document: first-line indent, no space
    # after, justified. Cloning a paragraph that already has it is the only
    # way to be sure new prose sets identically to the old.
    body_tpl = P[find(doc, "The cryptoeconomic interpretation is immediate")]
    head_tpl = P[find(doc, "IV. Methodology and Model Design")]
    sub_tpl = P[find(doc, "A. Geodesic Distance to Singularity")]
    cap_i = find(doc, "Fig. 1. Trace of the Fisher Information Metric")
    cap_tpl, fig_tpl = P[cap_i], P[cap_i - 1]
    tlabel_tpl = P[find_exact(doc, "TABLE I")]
    tcap_tpl = P[find(doc, "Distance metrics for the whale shift")]

    # =====================================================================
    # 1  Abstract
    # =====================================================================
    p = doc.paragraphs[find(doc, "Abstract-")]
    txt = re.sub(
        r"where NGD is even up to 33%.{0,4}37% faster than its Euclidean counterpart\.",
        "where NGD converges substantially faster than its Euclidean counterpart.",
        p.text,
    )
    txt = txt.replace(
        "Our information-geometric metrics serve as leading indicators",
        "We validate the framework on the live stake distributions of Ethereum "
        "and Solana, and we remove each component of the framework in turn to "
        "show what the remaining components can no longer measure. Our "
        "information-geometric metrics serve as leading indicators",
    )
    set_text(p, txt)
    log.append("abstract: exact NGD percentage generalised; real data and ablation noted")

    # =====================================================================
    # 2  Introduction, two repeating paragraphs into one
    # =====================================================================
    i = find(doc, "Most existing security analyses")
    set_text(doc.paragraphs[i], (
        "Most existing security analyses of various PoS protocols such as the "
        "original Peercoin protocol [54] and several formalisations of core "
        "protocols like Tendermint [20] and Gasper [4] within the BFT framework "
        "treat a network as if it were either entirely honest or entirely "
        "corrupt. Safety is reported as a yes or no variable obtained by "
        "comparing the stake of the largest coalition against the one-third or "
        "two-thirds threshold. A single validator holding 32% of the total amount "
        "of staked money therefore registers as safe in every snapshot, even when "
        "its share is increasing at an accelerating rate and the number of "
        "independent validators competing with it is falling: the thresholds "
        "describe only the worst case and the moment of crossing, so they say "
        "nothing about how close a network is to that moment or how fast it is "
        "approaching it, and a dynamically fragile network is indistinguishable "
        "from a robust one. The Nakamoto "
        "coefficient inherits the same defect: it is the minimum number of "
        "validators required to beat the 33% failure threshold, so it is always "
        "equal to 1 once a single staker has reached that threshold and it gives "
        "no margin of safety on either side of it."
    ))
    drop(doc.paragraphs[i + 1])
    log.append("introduction: the two repeating paragraphs merged into one")

    # =====================================================================
    # 3  Introduction, information geometry defined once in the Background
    # =====================================================================
    set_text(doc.paragraphs[find(doc, "Our new perspective on PoS is based on")], (
        "Our new perspective on PoS is based on information geometry, which we "
        "set out in Section II-C. Here we treat the vector θ = (θ1 : "
        "θN) of the amount of stake held by all the validators, normalised "
        "by the total amount of staking, as a point in the statistical manifold. "
        "The space of all the validators' staking portfolios is then endowed with "
        "the natural geodesic distances, a scalar curvature that signals a phase "
        "transition, and a natural gradient flow that enables efficient search "
        "for the optimal set of protocol parameters to best govern the network."
    ))
    log.append("introduction: information geometry now introduced once, in II-C")

    # =====================================================================
    # 4  Introduction, contributions cover the new sections
    # =====================================================================
    set_text(doc.paragraphs[find(doc, "We have four main contributions")], (
        "We have five main contributions. First, in Section III we specify in "
        "detail the staking simplex as a Riemannian manifold, for staking "
        "portfolios, and endowed with the Fisher Information Metric, the space of "
        "all possible staking portfolios. We prove that the staking simplex, "
        "endowed with the Fisher Information Metric, is isometric to the positive "
        "spherical orthant. In Section IV we extend the set of danger regions, "
        "previously studied for the Basic Fault Tolerance (BFT) protocol, by "
        f"introducing the continuous geodesic distance to the BFT danger region, "
        f"denoted by {MRISK}, and a phase transition detector for the space of "
        "staking simplexes, and we set out the five-layer architecture that "
        "carries the framework. In Section V, we report on simulations for seven "
        "different experimental setups, with a total of 1,932 data points, that "
        "all confirm our previous findings, and we then repeat every measurement "
        "on the live stake distributions of Ethereum and Solana. In Section VI we "
        "compare our single space, endowed with a single metric, to the five "
        "well-established risk metrics studied for Proof of Stake (PoS) networks, "
        "and we show that each of the traditional risk metrics fails to correctly "
        "signal for risk for some values of staking, which we explicitly specify. "
        "In Section VII we remove each component of the framework in turn and "
        "report what the remaining components can no longer measure."
    ))
    log.append("introduction: contributions list updated for the new sections")

    # =====================================================================
    # 5  Methodology, reletter the subsections then add IV-A
    # =====================================================================
    for old, new in (
        ("A. Geodesic Distance to Singularity", "B. Geodesic Distance to Singularity"),
        ("B. Curvature-Based Phase Transition Detection",
         "C. Curvature-Based Phase Transition Detection"),
        ("C. Natural Gradient Governance", "D. Natural Gradient Governance"),
        ("D. Simulation Configuration", "E. Simulation Configuration"),
    ):
        p = doc.paragraphs[find(doc, old)]
        set_text(p, p.text.replace(old, new, 1))
    log.append("methodology: subsections relettered to make room for IV-A")

    anchor = doc.paragraphs[find(doc, "IV. Methodology and Model Design")]
    cur = clone_after(anchor, sub_tpl, "A. Framework Architecture")
    block = clone_block_after(cur, body_tpl, [
        "The framework is organised as five layers over a single shared state "
        "estimate, as shown in Fig. 3. The lowest layer is the on-chain data "
        "plane: validator stake and effective balances, attestation and vote "
        "participation, withdrawal and exit queue movements, delegation and "
        "reward flows, and client and infrastructure diversity. From these "
        "observables we form the state estimate, which consists of the stake "
        "vector θ(t) on the open simplex, the Fisher metric gij = "
        "δij/θi induced at that point, and the behavioural correlation "
        "proxy c(t). Every layer above reads from this one estimate, so the "
        "traditional and the geometric metrics are always computed on the same "
        "snapshot and can never disagree merely because they were measured at "
        "different times.",

        "Layer 1 reports the traditional metrics, the Nakamoto coefficient, the "
        "HHI, the Gini coefficient and Shannon entropy, and maintains their "
        "historical baselines; it is retained because these are the quantities a "
        "non-technical governance participant already knows how to read. Layer 2 "
        "computes the continuous security assessment, the Fisher-Rao distance to "
        f"the uniform distribution and the geodesic risk {MRISK}, which together "
        "give a margin to the BFT danger region rather than a yes or no verdict. "
        "Layer 3 tracks the scalar curvature proxy Reff and its rate of change "
        "and raises a phase transition alarm on divergence, which requires no "
        "calibrated threshold. Layer 4 applies Natural Gradient Descent to the "
        "governance parameters, the emission function, the slashing penalties and "
        "the delegation rules, and returns signed proposals. Layer 5 evaluates "
        "the Jacobi field response of the current state and reports the sectional "
        "curvature regime together with the amplification that a shock of a given "
        "size would produce.",

        "Layers 1 and 2 are cheap enough to run every epoch. Layer 3 runs on the "
        "same cadence but reports only when the curvature proxy leaves its "
        "baseline. Layers 4 and 5 run on the governance cycle, since their output "
        "is a parameter change or a resilience review rather than a per-epoch "
        "number.",
    ])
    fig3 = insert_figure_after(block[-1], fig_tpl,
                              "output/14_architecture.png",
                              width=Inches(6.5))   # drawn at this width
    clone_after(fig3, cap_tpl, (
        "Fig. 3. The hybrid five-layer monitoring architecture. All five layers "
        "read a single state estimate formed from on-chain observables, so "
        "traditional and geometric metrics are never computed on different "
        "snapshots. The lower layers preserve the interpretability of the "
        "established metrics; the upper layers add the continuous margin, the "
        "threshold-free alarm, the governance controller and the shock forecast "
        "that flat-space metrics cannot supply. The dashed return path shows "
        "parameter changes from Layer 4 re-entering the protocol."
    ))
    log.append("methodology: added IV-A and the architecture figure as Fig. 3")

    # =====================================================================
    # 6  Methodology, real network datasets as IV-F
    # =====================================================================
    cur = clone_after(doc.paragraphs[find(doc, "The code, written in Python")],
                      sub_tpl, "F. Real Network Datasets and Metric Computation")
    clone_block_after(cur, body_tpl, [
        "To test the framework outside simulation we take live stake "
        "distributions from the two largest PoS networks by staked value. For "
        "Ethereum we download the complete beacon chain validator registry at "
        "head slot 14,878,364, epoch 464,948, from a public consensus API [55]. "
        "The registry holds 2,323,272 validator records, of which 889,068 are "
        "active, carrying 41,284,381 ETH of effective balance. An individual "
        "validator is not the economic unit of interest, since one operator runs "
        "many of them, so we cluster validators by the execution address that "
        "controls their withdrawals, which the 0x01 and 0x02 credential types "
        "expose directly on chain. This gives 44,280 clusters. The clustering "
        "follows the same on-chain attribution logic used in the empirical "
        "validator studies of Heimbach et al. [7] and Grandjean et al. [33], and "
        "it is deliberately conservative: an operator that spreads its validators "
        "over several withdrawal addresses is counted as several clusters, so "
        "every concentration figure we report is a lower bound. Validators still "
        "on legacy 0x00 credentials cannot be clustered this way and are each "
        "kept as their own cluster, which has the same conservative effect.",

        "The registry also records, for every validator that ever activated, its "
        "activation epoch and its exit epoch, which lets us reconstruct the "
        "cluster level distribution at earlier points in the history of the "
        "chain. We take 41 checkpoints, one every 8,192 epochs or about five "
        "weeks, from the Merge at epoch "
        "144,896 to the head. Two approximations are needed because the registry "
        "stores only present-day balances. An exited validator reports a zero "
        "effective balance, so it is credited with the 32 ETH minimum it must "
        "have held while active, and balances are capped at 32 ETH for "
        "checkpoints before the Electra fork, when 32 ETH was the maximum "
        "effective balance. Both approximations pull the reconstruction toward "
        "the uniform distribution, so they too understate concentration. As a "
        "check on the method, the reconstruction puts 13,491,094 ETH at stake at "
        "the Merge, and it places the peak share of the largest cluster at 32.71% "
        "in epoch 202,240, which is the mid-2023 episode that the post-Merge "
        "centralisation literature reports [33], [34].",

        "For Solana we take the activated stake of every vote account from the "
        "getVoteAccounts RPC method at epoch 1,009 [56], which returns 705 "
        "accounts holding 428,355,204 SOL, together with operator labels, "
        "autonomous system numbers and city of operation from a public validator "
        "index [57]. The RPC response also carries the vote credits earned in "
        "each of the last few epochs, which is the only history it exposes; we "
        "use the epoch-to-epoch change in credit shares over the contiguous "
        "epochs 1,000 to 1,009 to estimate the correlation proxy for that "
        "network.",

        "The behavioural correlation proxy c(t) of (8) is estimated on both "
        "networks from the concentration of stake flow. The stake that arrives "
        "between two observations is treated as a distribution over the holders "
        "that received it, and c(t) is one minus the normalised entropy of that "
        "distribution. When new stake spreads evenly over many holders the "
        "entropy is near its maximum and c(t) is near zero; when a single holder "
        "absorbs the whole inflow the entropy collapses and c(t) approaches one, "
        "which is the regime (8) describes as validators acting as a single "
        "entity. Every metric of Sections II and IV is computed on the complete "
        "stake distribution of each network rather than on a truncated top-N "
        "view, since the BFT thresholds are defined against total stake and "
        "renormalising a subset would misstate them. Because the two networks "
        "differ by two orders of magnitude in the size of their validator sets, "
        "cross-network comparison is carried by the dimensionless quantities, the "
        "entropy divided by ln N and the Fisher-Rao distance divided by its "
        "maximum π. Holders with exactly zero stake are excluded throughout, "
        "since the manifold of Section III is the open simplex and a zero-stake "
        "holder is not a point on it.",
    ])
    log.append("methodology: added IV-F on the real datasets")

    # =====================================================================
    # 7  Results V-A, drop the repeated whale monitoring paragraph and trim
    #    the restatement of Proposition 1
    # =====================================================================
    drop(doc.paragraphs[find(doc, "Monitoring the position of whales")])
    set_text(doc.paragraphs[find(doc, "Here the FIM weight 1/")], (
        "Here the FIM weight 1/θi equals 2.0 at θi = 0.50 and 100.0 at "
        "θi = 0.01, so there is a 50 times increase in local sensitivity: "
        "the same absolute perturbation in the coordinates is 50 times "
        "geometrically larger near the boundary."
    ))
    log.append("V-A: duplicate whale monitoring paragraph removed, restatement of "
               "Proposition 1 trimmed")

    # =====================================================================
    # 8  Results V-B, keep the figure-specific numbers, drop the general
    #    boundary-steepening restatement
    # =====================================================================
    p = doc.paragraphs[find(doc, "The surface approaches the boundary non-linearly")]
    cut = p.text.find("The manifold")
    if cut > 0:
        set_text(p, p.text[:cut].strip())
        log.append("V-B: repeated boundary-steepening interpretation trimmed")

    # =====================================================================
    # 9  Results V-C, keep the measurements, drop the repeated interpretation
    # =====================================================================
    p = doc.paragraphs[find(doc, "The Shannon entropy showed a decrease of only")]
    cut = p.text.find("This is in stark contrast")
    if cut > 0:
        set_text(p, p.text[:cut].strip()
                 + " Similar findings for the divergence of "
                   "thermodynamic-geometric invariants have been reported in "
                   "[17, 41].")
        log.append("V-C: curvature interpretation trimmed back to the measurement")

    # =====================================================================
    # 10  Results V-D, merge the four restatements of dynamic stability
    # =====================================================================
    set_text(doc.paragraphs[find(doc, "There are no known PoS metrics")], (
        "The Gini coefficient, the Herfindahl-Hirschman Index and the Nakamoto "
        "coefficient are all static statistics of the current state, so none of "
        "them can say how a network will respond to a shock, even for two "
        "networks that start from identical initial conditions. The worst-case "
        "amplification of a perturbation on a manifold of sectional curvature K "
        "supplies exactly that missing quantity, and can therefore serve as a "
        "dynamic stability metric for PoS."
    ))
    log.append("V-D: four restatements of dynamic stability merged into one")

    p = doc.paragraphs[find_contains(doc, "Amplitudes of the Jacobi fields")]
    cut = p.text.find("This has no analogue in the traditional PoS metric analysis.")
    if cut > 0:
        set_text(p, p.text[:cut].strip())
        log.append("V-D: caption tail that repeats the body text removed")

    # =====================================================================
    # 11  Results V-E, remove the duplicated caption above the NGD figure
    # =====================================================================
    drop(doc.paragraphs[find_contains(doc, "The convergence of NGD (left) is")])
    # that duplicate carried the only in-text citation of the figure, so the
    # surviving prose has to name it
    p = doc.paragraphs[find(doc, "In order to demonstrate improved governance")]
    set_text(p, p.text.rstrip() + " Fig. 8 reports the outcome.")
    log.append("V-E: duplicate NGD caption removed, the figure is now cited from"
               " the prose")

    # =====================================================================
    # 12  Results V-F, remove the repeated second-derivative paragraph
    # =====================================================================
    drop(doc.paragraphs[find(doc, "The concavity of the Fisher-Rao distance to the "
                                  "uniform distribution for higher values")])
    log.append("V-F: repeated second-derivative paragraph removed")

    # =====================================================================
    # 13  Results V-G, the live networks
    # =====================================================================
    cur = clone_after(
        doc.paragraphs[find(doc, "The tracking metrics continued to function")],
        sub_tpl, "G. Validation on Live Networks: Ethereum and Solana")
    block = clone_block_after(cur, body_tpl, [
        "Table II reports every metric of Sections II and IV on the two live "
        "distributions described in Section IV-F, and Fig. 12 shows the stake "
        "curves they are computed from. The two networks sit in different places "
        "on the manifold. Ethereum carries a Nakamoto coefficient of 7 at the 33% "
        "threshold, an HHI of 0.0514 and a Gini coefficient of 0.9447 over its "
        "44,280 clusters; Solana carries a Nakamoto coefficient of 18, an HHI of "
        "0.0102 and a Gini coefficient of 0.7371 over 703 funded vote accounts. "
        "The geometric metrics order the two networks the same way and add the "
        f"margin the discrete count does not carry: {MRISK} at the 33% threshold "
        "is 0.2812 for Ethereum against 0.8312 for Solana, which on the "
        "normalised risk score reads 0.77 against 0.28. The Fisher-Rao distance "
        "to the uniform distribution is 0.751 of its maximum π for Ethereum "
        "and 0.475 for Solana.",

        "The boundary amplification of Proposition 1 is not a limiting case on "
        "these networks, it is where most of both validator sets actually sits. "
        "On Ethereum the FIM weight of the largest cluster is 4.8 while the "
        "weight at the fifth percentile of clusters is 1.29 × 10⁶; on "
        "Solana the weight of the largest account is 25.4 while the smallest "
        "funded account, at a share of 1.2 × 10⁻⁹, carries a "
        "weight of 8.3 × 10⁸. A monitoring system that treats absolute "
        "stake changes as equally significant everywhere is therefore mispricing "
        "the bulk of the validator set by five orders of magnitude or more, as the "
        "Whale-Sybil experiment of Section V-A predicts.",

        "Solana also lets the correlation that (8) needs be read from "
        "infrastructure rather than from stake flow alone. Stake-weighted "
        "concentration by autonomous system gives an HHI of 0.1124 and by city of "
        "operation 0.1312, so two randomly drawn units of stake share an "
        "autonomous system with probability 0.11. The vote-credit flow "
        "correlation over epochs 1,000 to 1,009 gives c = 0.41 and Reff = 1.70, a "
        "network well away from the divergent regime at the time of measurement.",

        "Fig. 13 follows Ethereum over the 41 reconstructed checkpoints. The "
        "largest cluster rose to 32.71% of stake by epoch 202,240 and has since "
        "fallen to 20.91%, and the Nakamoto coefficient at the 33% threshold "
        "moved from 2 to 7 over the same period. The discrete count records four "
        "years of history in six steps; the geodesic risk score moves "
        "continuously over [0.769, 0.989] and resolves that history at every "
        "checkpoint. Over months 15 to 39 the Euclidean and the Fisher-Rao "
        "distance to the uniform distribution move in opposite directions, the "
        "Euclidean falling while the Fisher-Rao rises, which is the disagreement "
        "of Section VI observed on live data rather than in simulation. Both of "
        "those curves also carry the change in the number of clusters, which grew "
        "from 22,783 to a peak of 93,836 before consolidating to 44,280 after the "
        "Electra fork. The geometric velocity, the Fisher-Rao length of each "
        "step, needs no reference point at all: it ranges over [0.045, "
        "0.636] and attains its maximum at epoch 202,240, the same checkpoint at "
        "which the largest cluster peaked.",

        "The correlation proxy measured on the real inflow ranges over [0.164, "
        "0.663], giving Reff between 1.20 and 2.97 with its maximum at epoch "
        "185,856. Fitting the constant sectional curvature solution of (5) to the "
        "deviation of the observed trajectory from its own geodesic, over 32 "
        "overlapping eight-checkpoint windows, returns a curvature between "
        "-0.0272 and +0.0887 with a mean fit R2 of 0.978. Eight of the 32 "
        "windows, a quarter of the period, sit in the shock-amplifying K < 0 "
        "regime, and across those windows a deviation grew by a median factor of "
        "7.56 against 5.45 in the shock-absorbing windows. The static "
        "concentration metrics do not separate the two groups.",

        "The natural gradient controller was then started from the real Ethereum "
        "state. Taking the top 64 clusters at head, whose largest member holds "
        "42.33% of that subset, and a uniform target, the initial Fisher-Rao "
        "distance is 1.4933. Entry and exit pass through the churn-limited "
        "activation and withdrawal queues, so a real controller cannot move stake "
        "arbitrarily fast; we therefore give both controllers the same per-epoch "
        "displacement budget of 0.02 in Fisher-Rao length, which removes the step "
        "size from the comparison and leaves only the quality of the direction. A "
        "controller tracking the geodesic exactly would need 75 epochs. The "
        "natural gradient reaches a 10⁻³ residual in 76 epochs, within "
        "1.3% of that bound. The Euclidean direction covers the bulk of the "
        "distance at a similar rate, reaching 10⁻² in 77 epochs, but it "
        "then spends its budget on the components that contribute least and never "
        "clears 10⁻³, stalling at a residual of 8.6 × "
        "10⁻³ after 1,200 epochs.",
    ])

    # Fig. 12 belongs with the cross-sectional discussion it supports and
    # Fig. 13 with the longitudinal one, so each sits after its own
    # paragraphs rather than both being pushed to the end of the subsection.
    cur = insert_figure_after(block[2], fig_tpl,
                              "output/15_real_network_comparison.png")
    cur = clone_after(cur, cap_tpl, (
        "Fig. 12. The two live networks measured on their complete stake "
        "distributions. Top-left: cumulative stake against the fraction of "
        "holders included, on a log axis, with the 33% BFT threshold marked; "
        "Ethereum crosses it within its seven largest clusters, Solana only after "
        "eighteen accounts. Top-centre: the twenty largest holders on a log "
        "scale. Top-right and bottom-left: the traditional and the "
        "information-geometric metrics side by side. Bottom-centre: the discrete "
        "threshold counts. Bottom-right: the FIM weight curve with the real "
        "marginal holders placed on it, showing that both validator sets extend "
        "well into the region where the weight diverges."
    ))
    cur = insert_figure_after(block[-1], fig_tpl, "output/16_eth_longitudinal.png")
    cur = clone_after(cur, cap_tpl, (
        "Fig. 13. Ethereum reconstructed at 41 checkpoints spaced 8,192 epochs "
        "apart, from the Merge "
        "to the head slot. Top-left: the Fisher-Rao and the Euclidean distance to "
        "the uniform distribution, which move in opposite directions from month "
        "15 onward. Top-centre: the Nakamoto coefficient at both thresholds, "
        "moving in steps. Top-right: the geodesic risk score against the share of "
        "the largest cluster, which peaked at 32.71% just below the 33% "
        "threshold. Bottom-left: the curvature proxy from real stake-flow "
        "concentration, together with the geometric velocity of each step. "
        "Bottom-centre: the traditional metrics over the same period. "
        "Bottom-right: the sectional curvature fitted to each eight-checkpoint "
        "window, shock-amplifying windows in red and shock-absorbing windows in "
        "green."
    ))

    cur = clone_after(cur, tlabel_tpl, "TABLE II")
    cur = clone_after(cur, tcap_tpl, (
        "Traditional and information-geometric metrics on the live Ethereum and "
        "Solana stake distributions."
    ))
    f4 = lambda r, k: f"{float(r[k]):.4f}"
    build_table(cur, (3400, 2900, 2900), [
        ("head", ("Metric", "Ethereum", "Solana")),
        ("group", ("Network", "", "")),
        ("body", ("Validators / vote accounts", "889,068", "705")),
        ("body", ("Economic units N", f"{int(eth['N']):,}", f"{int(sol['N']):,}")),
        ("body", ("Stake measured", "41,284,381 ETH", "428,355,204 SOL")),
        ("body", ("Largest holder share", f4(eth, "max_share"),
                  f4(sol, "max_share"))),
        ("group", ("Traditional metrics", "", "")),
        ("body", ("Nakamoto coefficient, 33%", eth["nakamoto_33"],
                  sol["nakamoto_33"])),
        ("body", ("Nakamoto coefficient, 50%", eth["nakamoto_50"],
                  sol["nakamoto_50"])),
        ("body", ("Herfindahl-Hirschman Index", f4(eth, "hhi"), f4(sol, "hhi"))),
        ("body", ("Gini coefficient", f4(eth, "gini"), f4(sol, "gini"))),
        ("body", ("Shannon entropy, nats", f4(eth, "entropy_nats"),
                  f4(sol, "entropy_nats"))),
        ("body", ("Shannon entropy / ln N", f4(eth, "entropy_norm"),
                  f4(sol, "entropy_norm"))),
        ("group", ("Proposed metrics", "", "")),
        ("body", ("Fisher-Rao distance to uniform",
                  f4(eth, "fisher_rao_to_uniform"),
                  f4(sol, "fisher_rao_to_uniform"))),
        ("body", ("Fisher-Rao distance / π",
                  f4(eth, "fisher_rao_normalised"),
                  f4(sol, "fisher_rao_normalised"))),
        ("body", ("Euclidean distance to uniform, for reference",
                  f4(eth, "euclidean_to_uniform"),
                  f4(sol, "euclidean_to_uniform"))),
        ("body", (f"{MRISK}, 33% threshold", f4(eth, "m_risk_33"),
                  f4(sol, "m_risk_33"))),
        ("body", ("Geodesic risk score, 33%", f4(eth, "risk_score_33"),
                  f4(sol, "risk_score_33"))),
        ("body", (f"{MRISK}, 50% threshold", f4(eth, "m_risk_50"),
                  f4(sol, "m_risk_50"))),
        ("body", ("Curvature proxy Reff", "1.20 to 2.97", "1.70")),
        ("body", ("FIM weight, largest holder",
                  f"{float(eth['fim_weight_largest']):.1f}",
                  f"{float(sol['fim_weight_largest']):.1f}")),
        ("last", ("FIM weight, fifth percentile", "1.29 × 10⁶",
                  "2.81 × 10⁴")),
    ])
    log.append("results: added V-G with Table II, Fig. 12 and Fig. 13")

    # =====================================================================
    # 14  New Section VII, the ablation study; the two later sections shift
    # =====================================================================
    p = doc.paragraphs[find(doc, "VII. Limitations and Trade-offs")]
    set_text(p, "VIII. Limitations and Trade-offs")
    p = doc.paragraphs[find(doc, "VIII. Conclusion and Future Work")]
    set_text(p, "IX. Conclusion and Future Work")

    cur = clone_after(
        doc.paragraphs[find(doc, "The Gini coefficient and HHI exhibited roughly")],
        head_tpl, "VII. Ablation Study")
    block = clone_block_after(cur, body_tpl, [
        "The framework combines five components: the Fisher Information Metric "
        "that supplies the geometry, the scalar curvature proxy, the Jacobi field "
        f"analysis, Natural Gradient Descent, and the geodesic risk {MRISK}. To "
        "establish what each one contributes we remove them one at a time and "
        "re-run six measurement tasks. Table V and Fig. 14 report the result.",

        "The tasks are as follows. T1 tracks the concentration build-up on the 41 "
        "real Ethereum checkpoints of Section IV-F. T2 raises an alarm before the "
        "liveness failure at epoch 150 in the recorded run of Section V-C. T3 "
        "separates a whale shift from a sybil death of equal Euclidean magnitude. "
        "T4 reports the direction of change across the epoch-250 slashing shock "
        "of the recorded 500-epoch run. T5 converges to a governance target from "
        "the real Ethereum head state under the shared displacement budget of "
        "Section V-G. T6 tells apart two networks whose static metrics agree but "
        "whose sectional curvatures are K = -0.02 and K = +0.05. For T1 and T2 "
        "the alarm rule is applied identically to every signal: the first epoch "
        "at which a signal leaves a three-sigma band around its own baseline. "
        "That rule is more sensitive than the visual-onset criterion used in "
        "Section V-C, which is why it reports a longer lead time for the same "
        "run; the lead times in Table V should therefore be read against one "
        "another rather than as absolute figures.",

        "Removing the Fisher Information Metric is the one ablation that is not a "
        "partial loss. With the geometry flattened, the Fisher-Rao distance "
        f"becomes the Euclidean distance, {MRISK} becomes a Euclidean margin, the "
        "natural gradient becomes the ordinary gradient and the curvature is "
        "identically zero, so all five diagnostic capabilities go at once. The "
        "boundary sensitivity ratio of T3 falls from 9.02 to 0.99, which is to "
        "say that a sybil death and a cosmetic whale movement become the same "
        "event. On T4 every surviving signal inverts: the Euclidean distance "
        "falls by 0.0271, the Gini coefficient by 0.0160 and the HHI by 0.0183 "
        "while the entropy rises by 0.0149, so a dashboard built on them reports "
        "the slashing shock as an improvement. On T1 no flat-space signal leaves "
        "its baseline at any point in the four years of real Ethereum data.",

        "Removing the curvature proxy leaves the framework able to see the "
        "build-up, but not early. The alarm falls back to the Fisher-Rao level "
        "and its second derivative, and on T2 the lead time drops from 100 epochs "
        "to 80. On the real panel the first alarm slips from checkpoint 7 to "
        "checkpoint 28, twenty-one checkpoints and about two years later, because "
        "the Fisher-Rao level is "
        "confounded by the growth of the cluster set while the correlation proxy "
        "is not. This is the component whose removal costs the most on the "
        "prediction task and the least everywhere else.",

        "Removing the Jacobi analysis costs nothing on the concentration tasks "
        "and everything on T6. Two states with the same Gini coefficient, HHI, "
        "Nakamoto coefficient and Fisher-Rao distance respond to an identical "
        "unit perturbation with |J(50)| = 588.7 under K = -0.02 and |J(50)| = "
        "0.184 under K = +0.05, the roughly three-thousand-fold separation "
        "already reported in Section V-D, which no static metric carries. On "
        "the real Ethereum panel this is the difference "
        "between the eight shock-amplifying windows and the twenty-four "
        "shock-absorbing ones.",

        "Removing Natural Gradient Descent leaves the measurement layers intact "
        "and disables the controller. Under the shared displacement budget the "
        "Euclidean direction does not reach the 10⁻³ target from the "
        "real Ethereum state at all, stalling at 8.6 × 10⁻³, while "
        "the natural gradient closes on the target in 76 epochs.",

        f"Removing the geodesic risk {MRISK} leaves the Fisher-Rao distance in "
        "place, so the framework still reports the direction of change, but the "
        "margin to the threshold is gone. Its substitute, the discrete Nakamoto "
        "coefficient, took only six distinct values across the four years of "
        "real Ethereum history and raises no baseline alarm on T1 at all.",

        "Each component therefore covers a distinct failure mode, and the Fisher "
        "Information Metric is not one component among five but the structure the "
        "other four are built on.",
    ])

    cur = clone_after(block[-1], tlabel_tpl, "TABLE V")
    cur = clone_after(cur, tcap_tpl, (
        "Component ablation. Each row removes one component and reports what the "
        "remaining components can no longer measure."
    ))
    tbl = build_table(cur, (2500, 1250, 5450), [
        ("head", ("Component", "Removed", "Measured effect")),
        ("body", ("Fisher Information Metric", "✓",
                  "Boundary ratio 9.02 falls to 0.99; the post-shock signal "
                  "inverts on four metrics at once; governance stalls; curvature "
                  "is identically zero. All five capabilities lost.")),
        ("body", ("Scalar curvature Reff", "✓",
                  "T2 lead time falls from 100 to 80 epochs; the first alarm on "
                  "the real Ethereum panel slips from checkpoint 7 to checkpoint "
                  "28, twenty-one checkpoints and about two years later.")),
        ("body", ("Jacobi field analysis", "✓",
                  "The roughly three-thousand-fold separation between K = -0.02 and "
                  "K = +0.05 is "
                  "unavailable; shock response can no longer be forecast for "
                  "states whose static metrics agree.")),
        ("body", ("Natural Gradient Descent", "✓",
                  "Governance from the real Ethereum state never reaches the "
                  "10⁻³ target under the shared displacement budget, "
                  "stalling at 8.6 × 10⁻³ against 76 epochs.")),
        ("last", (f"Geodesic risk {MRISK}", "✓",
                  "The continuous margin is replaced by a count that took six "
                  "values in four years of real data and raises no baseline "
                  "alarm at all.")),
    ], aligns=["left", "center", "left"])

    cur = insert_figure_after(tbl, fig_tpl, "output/17_ablation_study.png",
                          width=Inches(6.5))
    clone_after(cur, cap_tpl, (
        "Fig. 14. Component ablation across the six measurement tasks. Green "
        "keeps the capability of the full framework, amber degrades it and red "
        "loses it. Removing the Fisher Information Metric is red on every panel "
        "that reports a capability, because the other four components are defined "
        "on the geometry it supplies."
    ))
    log.append("added Section VII with Table V and Fig. 14; later sections "
               "renumbered to VIII and IX")

    # =====================================================================
    # 15  Section VI: correct the FIM trace row and the sentence that reads it
    #
    # The shock table quoted 410.02 -> 431.38 for the FIM trace, which does not
    # match the run it reports on. output/csv/13_full_simulation.csv records
    # 404.3226 at epoch 249 and 688.8687 at epoch 251, and recomputing
    # tr(G) = sum 1/theta_i from the stored stake vectors of those two epochs
    # reproduces the CSV to four significant figures. Every other row of the
    # table already agrees with the CSV, so only this row is corrected.
    # =====================================================================
    fim_pre, fim_post = load_shock_fim_trace()
    tbl_shock = None
    for t in doc.tables:
        if t.rows[0].cells[0].text.strip() == "Metric" and \
                any(r.cells[0].text.strip() == "FIM Trace" for r in t.rows):
            tbl_shock = t
            break
    if tbl_shock is None:
        raise LookupError("shock response table not found")
    for r in tbl_shock.rows:
        if r.cells[0].text.strip() == "FIM Trace":
            set_text(r.cells[1].paragraphs[0], f"{fim_pre:.2f}")
            set_text(r.cells[2].paragraphs[0], f"{fim_post:.2f}")
            break
    log.append(f"section VI: FIM trace row corrected to "
               f"{fim_pre:.2f} -> {fim_post:.2f} to match the recorded run")

    p = doc.paragraphs[find(doc, "Even from an information-geometric perspective")]
    set_text(p, (
        "Even from an information-geometric perspective, the distribution of the "
        "remaining actors in the post-shock network was even more geometrically "
        "fragile than before the shock, since the trace of the FIM of the "
        f"post-shock distribution increased by {100 * (fim_post / fim_pre - 1):.1f}%, "
        "while the Fisher-Rao distance to the uniform distribution increased by "
        "3.1% (i.e. the network moved even further away from a perfect "
        "distribution). Small actors, like the validators before the shock, even "
        "became more marginal in the post-shock network: the smallest holder fell "
        "from 0.57% to 0.34% of the stake, so the FIM weight it carries rose from "
        "176 to 298."
    ))
    log.append("section VI: garbled sentence on the post-shock FIM trace rewritten"
               " against the recorded numbers")

    # =====================================================================
    # 16  Limitations, record what the real-data reconstruction assumes
    # =====================================================================
    p = doc.paragraphs[find(doc, "Curvature estimation fidelity:")]
    append_to_labelled(p, " Computing that correlation structure on chain rather than off "
               "it is the engineering problem that would close the gap, and "
               "zero-knowledge proofs of aggregate statistics are the most "
               "likely route [52], [53].")
    p = doc.paragraphs[find(doc, "Stationarity assumption:")]
    append_to_labelled(p, " A related structural limit is that the classical Fisher "
               "construction assumes each unit of stake secures one network; "
               "liquid staking derivatives and restaking protocols break that "
               "assumption, and quantum information geometry is the natural "
               "extension for them [16].")
    log.append("limitations: references [16], [52] and [53] re-cited here, since "
               "the conclusion no longer carries citations")

    stationarity = doc.paragraphs[find(doc, "Stationarity assumption:")]
    clone_labelled_after(stationarity, stationarity,
                         "Entity attribution and historical reconstruction:", (
        "the live-network "
        "results of Section V-G rest on clustering validators by their "
        "withdrawal address, which splits any operator that spreads its "
        "validators over several addresses, and the reconstruction of earlier "
        "checkpoints credits exited validators with the 32 ETH minimum they must "
        "have held while active. Both choices bias the measured concentration "
        "downward, so every real-network figure we report is a lower bound rather "
        "than a point estimate. Neither network experienced a liveness failure "
        "during the observation window, so the lead time results of Section V-C "
        "remain established on simulation and are not yet confirmed against a "
        "realised production failure."
    ))
    log.append("limitations: added the entity attribution and reconstruction caveat")

    # =====================================================================
    # 17  Conclusion, restructured around the seven requested points
    # =====================================================================
    start = find(doc, "IX. Conclusion and Future Work")
    ref_i = find_exact(doc, "References", start)
    for k in range(ref_i - 1, start, -1):
        drop(doc.paragraphs[k])

    clone_block_after(
        doc.paragraphs[find(doc, "IX. Conclusion and Future Work")], body_tpl, [
            # 1  the unified contribution
            "This work establishes information geometry as a unified mathematical "
            "framework for continuous security assessment in Proof-of-Stake "
            "systems, integrating decentralisation measurement, stability "
            "analysis, and governance optimisation within a single geometric "
            "formulation. What makes this one contribution rather than four is "
            "that all of it follows from a single object: once the staking "
            "simplex carries the Fisher Information Metric, the centralisation "
            "metric, the margin to the BFT danger region, the phase transition "
            "alarm, the shock response and the governance controller are all "
            "read off the same geometry. The ablation study shows that removing "
            "that metric removes every one of them at once.",

            # 2  the quantitative findings, in brief
            "The measurements bear this out. The curvature proxy diverged about "
            "70 epochs before a liveness failure where the Nakamoto coefficient "
            "gave about 5; a sybil death registered 9 times larger than a whale "
            "shift of equal Euclidean magnitude; natural gradient descent "
            "converged substantially faster than its Euclidean counterpart, "
            "which stalled altogether from the live Ethereum state; and two "
            "states whose static metrics agreed separated by roughly three "
            "thousand times in their shock response. On live data Ethereum "
            "carries a Nakamoto "
            "coefficient of 7 and a geodesic risk score of 0.77 at the 33% "
            "threshold, against 18 and 0.28 for Solana. Most consequentially, "
            "four traditional metrics inverted together after the slashing shock "
            "and reported a damaged network as improved.",

            # 3  significance and deployment
            "These are the invariant quantities rather than better heuristics: "
            "the Fisher metric is the only Riemannian metric on the simplex "
            "invariant under sufficient statistics, so what it measures belongs "
            "to the consensus information itself and not to a chosen coordinate "
            "system. In practice the framework is deployed as the hybrid "
            "five-layer architecture of Section IV-A, whose two per-epoch layers "
            "are cheap enough to run on a full validator set.",

            # 4  limitations, closing on the required balanced sentence
            "Several limitations bound these claims. The curvature estimate "
            "rests on a behavioural correlation proxy read from on-chain "
            "observables, and its mapping to an intrinsic Riemannian curvature "
            "is not exact. The live-network figures are computed on "
            "withdrawal-address clusters and a reconstructed history, both of "
            "which bias concentration downward, so they are lower bounds. "
            "Neither network failed during the observation window, so the lead "
            "time results remain established on simulation. Although further "
            "validation on production-scale PoS networks is required, the "
            "proposed framework establishes a strong mathematical foundation "
            "for continuous security assessment.",

            # 5  future scope, the emphasis of this section
            "The most immediate work is validation against a realised failure. "
            "The lead time results need a production incident, or a testnet "
            "driven deliberately into a liveness failure, before the curvature "
            "alarm can be relied on operationally; until then it is a prediction "
            "the framework makes rather than one it has been shown to keep. "
            "Direct entity attribution would tighten every concentration figure "
            "reported here, since clustering by withdrawal address splits any "
            "operator that spreads its validators over several addresses.",

            "Four further directions look most promising. First, real-time "
            "on-chain curvature estimation, possibly through zero-knowledge "
            "proofs of correlation structure, would move the framework from "
            "after-the-fact analysis to live monitoring, and it is the main "
            "engineering obstacle to deployment. Second, the correlation proxy "
            "deserves a better estimator: attestation patterns, client diversity "
            "and shared infrastructure all carry information about correlated "
            "validator behaviour that the stake-flow measure used here ignores. "
            "Third, the extension to quantum information geometry, replacing the "
            "Fisher metric with the Fubini-Study metric, appears necessary for "
            "liquid staking derivatives and restaking protocols, where the same "
            "stake secures several networks at once and the correlation "
            "structure is no longer local. Fourth, the equivalence between "
            "replicator dynamics and natural gradient flow suggests that staking "
            "markets already perform natural gradient optimisation, which raises "
            "the design question of whether governance should steer that flow "
            "rather than oppose it; a protocol whose emission and slashing "
            "functions hold the effective sectional curvature in the stable "
            "regime would be the first concrete test of that idea. Beyond these, "
            "nothing in the construction is specific to stake, so any consensus "
            "mechanism whose participation can be written as a distribution over "
            "participants, including delegated Proof-of-Stake and "
            "reputation-weighted validator sets, is within reach of the same "
            "analysis.",

            # 6  close
            "The geometric structure of the staking manifold is not imposed from "
            "outside; it is the intrinsic shape of the information that "
            "validators collectively produce. Measuring security in this native "
            "geometry reveals phenomena that flat-space analysis cannot see at "
            "all.",
        ])
    log.append("conclusion: rewritten shorter, citation-free, weighted toward "
               "future scope")

    # =====================================================================
    # 18  References for the three data sources
    # =====================================================================
    last_ref = doc.paragraphs[find(doc, "[54] S. King and S. Nadal")]
    clone_block_after(last_ref, last_ref, [
        "[55] Ethereum Beacon Chain API, endpoint "
        "/eth/v1/beacon/states/head/validators, public consensus node, complete "
        "validator registry at head slot 14,878,364, accessed 30 Jul. 2026.",
        "[56] Solana JSON RPC, method getVoteAccounts, "
        "api.mainnet-beta.solana.com, validator stake distribution at epoch "
        "1,009, accessed 30 Jul. 2026.",
        "[57] Stakewiz validator index, api.stakewiz.com/validators, operator "
        "labels, autonomous system and location metadata for Solana validators, "
        "accessed 30 Jul. 2026.",
    ])
    log.append("references: added the three data sources as [55] to [57]")

    # =====================================================================
    # 19  Decorative letterforms, in the text and inside the equation images
    # =====================================================================
    log.append(f"decorative capitals replaced with plain ones in the text "
               f"({normalise_letterforms(doc)} text nodes touched)")
    swapped = swap_equation_images(doc)
    log.append(f"equation images redrawn with plain capitals "
               f"({len(swapped)} of 22: {', '.join(swapped)})")

    # =====================================================================
    # 20  Simulation figures, replaced with the section-sign-free versions
    # =====================================================================
    _sw = swap_simulation_figures(doc)
    log.append(f"simulation figures replaced with section-sign-free renders "
               f"({len(_sw)} of 10: {', '.join(_sw)})")

    # =====================================================================
    # 21  Figure sizing, so a single plot does not take most of a page
    # =====================================================================
    _ch, _saved = shrink_figures(doc)
    log.append(f"figures capped in height ({len(_ch)} resized, "
               f"{_saved:.1f} inches of column height recovered, "
               f"about {_saved/9.0:.1f} pages)")

    # =====================================================================
    # 22  Dashes last, so it also covers everything just written
    # =====================================================================
    log.append(f"long dashes replaced with plain hyphens "
               f"({normalise_dashes(doc)} text nodes touched)")

    doc.save(DST)
    print(f"wrote {DST}")
    for line in log:
        print("  -", line)


if __name__ == "__main__":
    main()

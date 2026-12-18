"""Draw docs/pipeline.svg, the overview of the MAVIC pipeline.

Usage: python docs/make_pipeline_figure.py docs/pipeline.svg
Module numbers M1-M13 match the module table in README.md.
"""
import sys
W, H = 1200, 1250
out = []
def a(s): out.append(s)
def esc(t): return t.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")

COL = {"au":"#D55E00","vi":"#0072B2","li":"#009E73","md":"#7a7a7a"}

def text_lines(x, y, lines, anchor="middle", first="t", rest="n", lh=15):
    for i, ln in enumerate(lines):
        cls = first if i == 0 else rest
        if isinstance(ln, tuple): cls, ln = ln
        a(f'<text x="{x}" y="{y+i*lh}" text-anchor="{anchor}" class="{cls}">{esc(ln)}</text>')

def module(x, y, w, h, mid, lines, strips=(), lh=15):
    a(f'<rect class="mod" x="{x}" y="{y}" width="{w}" height="{h}"/>')
    if strips:
        sh = (h-1)/len(strips)
        for i, s in enumerate(strips):
            a(f'<rect x="{x+0.5}" y="{y+0.5+i*sh:.1f}" width="6" height="{sh:.1f}" fill="{COL[s]}"/>')
    # module id badge
    a(f'<rect x="{x+w-34}" y="{y}" width="34" height="18" fill="#202020"/>')
    a(f'<text x="{x+w-17}" y="{y+13}" text-anchor="middle" class="badge">{mid}</text>')
    text_lines(x+w/2+3, y+19, lines, lh=lh)

def data(x, y, w, h, lines, kind, lh=14):
    cls = {"restricted":"dres","repo":"drel","zenodo":"dpro"}[kind]
    a(f'<rect class="{cls}" x="{x}" y="{y}" width="{w}" height="{h}"/>')
    if kind == "restricted": a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="url(#hatch)"/>')
    tag = {"restricted":"NOT SHARED","repo":"IN THIS REPOSITORY","zenodo":"ZENODO DATASET"}[kind]
    a(f'<text x="{x+5}" y="{y+11}" class="tag">{tag}</text>')
    text_lines(x+w/2, y+26, lines, first="dt", rest="dn", lh=lh)

def arrow(pts, dashed=False):
    d = "M" + " L".join(f"{px},{py}" for px, py in pts)
    da = ' stroke-dasharray="4 3"' if dashed else ""
    a(f'<path class="ln" d="{d}"{da} marker-end="url(#arr)"/>')

LABELS = []
def band(y, h, title, sub):
    a(f'<rect x="8" y="{y}" width="{W-16}" height="{h}" class="band"/>')
    LABELS.append(f'<text x="40" y="{y+20}" class="h halo">{esc(title)}</text>')
    LABELS.append(f'<text x="40" y="{y+36}" class="bs halo">{esc(sub)}</text>')

a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="\'DejaVu Sans\', Verdana, sans-serif" fill="#111">')
a('''<!-- MAVIC pipeline schematic. Visual language follows the MAVIC result figures and the sample-flow figure:
     Okabe-Ito modality colours (palette.json), DejaVu Sans, square corners. -->
<defs>
  <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#555555"/></marker>
  <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="6" stroke="#d4d4d4" stroke-width="2"/></pattern>
</defs>
<style>
  .band { fill:#f6f6f6; stroke:none; }
  .mod  { fill:#ffffff; stroke:#303030; stroke-width:1.1; }
  .dres { fill:#ececec; stroke:#707070; stroke-width:0.9; stroke-dasharray:4 3; }
  .drel { fill:#ffffff; stroke:#202020; stroke-width:2; }
  .dpro { fill:#ffffff; stroke:#202020; stroke-width:2; stroke-dasharray:7 3; }
  .ln   { stroke:#555555; stroke-width:1.2; fill:none; }
  .h    { font-size:15px; font-weight:bold; }
  .bs   { font-size:11.5px; fill:#404040; font-style:italic; }
  .t    { font-size:13px; font-weight:bold; }
  .n    { font-size:11.5px; }
  .s    { font-size:11px; fill:#404040; font-style:italic; }
  .dt   { font-size:12px; font-weight:bold; }
  .dn   { font-size:11px; }
  .tag  { font-size:8.5px; font-weight:bold; fill:#505050; letter-spacing:0.5px; }
  .badge{ font-size:11px; font-weight:bold; fill:#ffffff; }
  .lg   { font-size:11px; fill:#202020; }
  .halo { paint-order:stroke; stroke:#f6f6f6; stroke-width:5px; stroke-linejoin:round; }
  .el   { font-size:10.5px; fill:#404040; font-style:italic; }
</style>''')
a(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')

# ---------------- Band A: study inputs ----------------
band(10, 190, "Study inputs", "Danish YouTube data donation (Bechmann et al., 2025); M1 is a separate repository")
data(40, 58, 270, 54, ["Donated watch histories", "1,063 donors"], "restricted")
data(40, 128, 270, 54, ["Donor demographics", "age, gender, education"], "restricted")
module(420, 58, 330, 124, "M1", ["Sampling and download",
    "watch histories without ads and YouTube Music,",
    "July 2019 – June 2024; 20 random videos",
    "per donor, unavailable draws replaced;",
    "yt-dlp, ≤ 360p, .info.json metadata",
    ("s","AU-DATALAB/Youtube-Video-Sampling-…")], strips=("md",), lh=15)
data(860, 58, 300, 124, ["Videos and metadata", "20,180 video files", "yt-dlp .info.json sidecars:", "title, description, categories,", "tags, reported duration"], "restricted")
arrow([(310, 85), (418, 85)])
arrow([(750, 120), (858, 120)])

# ---------------- Band B: extract ----------------
band(212, 448, "1 · Feature extraction",
     "package mavic-feature-extractor 1.0.1 (extract/), Python 3.11, notebooks 00–03, CPU; Whisper optionally on GPU")
module(420, 268, 330, 56, "M2", ["Inspect", "file hashes, ffprobe durations;", "duration as reported by YouTube"], strips=("md",), lh=14)
arrow([(1010, 182), (1010, 256), (585, 256), (585, 266)])

# columns
module(40, 352, 330, 118, "M3", ["Appearance (175)",
    "keyframe every 10 s (FFmpeg)",
    "colour, texture, composition: OpenCV,",
    "scikit-image, PyWavelets; persons, faces,",
    "hands: MobileNet-SSD, YuNet, MediaPipe"], strips=("vi",), lh=15)
module(40, 486, 330, 78, "M4", ["Motion (13)",
    "Farnebäck optical flow (OpenCV)",
    "shot boundaries (PySceneDetect)"], strips=("vi",))
module(435, 352, 330, 118, "M5", ["Acoustic (30)",
    "mono audio, 22.05 kHz (FFmpeg)",
    "10 s blocks, librosa:",
    "spectral, volume, silence, rhythm"], strips=("au",))
module(830, 352, 330, 118, "M6", ["Language, transcription (1)",
    "Whisper “large”: language of first 30 s",
    "if confidence > .98: Whisper “turbo”",
    "transcribes the full audio"], strips=("li",))
module(830, 486, 330, 78, "M7", ["Text features (51)",
    "spaCy pipelines (24 languages),",
    "TextDescriptives; words per minute"], strips=("li",))
arrow([(500, 324), (500, 338), (205, 338), (205, 350)])
arrow([(585, 324), (585, 350)])
arrow([(670, 324), (670, 338), (995, 338), (995, 350)])
arrow([(205, 470), (205, 484)])
arrow([(995, 470), (995, 484)])
module(270, 590, 660, 54, "M8", ["Export",
    "candidate table (271 = 189 visual incl. duration, 30 audio, 52 linguistic), feature dictionary"], strips=("vi","au","li"), lh=16)
arrow([(205, 564), (205, 576), (400, 576), (400, 588)])
arrow([(600, 470), (600, 588)])
arrow([(995, 564), (995, 576), (800, 576), (800, 588)])

# ---------------- Band C: assess ----------------
band(672, 330, "2 · Representation assessment",
     "package mavic-assessment 1.0.1 (assess/), Python 3.12, command-line tool mavic; reference pipelines as optional extras, GPU")
data(270, 720, 300, 56, ["Per-video candidate features", "20,180 videos × 271 features"], "zenodo")
arrow([(420, 644), (420, 718)])
module(40, 800, 330, 104, "M9", ["Feature selection  (mavic select)",
    "> 30 s; complete, finite, ≥ 10 values;",
    "SD over volatility; greedy |r| > .80",
    "→ 133 features: 86 visual, 13 audio,",
    "34 linguistic"], strips=("vi","au","li"))
arrow([(330, 776), (330, 788), (205, 788), (205, 798)])

module(830, 720, 330, 184, "M10", ["Representation pipelines"], strips=())
# sub boxes
def sub(y, title, line, strips):
    a(f'<rect x="846" y="{y}" width="298" height="46" fill="#ffffff" stroke="#909090" stroke-width="0.8"/>')
    for i, s in enumerate(strips):
        hh = 46/len(strips)
        a(f'<rect x="846.5" y="{y+0.5+i*hh:.1f}" width="5" height="{hh-1:.1f}" fill="{COL[s]}"/>')
    a(f'<text x="998" y="{y+18}" text-anchor="middle" class="dt">{esc(title)}</text>')
    a(f'<text x="998" y="{y+34}" text-anchor="middle" class="dn">{esc(line)}</text>')
sub(746, "OpenCLIP ViT-B-32 (512-d)", "16 frames across the whole video", ("vi",))
sub(798, "LCO-Embedding-Omni-7B (3,584-d)", "central 16 s, video and audio", ("vi","au"))
sub(850, "F2LLM-v2-4B (2,560-d)", "title, description, categories, tags", ("md",))
# videos -> M10 along right margin
arrow([(1010, 204), (1178, 204), (1178, 700), (995, 700), (995, 718)])
a('<circle cx="1010" cy="204" r="2.6" fill="#555555"/>')

module(435, 800, 330, 104, "M11", ["Linear probing  (mavic probe)",
    "ridge regression per feature, 5 folds,",
    "embeddings standardised per fold,",
    "RidgeCV penalty; out-of-fold R²"], strips=())
arrow([(370, 852), (433, 852)])
arrow([(828, 852), (767, 852)])
data(830, 920, 330, 62, ["Embeddings", "3 pipelines × 18,521 videos"], "zenodo")
arrow([(995, 904), (995, 918)])
data(435, 920, 330, 62, ["Coverage scores", "133 features × 3 pipelines"], "repo")
arrow([(600, 904), (600, 918)])
data(40, 920, 330, 62, ["MAVIC v1 vocabulary", "133 feature definitions"], "repo")
arrow([(205, 904), (205, 918)])

# ---------------- Band D: paper analysis ----------------
band(1014, 150, "3 · Study analyses", "assess/paper/analysis, Python 3.12; figures and tables read the released aggregate results")
module(40, 1060, 330, 92, "M12", ["Audience analysis",
    "donor means (≥ 5 videos), OLS on age,",
    "gender, education; adjusted R²"], strips=("vi","au","li"))
# demographics -> M12 along left margin
arrow([(40, 155), (22, 155), (22, 1106), (38, 1106)])
module(435, 1060, 330, 92, "M13", ["Figures and tables",
    "coverage profiles, coverage by modality,",
    "blind spots, feature-selection table"], strips=())
arrow([(600, 982), (600, 1058)])
arrow([(370, 1106), (433, 1106)])
data(830, 1060, 330, 92, ["Aggregate results", "coverage and audience scores,", "selection audits, figures"], "repo")
arrow([(765, 1106), (828, 1106)])
# M9 selected features feed M12 too: short note
a('<text x="205" y="1000" text-anchor="middle" class="el">selected features also enter M12</text>')

# ---------------- Legend ----------------
ly = 1186
a(f'<rect class="mod" x="40" y="{ly}" width="26" height="16"/><text x="74" y="{ly+12}" class="lg">Module (Mx = row of the module table)</text>')
x = 330
for s, lab in (("vi","visual"),("au","audio"),("li","linguistic"),("md","metadata / other")):
    a(f'<rect x="{x}" y="{ly}" width="6" height="16" fill="{COL[s]}"/><text x="{x+11}" y="{ly+12}" class="lg">{lab}</text>')
    x += 32 + len(lab)*6.2
a(f'<rect class="dres" x="40" y="{ly+24}" width="26" height="16"/><rect x="40" y="{ly+24}" width="26" height="16" fill="url(#hatch)"/><text x="74" y="{ly+36}" class="lg">Not shared (privacy, copyright)</text>')
a(f'<rect class="dpro" x="270" y="{ly+24}" width="26" height="16"/><text x="304" y="{ly+36}" class="lg">Released as Zenodo dataset (CC BY 4.0)</text>')
a(f'<rect class="drel" x="600" y="{ly+24}" width="26" height="16"/><text x="634" y="{ly+36}" class="lg">Released in this repository (CC BY 4.0)</text>')
a(f'<text x="870" y="{ly+12}" class="lg">Numbers in brackets: candidate features</text>')
out.extend(LABELS)
a('</svg>')
open(sys.argv[1], "w").write("\n".join(x for x in out if x))

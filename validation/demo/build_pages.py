"""Build the per-demo MATLAB-vs-Python comparison pages and the index.html hub.

Run from anywhere: python validation/demo/build_pages.py
demo_timecourse_data_analysis.html is hand-made; this script only adds a back
link to it. The other three pages are generated from the PNG names here
(matlab_<prefix>_* on the left, py_<prefix>_* on the right).
"""
import html
import re
from pathlib import Path

HERE = Path(__file__).parent
TC = HERE / "demo_timecourse_data_analysis.html"
src = TC.read_text(encoding="utf-8")
HEAD_CSS = re.search(r"<style>.*?</style>", src, re.S).group(0)
ZOOM = re.search(r"<dialog.*?</script>", src, re.S).group(0)
BACK = '<p class="back"><a href="index.html">&larr; All demos</a></p>'
EXTRA_CSS = "<style>.back{margin:0 0 10px}.back a{color:var(--p);font-weight:600}.hub a{color:var(--p)}.hub li{margin:10px 0}</style>"

PAGES = [
    ("demo_timecourse_data_analysis", None, "libtimeseries/demo_timecourse_data_analysis.m",
     "demo/demo_timecourse_data_analysis.py",
     "Single-session plot_timecourse, multi-session population plots, quiz 3.3, Parts 3-4."),
    ("demo_population_analysis_framework", "bt", "demo/demo_population_analysis_framework.m",
     "demo/demo_population_analysis_framework.py",
     "libbigtable loading of the 10-mouse demo dataset, then bar/scatter/barpair plots of aPD."),
    ("demo_population_functions", "pf", "libpopulation/demo_population_analysis_functions.m",
     "demo/demo_population_functions.py",
     "libpopulation plotting functions on seeded synthetic data."),
    ("demo_analyse_state_space", "ss", "libss/demo_analyse_state_space.m",
     "demo/demo_analyse_state_space.py",
     "State-space analysis: Motion Parallax psths, synthetic data, probe recording. "
     "MATLAB figures come from matlab_scripts/run_demo_analyse_state_space*.m (read-only run). "
     "As written, the .m stops in three places: analyze_state_space(TCN_MP0) indexes traj_cmap "
     "out of range, the synthetic cell uses Mante2013's nanstd (the script removes it only in its last "
     "cell), and kmeansinit is not on the path. The runner skips past the first and fixes the path for "
     "the other two; no .m file was changed."),
    ("demo_photometry_preprocessing", "ff", "libff/demo_photometry_preprocessing.m",
     "demo/demo_photometry_preprocessing.py",
     "libff: 60 Hz notch, slow-drift baseline and red-channel regression on the example photometry signal "
     "(preprocess_photometry debug figure)."),
]


def label(stem, prefix):
    rest = stem[len(prefix) + 1:]
    m = re.match(r"(p?\d+[a-z]?)_(.*)", rest)
    code, name = (m.group(1), m.group(2)) if m else ("", rest)
    return code, name.replace("_", " ")


def gallery(name, prefix, mfile, pyfile, blurb):
    stems = sorted({re.sub(r"^(matlab|py)_", "", p.stem) for p in HERE.glob(f"*_{prefix}_*.png")
                    if re.match(rf"(matlab|py)_{prefix}_", p.name)})
    arts = []
    for s in stems:
        code, nm = label(s, prefix)
        cells = []
        for side, pre in (("MATLAB", "matlab_"), ("Python", "py_")):
            f = HERE / f"{pre}{s}.png"
            cells.append(f'<figure><figcaption>{side}</figcaption>' + (
                f'<img loading="lazy" src="{f.name}" alt="{side} {html.escape(nm)}">' if f.exists()
                else ('<div class="miss">No figure saved</div>' if side == 'MATLAB' else '<div class="miss">The Python port does not draw this figure</div>')) + '</figure>')
        arts.append(f'<article><h3><b>{code}</b> {html.escape(nm)}</h3><div class="pair">{"".join(cells)}</div></article>')
    doc = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
           f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>MATLAB vs Python: {name}</title>'
           f'{HEAD_CSS}{EXTRA_CSS}</head><body><header>{BACK}<h1>{name}</h1>'
           f'<p><code>{mfile}</code> (<b style="color:var(--m)">MATLAB</b>, left) vs <code>{pyfile}</code> '
           f'(<b style="color:var(--p)">Python</b>, right). {html.escape(blurb)} Click a figure to enlarge it.</p></header>'
           f'<main>{"".join(arts)}</main>{ZOOM}</body></html>')
    (HERE / f"{name}.html").write_text(doc, encoding="utf-8")
    return len(stems)


rows = []
for name, prefix, mfile, pyfile, blurb in PAGES:
    if prefix is None:
        if BACK not in src:
            TC.write_text(src.replace("<header>", "<header>" + BACK, 1).replace("</style>", "</style>" + EXTRA_CSS, 1),
                          encoding="utf-8")
        n = len(re.findall(r"<article>", src))
    else:
        n = gallery(name, prefix, mfile, pyfile, blurb)
    rows.append(f'<li><a href="{name}.html"><b>{name}</b></a> &middot; {n} figures<br>'
                f'<code>{mfile}</code> &rarr; <code>{pyfile}</code><br>{html.escape(blurb)}</li>')

hub = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
       f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>pylibkm demos: MATLAB vs Python</title>'
       f'{HEAD_CSS}{EXTRA_CSS}</head><body><header><h1>pylibkm demos: MATLAB vs Python</h1>'
       f'<p>One page per ported libkm demo script, MATLAB figure on the left and Python on the right.</p></header>'
       f'<main><ul class="hub">{"".join(rows)}</ul></main></body></html>')
(HERE / "index.html").write_text(hub, encoding="utf-8")
print("\n".join(re.sub("<[^>]+>", "", r)[:90] for r in rows))

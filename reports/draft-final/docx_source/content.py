# Body of the ENS 492 Draft Final Report. Every number has a row in ../claims.md.
# Blocks: ("h1"|"h2"|"h3"|"p"|"b"|"ref"|"uh", text) · ("fig", key, width_in, caption)
#         ("tab", caption, header, rows, widths, note) · ("pb",)
# The text of each main section is in sections/sNN_*.py, run here in report order.

from pathlib import Path

FIGURES = {
    "tasks": "fig0_tasks.png",
    "system": "fig1_system.png",
    "retention": "fig2_retention.png",
    "viewer": "fig3_viewer.png",
}

B = []


def h1(t):
    B.append(("h1", t))


def h2(t):
    B.append(("h2", t))


def h3(t):
    B.append(("h3", t))


def p(t):
    B.append(("p", t))


def b(t):
    B.append(("b", t))


def tab(cap, header, rows, widths, note=None):
    B.append(("tab", cap, header, rows, widths, note))


def fig(key, width, cap):
    B.append(("fig", key, width, cap))


ORDER = [
    "s01_summary", "s02_problem", "s03_method", "s04_results", "s05_impact", "s06_ethics",
    "s07_management", "s08_conclusion", "s09_appendix", "s10_references",
]

_here = Path(__file__).parent / "sections"
for _name in ORDER:
    _f = _here / f"{_name}.py"
    if _f.exists():
        exec(compile(_f.read_text(encoding="utf-8"), str(_f), "exec"))

BLOCKS = B

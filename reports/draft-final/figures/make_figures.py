"""Figures for the ENS 492 Draft Final Report (PNG + PDF).

Reads only files already in ``runs/v2/``; trains and evaluates nothing.

    python reports/draft-final/figures/make_figures.py [--viewer-shot <png>]

Every figure is drawn at the report's text width (6.3 in) in Times New Roman, so it is placed at
100 % and its font sizes are the printed sizes.

Fig. 1  The system, drawn, no data: shared opening + recogniser -> skill graph -> active stack.
        The graph is read from the frozen nodes' ``meta.json`` (children lists).
Fig. 2  Retention: successes per 100 common layouts (210000-210099), routed hierarchy
        (``runs/v2/w8_w4b_common_map.json``) vs sequential flat PPO
        (``runs/v2/w4b_sequential_s{42,43,44}.json``), Unlock and DoorKey, stages 1-3.
        Both deterministic (see claims.md section 3).
Fig. 3  A frame of the viewer: a headless-browser screenshot, used whole
        (``--viewer-shot``); skipped when not given.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUNS = ROOT / "runs" / "v2"
WIDTH = 6.3

INK = "#000000"
INK_2 = "#404040"
FROZEN_FILL = "#dbe8f6"
FROZEN_EDGE = "#1f4e8c"
ROOT_FILL = "#fde9d9"
ROOT_EDGE = "#a0400f"
BLUE = "#1f5fbf"
ORANGE = "#d9541e"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print(f"wrote {out / name}.png/.pdf")


def _box(ax, x, y, w, h, text="", *, fill="white", edge=INK, size=8.5, weight="normal", lw=0.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fill, ec=edge, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                weight=weight, color=INK, linespacing=1.2)


def _arrow(ax, a, b, *, color=INK, lw=0.8, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw,
                                 ls=ls, shrinkA=0, shrinkB=0))


def _panel(ax, x, y, text):
    ax.text(x, y, text, fontsize=9.5, weight="bold", ha="left", va="bottom")



# ----------------------------------------------------------------------------- Fig. 0 (tasks)
def fig0_tasks(out: Path) -> None:
    """First frame of four recorded episodes in ``demo/viewer/data.js`` (layout 210000)."""
    import base64
    import io
    from PIL import Image
    raw = (ROOT / "demo" / "viewer" / "data.js").read_text(encoding="utf-8")
    demo = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    eps = {(e["arm"], e["task"], e.get("env_id")): e for e in demo["episodes"] if e["seed"] == 210000}
    picks = [("Unlock", eps[("hierarchy", "unlock", None)]),
             ("DoorKey", eps[("hierarchy", "doorkey", None)]),
             ("UnlockPickup", eps[("hierarchy", "unlockpickup", None)]),
             ("BlockedUnlockPickup", eps[("supplied", "unlockpickup", "MiniGrid-BlockedUnlockPickup-v0")])]
    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 1.55),
                             gridspec_kw={"width_ratios": [264 / 144, 1, 264 / 144, 264 / 144]})
    for ax, (title, ep) in zip(axes, picks):
        im = Image.open(io.BytesIO(base64.b64decode(ep["r"][0]["f"]))).convert("RGB")
        ax.imshow(im, interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout(w_pad=0.6)
    _save(fig, out, "fig0_tasks")

# ----------------------------------------------------------------------------- Fig. 1
PLAIN = {
    "get_key": "key-fetching", "open_door": "door-opening", "go_to_goal": "go-to-goal",
    "drop_held": "drop", "pickup_box": "box-picking", "unlock_door": "door-unlocking",
    "solve_doorkey": "DoorKey skill", "unlock_pickup": "UnlockPickup skill",
}
NODE_DIRS = {
    "get_key": "0-1_get_key", "open_door": "0-2_open_door", "go_to_goal": "0-3_go_to_goal",
    "drop_held": "0-9_drop_held", "pickup_box": "0-4_pickup_box",
    "unlock_door": "1-1_unlock_door", "solve_doorkey": "2-1_solve_doorkey",
    "unlock_pickup": "2-2_unlock_pickup",
}


def _children(name: str) -> list[str]:
    meta = json.loads((RUNS / NODE_DIRS[name] / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "frozen", name
    out = []
    for c in meta.get("children", []):
        cid = c if isinstance(c, str) else c.get("id", c.get("node_id"))
        out.append(cid.split("} ")[-1])
    return out


def fig1_system(out: Path) -> None:
    H = 4.35
    fig = plt.figure(figsize=(WIDTH, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, H)
    ax.axis("off")

    # (a) recognition pipeline, top row
    _panel(ax, 0.0, 4.1, "(a) Recognising the task at the start of an episode")
    steps = [
        ("Episode starts", "task name\nnot given"),
        ("Shared opening", "door-unlocking skill runs\n(same on every task)"),
        ("Recogniser (GRU)", "reads the last 20\nobservations"),
        ("Top-level skill chosen", "Unlock, DoorKey or\nUnlockPickup"),
    ]
    xs, w, y0, h = [0.0, 1.6, 3.2, 4.8], 1.45, 3.12, 0.85
    for (title, body), x in zip(steps, xs):
        _box(ax, x, y0, w, h)
        ax.text(x + w / 2, y0 + h - 0.2, title, ha="center", va="center", fontsize=8.5,
                weight="bold")
        ax.text(x + w / 2, y0 + 0.3, body, ha="center", va="center", fontsize=8,
                linespacing=1.2)
    for x in xs[:-1]:
        _arrow(ax, (x + w, y0 + h / 2), (x + w + 0.15, y0 + h / 2))

    # (b) skill graph (from the frozen nodes' children)
    _panel(ax, 0.0, 2.72, "(b) Frozen skills of the three tasks")
    pos = {  # x, y of box lower-left
        "solve_doorkey": (0.9, 2.12), "unlock_pickup": (2.4, 2.12),
        "unlock_door": (0.5, 1.28),
        "get_key": (0.45, 0.32), "open_door": (1.17, 0.32), "go_to_goal": (1.89, 0.32),
        "drop_held": (2.61, 0.32), "pickup_box": (3.33, 0.32),
    }
    bw, bh = 0.66, 0.36
    wide = {"solve_doorkey": 1.2, "unlock_pickup": 1.35, "unlock_door": 0.9}
    centers = {}
    for name, (x, y) in pos.items():
        ww = wide.get(name, bw)
        is_root = name in ("solve_doorkey", "unlock_pickup", "unlock_door")
        _box(ax, x, y, ww, bh, PLAIN[name], fill=ROOT_FILL if is_root else FROZEN_FILL,
             edge=ROOT_EDGE if is_root else FROZEN_EDGE, size=8)
        centers[name] = (x + ww / 2, y, y + bh)
    for parent in ("solve_doorkey", "unlock_pickup", "unlock_door"):
        for child in _children(parent):
            px, pb, _ = centers[parent]
            cx, _, ct = centers[child]
            _arrow(ax, (px, pb), (cx, ct), color=INK_2, lw=0.6)
    for lab, y in (("level 2", 2.30), ("level 1", 1.46), ("level 0", 0.50)):
        ax.text(0.0, y, lab, fontsize=7.5, color=INK_2, va="center")
    ax.text(0.0, 0.08, "Arrow: may choose. Orange: a composite skill; DoorKey and UnlockPickup\n"
            "skills, and door-unlocking, are the top-level skills of the three tasks.",
            fontsize=7.5, color=INK_2, va="center", linespacing=1.2)

    # (c) active stack
    _panel(ax, 4.3, 2.72, "(c) The active stack, one moment")
    stack = ["DoorKey skill", "door-unlocking", "key-fetching"]
    sx, sw, sh = 4.75, 1.2, 0.34
    for i, t in enumerate(stack):
        y = 2.15 - i * 0.62
        _box(ax, sx, y, sw, sh, t, fill=ROOT_FILL if i < 2 else FROZEN_FILL,
             edge=ROOT_EDGE if i < 2 else FROZEN_EDGE, size=8)
        if i:
            _arrow(ax, (sx + sw / 2, y + 0.62), (sx + sw / 2, y + sh))
            ax.text(sx + sw / 2 + 0.06, y + sh + 0.14, "chose", fontsize=7.5, color=INK_2,
                    style="italic")
    _arrow(ax, (sx + sw / 2, 2.15 - 2 * 0.62), (sx + sw / 2, 0.55))
    ax.text(sx + sw / 2, 0.42, "action (turn, move, pick up, ...)", fontsize=7.5,
            ha="center", va="center")
    ax.text(4.3, 0.12, "Each step: goals and time limits\nchecked from the top down.",
            fontsize=7.5, color=INK_2, va="center", linespacing=1.2)

    _save(fig, out, "fig1_system")


# ----------------------------------------------------------------------------- Fig. 2
def fig2_retention(out: Path) -> None:
    common = json.loads((RUNS / "w8_w4b_common_map.json").read_text(encoding="utf-8"))
    hier = {}
    for r in common["rows"]:
        hier.setdefault((r["task"], r["training_seed"]), {})[r["stage"]] = r["routed_successes"]
    flat = {}
    for s in (42, 43, 44):
        d = json.loads((RUNS / f"w4b_sequential_s{s}.json").read_text(encoding="utf-8"))
        for st in d["stages"][:3]:
            assert st["matrix"]["unlock"]["n_episodes"] == 100
            for task in ("unlock", "doorkey"):
                flat.setdefault((task, s), {})[st["stage"]] = st["matrix"][task]["successes"]

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), sharey=True)
    labels = ["after\nUnlock", "after\nDoorKey", "after\nUnlockPickup"]
    markers = {42: "o", 43: "s", 44: "^"}
    for ax, task, first, title in ((axes[0], "unlock", 1, "Unlock"),
                                   (axes[1], "doorkey", 2, "DoorKey")):
        stages = list(range(first, 4))
        for s in (42, 43, 44):
            jit = (s - 43) * 0.04
            h = [hier[(task, s)][k] for k in stages]
            f = [flat[(task, s)][k] for k in stages]
            ax.plot([k + jit for k in stages], h, color=BLUE, marker=markers[s], ms=4, lw=1.1)
            ax.plot([k + jit for k in stages], f, color=ORANGE, marker=markers[s], ms=4, lw=1.1,
                    ls="--", mfc="white")
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlim(0.7, 3.3)
        ax.set_ylim(-5, 105)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", color="#d9d9d9", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("successes per 100 layouts")
    handles = [Line2D([], [], color=BLUE, lw=1.1, label="our system (recognition included)"),
               Line2D([], [], color=ORANGE, lw=1.1, ls="--", label="flat PPO, trained in sequence")]
    handles += [Line2D([], [], color=INK_2, marker=markers[s], ls="", ms=4, mfc="white",
                       label=f"training seed {s}") for s in (42, 43, 44)]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    _save(fig, out, "fig2_retention")


# ----------------------------------------------------------------------------- Fig. 3
def fig3_viewer(out: Path, shot: Path) -> None:
    from PIL import Image
    im = Image.open(shot).convert("RGB")
    # the redesigned viewer (PR 52) fits one screen: keep it whole, scene tabs to timeline legend.
    # Shot: headless Edge, window 1100x1000, scale 2, scene 1, DoorKey, layout 210000, step 14,
    # scene tabs 5-6 unhidden as the live server shows them.
    im.save(out / "fig3_viewer.png", dpi=(300, 300))
    print(f"wrote {out / 'fig3_viewer.png'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--viewer-shot")
    a = ap.parse_args()
    out = Path(a.out)
    fig0_tasks(out)
    fig1_system(out)
    fig2_retention(out)
    if a.viewer_shot:
        fig3_viewer(out, Path(a.viewer_shot))


if __name__ == "__main__":
    main()

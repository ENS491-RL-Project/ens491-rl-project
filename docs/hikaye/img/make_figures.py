"""Draw the PNGs of docs/hikaye/README.md from recorded data only.

Run from the repo root, in the ens491 env:  python docs/hikaye/img/make_figures.py

doorkey_bolum.png  three frames of one recorded DoorKey episode. Frames, active stack and GRU
                   probabilities all come from the same records in demo/viewer/data.js.
"""
import base64
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LAYOUT_SEED = 210000
FRAMES = [(0, "bölüm başı"), (11, "anahtar alındı"), (18, "kapı açıldı, karar verildi")]
TASK_LABELS = {"unlock": "Unlock", "doorkey": "DoorKey", "unlockpickup": "UnlockPickup"}


def load_demo() -> dict:
    text = (ROOT / "demo" / "viewer" / "data.js").read_text(encoding="utf-8")
    return json.loads(text[len("window.DEMO="):].rstrip().rstrip(";"))


def doorkey_episode() -> None:
    demo = load_demo()
    names = [TASK_LABELS[n] for n in demo["meta"]["task_names"]]
    episode = next(e for e in demo["episodes"] if e["arm"] == "hierarchy"
                   and e["task"] == "doorkey" and e["seed"] == LAYOUT_SEED)
    fig, axes = plt.subplots(1, len(FRAMES), figsize=(10.5, 5.2))
    for ax, (t, label) in zip(axes, FRAMES):
        rec = episode["r"][t]
        image = Image.open(io.BytesIO(base64.b64decode(rec["f"]))).convert("RGB")
        ax.imshow(image, interpolation="nearest")
        ax.axis("off")
        ax.set_title(f"Adım {t}: {label}", fontsize=13, fontweight="bold")
        stack = " → ".join(s.split(" ", 1)[1] for s in rec["s"])
        guess = "\n".join(f"{n}: %{100 * p:.0f}" for n, p in zip(names, rec["pr"]))
        ax.text(0.5, -0.05, f"Çalışan: {stack}\n\nGRU'nun tahmini\n{guess}",
                transform=ax.transAxes, ha="center", va="top", fontsize=11, linespacing=1.4)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.30, wspace=0.08)
    fig.savefig(HERE / "doorkey_bolum.png", dpi=130, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    doorkey_episode()

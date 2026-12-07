"""
Minimal Streamlit GUI — ENS491 Progress Report I

Architectural flow display:
  - AE reconstruction error + novelty decision
  - GRU predicted task + confidence + probability bars
  - Column hierarchy (n, m, frozen, lateral connection)
  - Option selection history
  - Current action / reward (live mode only)

Modes:
  Demo mode (default): loads runs/demo_state.pkl as a plain dict of metrics.
  Live mode: routes a MiniGrid episode through a trained GRU and frozen v2 roots.
"""

from __future__ import annotations

import os
import pickle
import random
import time
from pathlib import Path
from typing import Optional

import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ENS491 — Hierarchical CRL Agent",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEMO_STATE_PATH = Path(__file__).parent.parent.parent / "runs" / "demo_state.pkl"

# ---------------------------------------------------------------------------
# Demo state loader
# ---------------------------------------------------------------------------

def _load_demo_state() -> dict:
    """Load plain-dict demo state. Returns a minimal default if file is missing."""
    if DEMO_STATE_PATH.exists():
        with open(DEMO_STATE_PATH, "rb") as f:
            return pickle.load(f)
    # Minimal default for first launch
    return {
        "ae_error": 0.031,
        "ae_threshold": 0.05,
        "is_novel": False,
        "gru_task_id": 0,
        "gru_confidence": 0.83,
        "gru_all_probs": [0.83, 0.17],
        "columns": [
            {"n": 0, "m": 1, "frozen": True, "lateral_source": None},
            {"n": 0, "m": 2, "frozen": False, "lateral_source": "{0,1}"},
        ],
        "meta_controllers": [
            {"layer": 1, "n_options": 1, "step_count": 42},
        ],
        "selection_history": [
            {"mc_step": i, "option_id": [0, 1], "reward": round(random.uniform(0.0, 1.0), 3)}
            for i in range(1, 11)
        ],
        "active_option_id": [0, 1],
        "active_option_steps": 47,
        "last_action": 2,
        "last_reward": 0.95,
        "is_training": False,
        "training_column": None,
    }


# ---------------------------------------------------------------------------
# Live state (optional)
# ---------------------------------------------------------------------------

def _run_live():
    import sys
    repo = Path(__file__).resolve().parents[2]
    for directory in (repo, repo / "scripts"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    from scripts.task_roots import load_task
    from src.skills.registry import NodeRegistry
    from src.task_detection.routing import load_router
    from src.training.node_trainer import execution_env_factory

    path = Path(st.text_input("Trained GRU checkpoint", "runs/v2/gru/plan2_replay_full_s42/stage3/calibrated.pt"))
    env_id = st.selectbox("Environment", ["MiniGrid-Unlock-v0", "MiniGrid-DoorKey-6x6-v0",
                                            "MiniGrid-UnlockPickup-v0"])
    seed = int(st.number_input("Episode seed", min_value=0, value=42))
    if not path.is_file():
        st.info("Select a trained checkpoint produced by scripts/train_gru_task.py.")
        return
    if st.button("Run episode"):
        registry = NodeRegistry(repo / "runs/v2")
        def root_for_name(name):
            node, temporary_env, _, _ = load_task(name, registry)
            temporary_env.close()
            return node

        router = load_router(path, root_for_name)
        env = execution_env_factory(env_id)()
        try:
            st.json(router.run_episode(env, seed))
        finally:
            env.close()


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

def _render_ae(d: dict) -> None:
    st.subheader("Autoencoder — Novelty Detection")
    col1, col2, col3 = st.columns(3)
    col1.metric("Reconstruction Error", f"{d['ae_error']:.4f}")
    col2.metric("Threshold", f"{d['ae_threshold']:.4f}")
    novelty_label = "YES — Novel" if d["is_novel"] else "NO — Familiar"
    novelty_color = "🔴" if d["is_novel"] else "🟢"
    col3.metric("Is Novel?", f"{novelty_color} {novelty_label}")


def _render_gru(d: dict) -> None:
    st.subheader("GRU — Task Identification")
    col1, col2 = st.columns(2)
    task_label = str(d["gru_task_id"]) if d["gru_task_id"] != -1 else "−1 (uncertain)"
    col1.metric("Predicted Task ID", task_label)
    col2.metric("Confidence", f"{d['gru_confidence']:.2%}")
    probs = d.get("gru_all_probs", [])
    if probs:
        import pandas as pd
        df = pd.DataFrame(
            {"Task": [f"Task {i}" for i in range(len(probs))], "P": probs}
        ).set_index("Task")
        st.bar_chart(df)


def _render_columns(d: dict) -> None:
    st.subheader("Progressive Network — Column Hierarchy")
    cols = d.get("columns", [])
    if not cols:
        st.info("No columns created yet.")
        return
    for c in cols:
        frozen_icon = "🔒 frozen" if c["frozen"] else "🟡 training"
        lateral = f"  ← {c['lateral_source']}" if c["lateral_source"] else ""
        st.markdown(f"- **`{{{c['n']},{c['m']}}}`** — {frozen_icon}{lateral}")
    if d.get("is_training") and d.get("training_column"):
        st.info(f"Training in progress: {d['training_column']}")


def _render_meta_controllers(d: dict) -> None:
    st.subheader("Meta-Controllers")
    mcs = d.get("meta_controllers", [])
    if not mcs:
        st.info("No MetaControllers active.")
        return
    for mc in mcs:
        st.markdown(
            f"- **Layer n={mc['layer']}** — {mc['n_options']} option(s), "
            f"{mc['step_count']} selections"
        )


def _render_option_history(d: dict) -> None:
    st.subheader("Option Selection History (last 20)")
    history = d.get("selection_history", [])
    if not history:
        st.info("No selections yet.")
        return
    import pandas as pd
    rows = []
    for h in history[-20:]:
        oid = h.get("option_id")
        oid_str = f"{{{oid[0]},{oid[1]}}}" if oid else "—"
        rows.append({
            "MC Step": h.get("mc_step", "—"),
            "Option": oid_str,
            "Reward": h.get("reward") if h.get("reward") is not None else "—",
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)


def _render_current(d: dict) -> None:
    st.subheader("Current Step")
    col1, col2, col3 = st.columns(3)
    oid = d.get("active_option_id")
    oid_str = f"{{{oid[0]},{oid[1]}}}" if oid else "None"
    col1.metric("Active Option", oid_str)
    col2.metric("Steps into Option", d.get("active_option_steps", 0))
    action = d.get("last_action")
    col3.metric("Last Action", str(action) if action is not None else "—")


# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

def main() -> None:
    st.title("ENS491 — Hierarchical Continual RL Agent")
    st.caption(
        "Architectural feasibility demonstration | Progress Report I | "
        "Systematic experiments and ablations come after this integration milestone."
    )

    # Sidebar
    with st.sidebar:
        st.header("Settings")
        live_mode = st.toggle("Live Mode", value=False)
        st.divider()
        st.markdown("**Stack**")
        st.markdown("- PyTorch 2.x + SB3\n- MiniGrid / Gymnasium\n- Progressive Networks")

    # Load state
    if live_mode:
        _run_live()
        return
    d = _load_demo_state()

    # Render panels
    _render_ae(d)
    st.divider()
    _render_gru(d)
    st.divider()

    left, right = st.columns([1, 1])
    with left:
        _render_columns(d)
        _render_meta_controllers(d)
    with right:
        _render_option_history(d)
        _render_current(d)

if __name__ == "__main__":
    main()

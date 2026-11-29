"""The regression sweep must fail on incomplete coverage, not pass on what it could load."""

import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import eval_regression  # noqa: E402

SRC = REPO / "runs" / "v2"


def _registry_copy(tmp_path):
    dst = tmp_path / "v2"
    dst.mkdir()
    for d in SRC.glob("[012]-*"):
        shutil.copytree(d, dst / d.name)
    return dst


@pytest.fixture
def sweep(monkeypatch, tmp_path):
    reg = _registry_copy(tmp_path)
    monkeypatch.setattr(eval_regression, "RUNS", reg)
    monkeypatch.setattr(eval_regression, "REPO", tmp_path)   # the report prints paths relative to it
    monkeypatch.setattr(eval_regression, "N_EVAL", 5)
    return reg


@pytest.mark.skipif(not (SRC / "0-1_get_key").exists(), reason="no frozen checkpoints")
def test_missing_child_checkpoint_fails_and_names_parents(sweep, capsys):
    shutil.rmtree(sweep / "0-1_get_key")
    assert eval_regression.main() == 1
    out = capsys.readouterr().out
    assert "incomplete coverage" in out
    for node in ("{0,1} get_key", "{1,1} unlock_door", "{2,1} solve_doorkey", "{2,2} unlock_pickup"):
        assert node in out.split("incomplete coverage")[1]


@pytest.mark.skipif(not (SRC / "0-1_get_key").exists(), reason="no frozen checkpoints")
def test_intact_registry_passes(sweep):
    # N_EVAL 5 would drift against the 50-episode records, so score identically to them.
    eval_regression.N_EVAL = 50
    assert eval_regression.main() == 0

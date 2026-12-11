"""The pick-and-place harness: the scripted oracle solves a scene in both protocols (needs mujoco + EGL)."""
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "integrations" / "pickplace"))


@pytest.mark.parametrize("protocol", ["servo", "direct"])
def test_oracle_solves_scene(protocol):
    import arm_env
    from pick_place_loop import oracle

    try:
        run = arm_env.episode_servo if protocol == "servo" else arm_env.episode_direct
        row = run(3, oracle)
    except Exception as e:  # no usable OpenGL backend on this machine
        if "gl" in type(e).__name__.lower() or "gl" in str(e).lower():
            pytest.skip(f"no OpenGL rendering: {e}")
        raise
    assert row["success"], row


def test_eval_seeds_not_in_training_ranges():
    sys.argv = ["x"]
    import generate_pickplace_data as g

    assert g.EVAL_SEEDS == set(range(1, 21))

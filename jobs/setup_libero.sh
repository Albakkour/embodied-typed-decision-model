#!/usr/bin/env bash
# Add LIBERO (simulation only) to .venv-train for scripts/libero_loop.py. Run once on a login node (needs
# internet), from the repository root:   bash jobs/setup_libero.sh
# LIBERO is cloned next to the repository (../external/LIBERO, where libero_loop.py looks for it) and installed
# without its own pins (numpy 1.22, robosuite 1.4.0, transformers 4.21 ...), which would break the training
# environment: numpy and mujoco are held at the versions .venv-train already has (S1-Arena needs mujoco 3.3.0).
set -euo pipefail
PY=.venv-train/bin/python
LIBERO=${LIBERO:-../external/LIBERO}
[ -d "$LIBERO/.git" ] || git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO"
NUMPY=$(env -u PYTHONPATH "$PY" -c "import numpy; print(numpy.__version__)")
MUJOCO=$(env -u PYTHONPATH "$PY" -c "import mujoco; print(mujoco.__version__)" 2>/dev/null || echo 3.3.0)
uv pip install --python "$PY" "numpy==$NUMPY" "mujoco==$MUJOCO" "robosuite==1.4.1" "bddl==1.0.1" future easydict \
    "gym==0.25.2" imageio imageio-ffmpeg
uv pip install --python "$PY" --no-deps -e "$LIBERO"
MUJOCO_GL=egl env -u PYTHONPATH PYTHONPATH="$LIBERO" "$PY" - <<'PYEOF'
import numpy, mujoco, robosuite
import libero.libero.envs  # noqa: F401  (the loop puts the clone on sys.path the same way)
print("numpy", numpy.__version__, "mujoco", mujoco.__version__, "robosuite", robosuite.__version__, "libero OK")
PYEOF

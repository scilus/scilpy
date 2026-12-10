set -e

VENV_PY=/opt/venvs/scilpy/bin/python

echo "Rebind development Scilpy to Python"
if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV_PY" -e .
else
    "$VENV_PY" -m ensurepip --upgrade >/dev/null 2>&1 || true
    "$VENV_PY" -m pip install -e .
fi
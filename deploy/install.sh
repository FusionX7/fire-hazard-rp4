#!/usr/bin/env bash
# Sets up the project on the Pi. deploy/to_pi.sh runs this for you.
# It can be run again at any time, and then only changes what is different.
set -euo pipefail
cd "$(dirname "$0")/.."

# The ribbon camera's software (picamera2) comes with the Pi's own Python, and
# works with no other one. So we use that Python, and let it see that software.
python=${PI_PYTHON:-/usr/bin/python3}
uv_version=0.13.9

fail() { echo "NOT OK: $*" >&2; exit 1; }

[ "$(uname -s) $(uname -m)" = "Linux aarch64" ] || fail "this is for a Raspberry Pi with a 64-bit system"
"$python" -c "import picamera2" 2>/dev/null || fail "picamera2 is missing. Run: sudo apt install -y python3-picamera2"
free_gb=$(($(df --output=avail -k . | tail -1) / 1024 / 1024))
[ "$free_gb" -ge 4 ] || fail "only $free_gb GB free on this disk, and this needs 4"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
    echo "Installing uv"
    curl -LsSf "https://astral.sh/uv/$uv_version/install.sh" | sh
fi

if ! grep -qs "include-system-site-packages = true" .venv/pyvenv.cfg; then
    uv venv --clear --python "$python" --system-site-packages
fi
echo "Installing packages. The first time takes a few minutes"
UV_PYTHON=$python uv sync --locked --no-dev

chmod 600 secrets.toml
.venv/bin/python -m fire_hazard_cnn.check_setup

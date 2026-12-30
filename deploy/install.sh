#!/usr/bin/env bash
# Sets up the project on the Pi, and starts every program: now, and every time
# the Pi boots. deploy/to_pi.sh runs this for you. It can be run again at any
# time.
#
#     systemctl --user start fire-hazard.target          # start everything
#     systemctl --user stop fire-hazard.target           # stop everything until the next boot
#     systemctl --user restart fire-hazard.target
#     systemctl --user disable --now fire-hazard.target  # stop for good (enable --now undoes it)
#     systemctl --user status 'fire-*'                   # how are they doing?
#     journalctl -f --user-unit 'fire-*'                 # what do they say?
#
# These are the detector, the notifier and HomeKit, and also the siren and the
# water if .env has a pin for them. Without a pin they would only pretend, and a
# button that only pretends is worse than none during a fire.
set -euo pipefail
cd "$(dirname "$0")/.."

# The ribbon camera's software (picamera2) comes with the Pi's own Python, and
# works with no other one. So we use that Python, and let it see that software.
python=${PI_PYTHON:-/usr/bin/python3}
uv_version=0.13.9
services=(fire-detector fire-notifier fire-homekit)
group=fire-hazard.target
units="$HOME/.config/systemd/user"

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

# This comes before anything is stopped, so a mistake in .env leaves the running alarm alone.
devices=$(.venv/bin/python -m fire_hazard_cnn.check_setup --devices) || fail "nothing was changed, so what was running still runs"
for device in $devices; do
    services+=("fire-$device")
done

# The services belong to this user, so nothing here needs sudo. "Linger" lets
# them start at boot and keep running when nobody is logged in.
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
if [ "$(loginctl show-user "$(id -un)" --property=Linger --value 2>/dev/null)" != yes ]; then
    loginctl enable-linger || fail "can't start services at boot. Run this, then try again: sudo loginctl enable-linger $(id -un)"
fi
mkdir -p "$units"
for service in fire-siren fire-water; do  # its pin was taken out of .env
    if [[ " ${services[*]} " != *" $service "* && -e "$units/$service.service" ]]; then
        systemctl --user --quiet disable --now "$service"
        rm "$units/$service.service"
    fi
done
for service in "${services[@]}"; do
    sed "s|@FOLDER@|$PWD|g" "deploy/$service.service" >"$units/$service.service"
done
[ -e "$units/$group" ] || new=yes
cp "deploy/$group" "$units/$group"
systemctl --user daemon-reload
# Whether they start at boot depends only on the group. "reenable" also moves
# services from before there was a group into it.
systemctl --user --quiet reenable "${services[@]}"
[ -z "${new:-}" ] || systemctl --user --quiet enable "$group"

# Only one program can use the camera, so the detector makes room for the check.
systemctl --user stop "$group" "${services[@]}"
problems=0
.venv/bin/python -m fire_hazard_cnn.check_setup || problems=1

# Also after a problem: a part of a fire alarm is better than none.
if systemctl --user --quiet is-enabled "$group"; then
    systemctl --user start "$group"
    .venv/bin/python -m fire_hazard_cnn.check_setup --running || problems=1
    for service in "${services[@]}"; do
        if systemctl --user --quiet is-active "$service"; then
            echo "OK      $service is running, and starts when the Pi boots"
        else
            echo "NOT OK  $service keeps stopping. See why: journalctl -n 50 --user-unit $service"
            problems=1
        fi
    done
else
    echo "The programs are switched off, so they stay off. To switch them on:"
    echo "    systemctl --user enable --now $group"
fi
exit $problems

#!/usr/bin/env bash
# Run this on the Mac. It copies the project to the Pi (about 5 MB), then sets
# it up there. Run it again after every change.
#
#     deploy/to_pi.sh pi@raspberrypi.local
#
# The Pi's settings.toml, secrets.toml and .env are replaced by the ones on the
# Mac, so change them on the Mac. Alarms and photos on the Pi are left alone.
set -euo pipefail

if [ $# -ne 1 ]; then
    echo "usage: deploy/to_pi.sh user@address-of-the-pi" >&2
    exit 2
fi
pi=$1
cd "$(dirname "$0")/.."

pictures=data/d-fire/data/test/images  # a few test pictures, to check the model on the Pi
files=(
    pyproject.toml uv.lock .python-version README.md settings.toml secrets.toml src deploy
    runs/yolo26n_dfire_int8/weights/best_int8.tflite
    "$pictures/AoF07722.jpg" "$pictures/AoF07776.jpg" "$pictures/AoF07830.jpg" "$pictures/AoF06723.jpg"
)
for file in "${files[@]}"; do
    [ -e "$file" ] || { echo "$file is missing on this computer" >&2; exit 1; }
done

if [ -e .env ]; then
    files+=(.env)  # the GPIO pins. Without it, the siren and the water only pretend
fi

echo "Copying to $pi:fire-hazard"
# The two settings for tar leave out what only a Mac understands.
COPYFILE_DISABLE=1 tar --no-xattrs --exclude=__pycache__ --exclude=.DS_Store -czf - "${files[@]}" |
    ssh "$pi" "mkdir -p fire-hazard && tar -xzf - -C fire-hazard && bash fire-hazard/deploy/install.sh"

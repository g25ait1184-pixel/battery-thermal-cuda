#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
python3 -m pip install -r desktop_gui/requirements-gui.txt
python3 desktop_gui/app.py

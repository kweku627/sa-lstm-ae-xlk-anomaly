#!/usr/bin/env bash
set -euo pipefail

python -m venv .venv

if [ -f ".venv/Scripts/activate" ]; then
  . ".venv/Scripts/activate"
else
  . ".venv/bin/activate"
fi

python -m pip install --upgrade pip
pip install -r requirements.txt

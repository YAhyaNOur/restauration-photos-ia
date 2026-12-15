#!/usr/bin/env bash
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name person2-srgan --display-name "Python (Person2 SRGAN)"
echo "Environment ready. Launch Jupyter with: jupyter notebook notebooks/00_Results_and_Monitoring_Explorer.ipynb"

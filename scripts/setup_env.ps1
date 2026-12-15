# Setup virtual environment to read notebooks, inspect Run 2 results, and run tests
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name person2-srgan --display-name "Python (Person2 SRGAN)"
Write-Host "Environment ready. Launch Jupyter with: jupyter notebook notebooks/00_Results_and_Monitoring_Explorer.ipynb"

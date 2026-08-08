# Running the MLflow Forecasting Pipeline — Beginner Walkthrough

A step-by-step guide to setting up and running this project from scratch,
including a virtual environment and the MLflow UI.

## Background

**Why use a virtual environment (venv)?**
A venv is an isolated folder containing its own copy of Python and its
own installed packages, separate from your system-wide Python. Without
one, `pip install` affects your whole machine — which means different
projects can silently conflict (Project A needs `pandas 1.5`, Project B
needs `pandas 2.0`), and cleanup means untangling a shared mess instead
of just deleting a folder. It's also the standard, expected practice.

**What does `pip install -r requirements.txt` do?**
The `-r` flag stands for **"requirements file"** (not "recursive"). It
tells pip: "don't install one named package — read this text file and
install every package listed inside it." `requirements.txt` is just a
plain list:

```
mlflow>=2.14
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
matplotlib>=3.7
```

Without `-r` you'd have to type `pip install mlflow pandas numpy scikit-learn matplotlib` by hand.

---

## Steps

### 1. Unzip the project
Extract `mlflow-forecasting-pipeline.zip` somewhere sensible (e.g. `Documents` or a `projects` folder). Open a terminal (Terminal on Mac, PowerShell/Command Prompt on Windows) and navigate into it:

```bash
cd path/to/mlflow-forecasting-pipeline
```

### 2. Create the virtual environment
```bash
python3 -m venv .venv      # Mac/Linux
python -m venv .venv       # Windows
```
This creates a hidden `.venv` folder containing an isolated Python install. Nothing visible happens yet — it's created, not activated.

### 3. Activate the virtual environment
```bash
source .venv/bin/activate           # Mac/Linux
.venv\Scripts\Activate.ps1          # Windows (PowerShell)
```
Your terminal prompt should now show `(.venv)` at the start of the line — confirmation it worked. Every `pip install` from here on only affects this folder.

### 4. Install the dependencies
```bash
pip install -r requirements.txt
```
Installs MLflow, pandas, scikit-learn, numpy and matplotlib into `.venv`. May take a minute or two the first time.

### 5. Train a model
```bash
python src/train.py --n-estimators 200 --max-depth 6
```
Generates the synthetic dataset, trains a model, and logs everything to MLflow. Output ends with a Run ID, MAE, and RMSE. A new `mlruns/` folder appears — that's MLflow's local tracking store.

### 6. Try a second run to compare
```bash
python src/train.py --n-estimators 400 --max-depth 8
```
Creates a second, separate run so there's something to compare in the MLflow UI — one run alone doesn't show off the tracking feature.

### 7. Open the MLflow UI
```bash
mlflow ui --port 5000
```
Then open **http://localhost:5000** in your browser. Both runs are listed side by side with their parameters and metrics — click into one to see the logged model artifact and feature-importance file. Leave this terminal running while you browse; open a new tab for further commands.

### 8. When you're done
- Stop the MLflow UI with `Ctrl+C` in its terminal.
- Leave the virtual environment with:
  ```bash
  deactivate
  ```
- Next time, you only need to repeat step 3 (activate) — no need to recreate or reinstall anything unless you delete `.venv`.

---

## Troubleshooting

If `python3` or `pip` come back as "command not found," Python likely isn't installed or isn't on your system PATH — worth sorting that out before continuing.

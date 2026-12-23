# Crop Disease Prediction

A Streamlit interface for estimating crop disease risk from location, crop, growth, irrigation, and weather inputs. The notebook contains the project analysis.

## Required data and model

The app expects these files in the repository root. They are not included in this repository.

- `Crop_Disease_Prediction.pkl` — the trained classifier
- `global_crop_disease_risk_prediction_2026_2100.csv` — the dataset used to populate input choices and align encoded features

Obtain the matching files from the original training workspace before running the app. The model and dataset must use the same feature encoding.

## Local setup

Create a virtual environment and install the dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.

```bash
streamlit run app.py
```

Choose the location and crop details, adjust the weather values, and select **Predict Disease** to view the estimated risk.

## Project files

- `Crop_Disease_Prediction.ipynb` contains the analysis.
- `app.py` provides the Streamlit interface.
- `Implementation.png` shows the implementation.

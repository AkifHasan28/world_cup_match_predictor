# FIFA World Cup 2026 Match Outcome Predictor

This is a portfolio project that predicts international football match outcomes using historical match data and machine learning.

The first working version uses a small sample dataset so the app can run locally right away.

## Goal

The goal is to predict the probability of:

- Team A winning
- A draw
- Team B winning

## Current Features

- Sample international match dataset in `data/sample_matches.csv`
- Simple feature engineering from team performance stats
- Logistic regression baseline model
- Streamlit dashboard with Team A and Team B dropdowns
- Probability chart and beginner-friendly prediction explanation

## Tech Stack

- Python
- pandas
- numpy
- scikit-learn
- Streamlit
- Plotly

## Project Structure

```text
app/
  main.py                 Streamlit dashboard
data/
  sample_matches.csv      Small starter dataset
src/
  data_loader.py          Dataset loading helpers
  features.py             Feature engineering helpers
  model.py                Model training and prediction helpers
```

## Run Locally

1. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

On macOS/Linux, use:

```bash
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the Streamlit app:

```bash
streamlit run app/main.py
```

If your terminal says `streamlit` is not recognized, use:

```bash
python -m streamlit run app/main.py
```

## How It Works

The app loads match results, calculates simple team statistics, trains a logistic regression model, and predicts three probabilities:

- Team A win
- Draw
- Team B win

The current dataset is intentionally small and is only meant to make the first version runnable. A future version can replace `data/sample_matches.csv` with real historical international match data.

# 🏏 IPL Match Analysis: EDA + Win Prediction

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-green)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-yellow?logo=jupyter)

A complete data analysis project exploring **720 IPL matches (2012–2023)** using Python — covering exploratory data analysis (EDA), visualizations, and a machine learning model to predict match outcomes.

---

## 📌 Objectives

- Identify the most successful IPL teams and seasonal trends
- Analyze whether toss outcomes meaningfully influence match results
- Understand win margin distributions (by runs vs by wickets)
- Build a **Random Forest classifier** to predict match winners

---

## 🗂️ Project Structure

```
ipl-match-analysis/
├── ipl_matches.csv          # Dataset (720 matches, 2012–2023)
├── IPL_Analysis.ipynb       # Main Jupyter notebook (EDA + ML)
├── ipl_analysis.py          # Equivalent Python script
└── README.md
```

---

## 📊 Key Findings

| # | Insight |
|---|---------|
| 1 | **Mumbai Indians** and **Chennai Super Kings** are among the strongest teams across seasons |
| 2 | Toss winners are close to a coin flip in match outcomes; the estimated advantage is small |
| 3 | Teams heavily prefer to **field first** after winning the toss |
| 4 | Run-margin wins are concentrated in moderate bands, while wicket wins cluster in mid-to-high wicket counts |
| 5 | Under a stricter **time-based evaluation**, the model remains above naive baselines |

---

## 🤖 Machine Learning

- **Model:** Random Forest Classifier (pipeline with OneHotEncoder)
- **Features:** Team 1, Team 2, Venue, Toss Decision, Toss Winner
- **Primary Evaluation Split:** Time-based split (train: 2012–2021, test: 2022–2023)
- **Validation Add-on:** Repeated random split sanity check (10 seeds)
- **Baselines:** Most-frequent and stratified DummyClassifier comparisons

---

## ✅ Results Snapshot

From the latest script run:

- **Random Forest accuracy:** `0.542`
- **Balanced accuracy:** `0.518`
- **Baseline (most_frequent):** `0.133`
- **Baseline (stratified):** `0.183`
- **Repeated random-split sanity check:** mean `0.526`, std `0.028`

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| `pandas` | Data loading, cleaning, feature engineering |
| `numpy` | Numerical operations |
| `matplotlib` / `seaborn` | Visualizations |
| `scikit-learn` | ML model, train/test split, evaluation |
| `Jupyter Notebook` | Interactive analysis environment |

---

## 🚀 Getting Started

```bash
git clone https://github.com/YOUR_USERNAME/ipl-match-analysis.git
cd ipl-match-analysis
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run script (saves plots to ./plots)
python ipl_analysis.py

# Open notebook in VS Code and select the .venv kernel
```

---

## 📈 Future Improvements

- Integrate ball-by-ball delivery data for richer features
- Add player-level statistics and player availability signals
- Evaluate rolling-window validation by season
- Compare against gradient boosting models (XGBoost, LightGBM, CatBoost)

---

*Built as part of data analysis skill development | Srijan Kanwal*

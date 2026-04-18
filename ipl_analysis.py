"""
IPL Match Analysis: EDA + Win Prediction
Author: Srijan Kanwal
Dataset: IPL Matches 2012–2023
"""

# ── 0. Imports ────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.dummy import DummyClassifier
import warnings, os
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'ipl_matches.csv')
PLOTS_DIR = os.path.join(BASE_DIR, 'plots')
os.makedirs(PLOTS_DIR, exist_ok=True)

PALETTE = sns.color_palette("Set2")
sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({'figure.dpi': 130, 'axes.titlesize': 13,
                     'axes.labelsize': 11, 'figure.figsize': (9, 5)})

# ── 1. Load & Inspect ─────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print(df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nUnique teams in winner column:", df['winner'].nunique())
print("Season range:", int(df['season'].min()), "to", int(df['season'].max()))
print("Duplicate rows:", df.duplicated().sum())
print("\nSample:\n", df.head())

# ── 2. Cleaning & Feature Engineering ────────────────────────────────────────
# Toss advantage flag: did the toss winner also win the match?
df['toss_match_win'] = (df['toss_winner'] == df['winner']).astype(int)

# Win method: runs (batting first) or wickets (chasing)
df['win_method'] = np.where(df['win_by_runs'] > 0, 'by runs', 'by wickets')

# Team1 win proxy (not true home advantage)
df['team1_win'] = (df['winner'] == df['team1']).astype(int)

print("\nFeature sample:\n", df[['toss_match_win', 'win_method', 'team1_win']].head())

# 95% confidence interval for toss-win effect
p = df['toss_match_win'].mean()
n = len(df)
se = np.sqrt(p * (1 - p) / n)
ci_low = p - 1.96 * se
ci_high = p + 1.96 * se
print(f"\nToss win effect 95% CI: [{ci_low:.2%}, {ci_high:.2%}]")

# ── 3. EDA ────────────────────────────────────────────────────────────────────

# 3a. Most successful teams (total wins)
wins = df['winner'].value_counts()
fig, ax = plt.subplots()
wins.plot(kind='bar', ax=ax, color=sns.color_palette("Set2", len(wins)), edgecolor='white')
ax.set_title('Total Wins by Team (2012–2023)')
ax.set_xlabel('Team'); ax.set_ylabel('Wins')
ax.set_xticklabels(wins.index, rotation=30, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '01_wins_by_team.png'))
plt.close()
print("✓ Plot 1 saved")

# 3b. Wins per season (top 3 teams)
top3 = wins.head(3).index.tolist()
season_wins = (df[df['winner'].isin(top3)]
               .groupby(['season','winner'])
               .size().reset_index(name='wins'))
fig, ax = plt.subplots()
for team in top3:
    d = season_wins[season_wins['winner']==team]
    ax.plot(d['season'], d['wins'], marker='o', label=team, linewidth=2)
ax.set_title('Season-wise Wins – Top 3 Teams')
ax.set_xlabel('Season'); ax.set_ylabel('Wins')
ax.legend(fontsize=9); ax.xaxis.set_major_locator(mticker.MultipleLocator(1))
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '02_season_wins_top3.png'))
plt.close()
print("✓ Plot 2 saved")

# 3c. Does winning the toss help?
toss_pct = df['toss_match_win'].mean() * 100
labels = [f'Toss winner\nalso won\n({toss_pct:.1f}%)',
          f'Toss winner\nlost\n({100-toss_pct:.1f}%)']
fig, ax = plt.subplots(figsize=(6,6))
ax.pie([toss_pct, 100-toss_pct], labels=labels,
       colors=[PALETTE[0], PALETTE[3]], autopct='%1.1f%%',
       startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2))
ax.set_title('Toss Win → Match Win?')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '03_toss_advantage.png'))
plt.close()
print("✓ Plot 3 saved")

# 3d. Toss decision distribution
td = df['toss_decision'].value_counts()
fig, ax = plt.subplots(figsize=(6,5))
ax.bar(td.index, td.values, color=[PALETTE[1], PALETTE[4]], edgecolor='white', width=0.5)
ax.set_title('Toss Decision: Bat vs Field')
ax.set_ylabel('Count')
for i, v in enumerate(td.values):
    ax.text(i, v+3, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '04_toss_decision.png'))
plt.close()
print("✓ Plot 4 saved")

# 3e. Win margin distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
runs_wins = df[df['win_by_runs'] > 0]['win_by_runs']
wkt_wins  = df[df['win_by_wickets'] > 0]['win_by_wickets']
axes[0].hist(runs_wins, bins=20, color=PALETTE[0], edgecolor='white')
axes[0].set_title('Win Margin Distribution (by Runs)')
axes[0].set_xlabel('Runs'); axes[0].set_ylabel('Frequency')
axes[1].hist(wkt_wins, bins=9, color=PALETTE[2], edgecolor='white')
axes[1].set_title('Win Margin Distribution (by Wickets)')
axes[1].set_xlabel('Wickets'); axes[1].set_ylabel('Frequency')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '05_win_margins.png'))
plt.close()
print("✓ Plot 5 saved")

# 3f. Head-to-head heatmap (top 6 teams)
top6 = wins.head(6).index.tolist()
h2h = pd.DataFrame(0, index=top6, columns=top6)
for _, row in df.iterrows():
    t1, t2, w = row['team1'], row['team2'], row['winner']
    if t1 in top6 and t2 in top6 and w in top6:
        loser = t2 if w == t1 else t1
        h2h.loc[w, loser] += 1

for team in top6:
    h2h.loc[team, team] = 0

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(h2h, annot=True, fmt='d', cmap='YlOrRd', ax=ax,
            linewidths=0.5, cbar_kws={'label': 'Wins'})
ax.set_title('Head-to-Head Wins (Top 6 Teams)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '06_h2h_heatmap.png'))
plt.close()
print("✓ Plot 6 saved")

# ── 4. Machine Learning: Predict Match Winner ─────────────────────────────────
print("\n── ML: Match Winner Prediction ──")

feature_cols = ['team1', 'team2', 'venue', 'toss_decision', 'toss_winner']
target_col = 'winner'

ml_df = df[feature_cols + [target_col, 'season']].copy()

# Time-based split for realistic evaluation
train_df = ml_df[ml_df['season'] <= 2021].copy()
test_df = ml_df[ml_df['season'] >= 2022].copy()

X_train = train_df[feature_cols]
y_train = train_df[target_col]
X_test = test_df[feature_cols]
y_test = test_df[target_col]

print(f"Train seasons: {train_df['season'].min()}-{train_df['season'].max()} | samples: {len(train_df)}")
print(f"Test seasons:  {test_df['season'].min()}-{test_df['season'].max()} | samples: {len(test_df)}")

preprocessor = ColumnTransformer(
    transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), feature_cols)]
)

model = Pipeline(steps=[
    ('prep', preprocessor),
    ('rf', RandomForestClassifier(
        n_estimators=400,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced_subsample',
    )),
])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
bal_acc = balanced_accuracy_score(y_test, y_pred)
print(f"\nRandom Forest accuracy: {acc:.3f}")
print(f"Random Forest balanced accuracy: {bal_acc:.3f}")

baseline_mf = DummyClassifier(strategy='most_frequent')
baseline_mf.fit(X_train, y_train)
y_pred_mf = baseline_mf.predict(X_test)
acc_mf = accuracy_score(y_test, y_pred_mf)

baseline_str = DummyClassifier(strategy='stratified', random_state=42)
baseline_str.fit(X_train, y_train)
y_pred_str = baseline_str.predict(X_test)
acc_str = accuracy_score(y_test, y_pred_str)

print(f"Baseline most_frequent accuracy: {acc_mf:.3f}")
print(f"Baseline stratified accuracy: {acc_str:.3f}")

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 4a. Feature importance
ohe = model.named_steps['prep'].named_transformers_['cat']
onehot_names = ohe.get_feature_names_out(feature_cols)
rf_importances = model.named_steps['rf'].feature_importances_

fi = pd.Series(rf_importances, index=onehot_names)
importances = fi.groupby(lambda x: x.split('_', 1)[0]).sum().sort_values()

fig, ax = plt.subplots(figsize=(7, 4))
importances.plot(kind='barh', ax=ax, color=PALETTE[1], edgecolor='white')
ax.set_title('Feature Importance by Feature Group')
ax.set_xlabel('Importance Score')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '07_feature_importance.png'))
plt.close()
print("✓ Plot 7 saved")

# 4b. Confusion matrix (Top 4 + Other)
top4 = y_train.value_counts().head(4).index.tolist()

def to_top4_or_other(label):
    return label if label in top4 else 'Other'

y_test_top = y_test.map(to_top4_or_other)
y_pred_top = pd.Series(y_pred, index=y_test.index).map(to_top4_or_other)

labels = top4 + ['Other']
cm = confusion_matrix(y_test_top, y_pred_top, labels=labels)

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=labels, yticklabels=labels)
ax.set_title('Confusion Matrix (Top 4 + Other)')
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_xticklabels(labels, rotation=25, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '08_confusion_matrix.png'))
plt.close()
print("✓ Plot 8 saved")

print(f"\n✅ All plots saved to {PLOTS_DIR}")
print(f"✅ Model accuracy: {acc:.3f}")

# 4c. Quick repeated random-split sanity check
accs = []
for seed in range(10):
    X_tr, X_te, y_tr, y_te = train_test_split(
        df[feature_cols],
        df[target_col],
        test_size=0.2,
        random_state=seed,
        stratify=df[target_col],
    )

    m = Pipeline(steps=[
        ('prep', ColumnTransformer([
            ('cat', OneHotEncoder(handle_unknown='ignore'), feature_cols)
        ])),
        ('rf', RandomForestClassifier(n_estimators=300, max_depth=12, random_state=seed)),
    ])

    m.fit(X_tr, y_tr)
    pred = m.predict(X_te)
    accs.append(accuracy_score(y_te, pred))

print(f"Repeated random-split accuracy mean: {np.mean(accs):.3f}")
print(f"Repeated random-split accuracy std:  {np.std(accs):.3f}")

"""
=============================================================================
 Student Dropout Prediction — Training Pipeline (New Simplified Features)
=============================================================================
Features:
  current_gpa, previous_grade, attendance_rate,
  family_education (0/1), single_parent (0/1),
  financial_status (0=Bad/1=Moderate/2=Good),
  age_at_enrollment, gender (0=Female/1=Male),
  discipline_level (0=Bad/1=Moderate/2=Good)
Target: Dropout / Graduate
"""
import os, warnings, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score,
                             classification_report, roc_curve)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

MODEL_DIR    = "models"
PLOTS_DIR    = "static/plots"
RANDOM_STATE = 42
TEST_SIZE    = 0.2
CV_FOLDS     = 5

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

print("=" * 70)
print("   STUDENT DROPOUT PREDICTION — New Feature Set Training")
print("=" * 70)

# ── 1. GENERATE + LOAD DATA ──────────────────────────────────────────────────
print("\n[Step 1] Generating dataset…")
import subprocess, sys
subprocess.run([sys.executable, "create_new_dataset.py"], check=True)

df = pd.read_csv("new_dataset.csv")
df.columns = df.columns.str.strip()
print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"  Target distribution:\n{df['Target'].value_counts().to_string()}")

# ── 2. EDA PLOTS ─────────────────────────────────────────────────────────────
print("\n[Step 2] EDA plots…")
palette = {"Dropout": "#e74c3c", "Graduate": "#2ecc71"}

plt.figure(figsize=(8, 5))
ax = sns.countplot(data=df, x="Target", order=["Dropout", "Graduate"], palette=palette)
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}',
                (p.get_x() + p.get_width() / 2., p.get_height()),
                ha='center', va='bottom', fontsize=13, fontweight='bold')
plt.title("Class Distribution", fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/class_distribution.png", dpi=150, bbox_inches='tight')
plt.close()

corr  = df.select_dtypes(include=[np.number]).corr()
plt.figure(figsize=(12, 9))
sns.heatmap(corr, cmap='RdYlGn', center=0, annot=True, fmt=".2f",
            linewidths=0.5, vmin=-1, vmax=1, annot_kws={"size": 10})
plt.title("Correlation Heatmap", fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/correlation_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ EDA plots saved.")

# ── 3. PREPROCESSING ─────────────────────────────────────────────────────────
print("\n[Step 3] Preprocessing…")
le = LabelEncoder()
df['Target_Encoded'] = le.fit_transform(df['Target'])
class_names = list(le.classes_)
print(f"  Classes: {class_names}")

feature_names = [
    "current_gpa", "previous_grade", "attendance_rate",
    "family_education", "single_parent", "financial_status",
    "age_at_enrollment", "gender", "discipline_level"
]

X = df[feature_names]
y = df['Target_Encoded']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

counts = np.bincount(y_train)
ratio  = counts.max() / counts.min()
print(f"  Class ratio: {ratio:.2f}")

if ratio > 1.2:
    print("  Applying SMOTE…")
    X_train, y_train = SMOTE(random_state=RANDOM_STATE).fit_resample(X_train, y_train)
    print(f"  After SMOTE: {np.bincount(y_train)}")

scaler      = StandardScaler()
X_train_sc  = scaler.fit_transform(X_train)
X_test_sc   = scaler.transform(X_test)
print("  ✓ Preprocessing complete.")

# ── 4. TRAIN MODELS ──────────────────────────────────────────────────────────
print("\n[Step 4] Training models…")

models_def = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE, class_weight='balanced'),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2,
        class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost": XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=-1)
}

results, trained = {}, {}
skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

for name, model in models_def.items():
    print(f"\n  Training {name}…")
    if name == "XGBoost":
        Xtr, Xval, ytr, yval = train_test_split(
            X_train_sc, y_train, test_size=0.1,
            random_state=RANDOM_STATE, stratify=y_train)
        model.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False)
    else:
        model.fit(X_train_sc, y_train)
    trained[name] = model

    yp   = model.predict(X_test_sc)
    ypr  = model.predict_proba(X_test_sc)
    acc  = accuracy_score(y_test, yp)
    prec = precision_score(y_test, yp, average='weighted', zero_division=0)
    rec  = recall_score(y_test, yp, average='weighted', zero_division=0)
    f1   = f1_score(y_test, yp, average='weighted', zero_division=0)
    try:    roc = roc_auc_score(y_test, ypr[:, 1])
    except: roc = None
    try:
        cv = cross_val_score(model, X_train_sc, y_train,
                             cv=skf, scoring='f1_weighted', n_jobs=-1)
        cv_mean, cv_std = cv.mean(), cv.std()
    except Exception:
        cv_mean, cv_std = np.nan, np.nan

    results[name] = dict(accuracy=acc, precision=prec, recall=rec, f1_score=f1,
                         roc_auc=roc, cv_mean=cv_mean, cv_std=cv_std,
                         y_pred=yp, y_proba=ypr)
    print(f"  ✓  Acc={acc:.4f}  F1={f1:.4f}  CV={cv_mean:.4f}±{cv_std:.4f}")

# ── 5. EVALUATION PLOTS ──────────────────────────────────────────────────────
print("\n[Step 5] Evaluation plots…")

mdf = pd.DataFrame({n: {k: v for k, v in m.items()
                         if k in ['accuracy', 'precision', 'recall', 'f1_score']}
                    for n, m in results.items()}).T
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(4); w = 0.25
colors = ['#3498db', '#e74c3c', '#2ecc71']
for i, (idx, row) in enumerate(mdf.iterrows()):
    ax.bar(x + i * w, row.values, w, label=idx, color=colors[i], alpha=0.85, edgecolor='white')
ax.set_xticks(x + w); ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1'])
ax.set_ylim(0, 1.15); ax.set_ylabel("Score")
ax.set_title("Model Comparison", fontsize=15, fontweight='bold')
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/model_comparison.png", dpi=150, bbox_inches='tight')
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax,
                linewidths=1, annot_kws={"size": 14, "weight": "bold"})
    ax.set_title(name, fontsize=13, fontweight='bold')
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.suptitle("Confusion Matrices", fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/confusion_matrices.png", dpi=150, bbox_inches='tight')
plt.close()

# ROC curves (binary)
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (name, res) in zip(axes, results.items()):
    # class index 0 = Dropout
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'][:, 0], pos_label=0)
    auc = roc_auc_score(y_test, res['y_proba'][:, 0])
    ax.plot(fpr, tpr, color='#e74c3c', lw=2, label=f'Dropout (AUC={auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_title(name, fontsize=13, fontweight='bold')
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.suptitle("ROC-AUC Curves", fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/roc_auc_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Evaluation plots saved.")

# ── 6. BEST MODEL ────────────────────────────────────────────────────────────
best_name  = max(results, key=lambda k: results[k]['f1_score'])
best_model = trained[best_name]
print(f"\n[Step 6] Best model: {best_name}  F1={results[best_name]['f1_score']:.4f}")
print(classification_report(y_test, results[best_name]['y_pred'], target_names=class_names))

# ── 7. FEATURE IMPORTANCE ────────────────────────────────────────────────────
print("[Step 7] Feature importance…")
rf  = trained["Random Forest"]
fi  = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
ci = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(fi)))[::-1]
bars = plt.barh(fi.index[::-1], fi.values[::-1], color=ci, edgecolor='white')
for bar, val in zip(bars, fi.values[::-1]):
    plt.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
             f'{val:.4f}', va='center', fontsize=9)
plt.xlabel("Importance")
plt.title("Feature Importance (Random Forest)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/feature_importance.png", dpi=150, bbox_inches='tight')
plt.close()

try:
    import shap
    explainer   = shap.TreeExplainer(rf)
    Xs          = pd.DataFrame(X_test_sc[:300], columns=feature_names)
    shap_values = explainer.shap_values(Xs)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values[0] if isinstance(shap_values, list) else shap_values,
                      Xs, plot_type="bar", show=False, max_display=9, color='#e74c3c')
    plt.title("SHAP — Dropout Class", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/shap_summary.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ SHAP saved.")
except Exception as e:
    print(f"  SHAP skipped: {e}")

# ── PERSIST ──────────────────────────────────────────────────────────────────
joblib.dump(best_model,    f"{MODEL_DIR}/best_model.pkl")
joblib.dump(scaler,        f"{MODEL_DIR}/scaler.pkl")
joblib.dump(le,            f"{MODEL_DIR}/label_encoder.pkl")
joblib.dump(rf,            f"{MODEL_DIR}/random_forest.pkl")
joblib.dump(feature_names, f"{MODEL_DIR}/feature_names.pkl")

summary = {n: {k: (float(v) if isinstance(v, (np.floating, float)) else v)
               for k, v in m.items()
               if k in ['accuracy', 'precision', 'recall', 'f1_score',
                        'roc_auc', 'cv_mean', 'cv_std']}
           for n, m in results.items()}
summary['best_model']         = best_name
summary['class_names']        = class_names
summary['top_features']       = fi.head(9).index.tolist()
summary['top_feature_scores'] = [float(v) for v in fi.head(9).values]

with open(f"{MODEL_DIR}/metrics.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n  ✓ All artifacts saved. Run: python app_new.py")

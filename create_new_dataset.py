"""
Creates new_dataset.csv with simplified, user-friendly features and balanced classes.
Features:
  - current_gpa          : 0.0 – 10.0
  - previous_grade       : 0.0 – 10.0
  - attendance_rate      : 0 – 100  (%)
  - family_education     : 0=No, 1=Yes
  - single_parent        : 0=No, 1=Yes
  - financial_status     : 0=Bad, 1=Moderate, 2=Good
  - age_at_enrollment    : integer age
  - gender               : 0=Female, 1=Male
  - discipline_level     : 0=Bad, 1=Moderate, 2=Good
  Target: Dropout / Graduate
"""
import numpy as np
import pandas as pd

np.random.seed(42)

def make_students(n, dropout=True):
    """Generate n students with profile biased toward dropout or graduation."""
    records = []
    for _ in range(n):
        if dropout:
            # Dropout profile: low GPA, low attendance, weaker background
            gender            = np.random.randint(0, 2)
            age               = int(np.clip(np.random.normal(22, 5), 17, 50))
            family_education  = np.random.choice([0, 1], p=[0.55, 0.45])
            single_parent     = np.random.choice([0, 1], p=[0.45, 0.55])
            financial_status  = np.random.choice([0, 1, 2], p=[0.50, 0.35, 0.15])
            discipline_level  = np.random.choice([0, 1, 2], p=[0.50, 0.35, 0.15])
            previous_grade    = round(max(0, min(10, np.random.normal(4.5, 1.8))), 1)
            current_gpa       = round(max(0, min(10, np.random.normal(3.5, 1.5))), 1)
            attendance_rate   = round(max(0, min(100, np.random.normal(52, 18))), 1)
        else:
            # Graduate profile: higher GPA, good attendance
            gender            = np.random.randint(0, 2)
            age               = int(np.clip(np.random.normal(20, 3), 17, 50))
            family_education  = np.random.choice([0, 1], p=[0.30, 0.70])
            single_parent     = np.random.choice([0, 1], p=[0.80, 0.20])
            financial_status  = np.random.choice([0, 1, 2], p=[0.10, 0.35, 0.55])
            discipline_level  = np.random.choice([0, 1, 2], p=[0.10, 0.35, 0.55])
            previous_grade    = round(max(0, min(10, np.random.normal(7.2, 1.5))), 1)
            current_gpa       = round(max(0, min(10, np.random.normal(7.5, 1.2))), 1)
            attendance_rate   = round(max(0, min(100, np.random.normal(82, 12))), 1)

        records.append({
            "current_gpa":       current_gpa,
            "previous_grade":    previous_grade,
            "attendance_rate":   attendance_rate,
            "family_education":  family_education,
            "single_parent":     single_parent,
            "financial_status":  financial_status,
            "age_at_enrollment": age,
            "gender":            gender,
            "discipline_level":  discipline_level,
            "Target":            "Dropout" if dropout else "Graduate"
        })
    return records

dropout_records  = make_students(2500, dropout=True)
graduate_records = make_students(2500, dropout=False)

df = pd.DataFrame(dropout_records + graduate_records).sample(frac=1, random_state=42).reset_index(drop=True)

print("Target distribution:")
print(df["Target"].value_counts().to_string())
print(f"\nSaved new_dataset.csv  ({df.shape[0]} rows × {df.shape[1]} cols)")
print("\nSample rows:")
print(df.head(10).to_string())
print("\nValue ranges:")
for c in ["current_gpa","previous_grade","attendance_rate","age_at_enrollment"]:
    print(f"  {c}: {df[c].min()} – {df[c].max()}")

df.to_csv("new_dataset.csv", index=False)

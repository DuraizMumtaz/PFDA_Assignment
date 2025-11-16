import pandas as pd
import numpy as np
from scipy import stats

# Load raw for comparisons
df_raw = pd.read_excel('data/Career data_PDA_4053.xlsx')

# Load working df
df = pd.read_excel('data/Career data_PDA_4053.xlsx')

print("--- Raw Data Quick Check ---")
print("Shape:", df.shape)
print("Missings Total:", df.isnull().sum().sum())
print("Salary Type (Raw):", df['Salary'].dtype)

# 4.1: Fix Data Types
df['Salary'] = pd.to_numeric(df['Salary'], errors='coerce')
df['Career Change Interest'] = pd.to_numeric(
    df['Career Change Interest'], errors='coerce')
print("\nSalary Type (Fixed):", df['Salary'].dtype)

# 4.2: Handle Missing Values
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    mode_val = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
    df[col] = df[col].fillna(mode_val)

print("\nMissings Total (Post-Impute):", df.isnull().sum().sum())


# 4.3: Clip Outliers (IQR Method)
def clip_outliers(df, col):
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower, upper)
    return df


for col in numeric_cols:
    if col != 'Likely to Change Occupation':
        df = clip_outliers(df, col)

# Post-Checks: Stats & Improvements
print("\n--- Post-Preprocessing Results ---")
print("Shape:", df.shape)
print("\nData Types (Key Changes):\n",
      df.dtypes[['Salary', 'Career Change Interest']])
print("\nBasic Stats (Post):\n", df.describe())

# Statistical Test: Skewness
print("\nSkewness Improvements (Key Columns):")
for col in ['Salary', 'Age']:
    raw_series = pd.to_numeric(df_raw[col], errors='coerce').dropna()
    raw_skew = stats.skew(raw_series)
    post_skew = stats.skew(df[col].dropna())
    print(f"{col} - Raw Skew: {raw_skew:.2f}, Post Skew: {post_skew:.2f}")

corr_target = df[numeric_cols].corr(
)['Likely to Change Occupation'].sort_values(ascending=False)
print("\nCorrelations with Target (Top Positive, Post-Clean):\n", corr_target.head())

df.to_csv('data/cleaned_career_data_PDA_4053.csv', index=False)
print("\nCleaned data saved to 'data/cleaned_career_data_PDA_4053.csv'")

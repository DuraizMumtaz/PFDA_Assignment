import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Load cleaned data
df = pd.read_csv('data/cleaned_career_data_PDA_4053.csv')

print("=== EDA Overview ===")
print("Shape:", df.shape)
print("\nTarget Mean (Likelihood %):",
      df['Likely to Change Occupation'].mean())

# 5.1: Correlation Matrix & Heatmap
numeric_cols = df.select_dtypes(include=[np.number]).columns
corr = df[numeric_cols].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Correlation Heatmap (Post-Cleaning)')
plt.tight_layout()
plt.savefig('visuals/corr_heatmap.png')
plt.show()

# Key: Print top corrs with target
print("\nTop Correlations with Target:")
print(corr['Likely to Change Occupation'].sort_values(
    ascending=False).head(6))

# 5.2: Grouped Analysis
field_likelihood = df.groupby('Field of Study')[
    'Likely to Change Occupation'].mean().sort_values(ascending=False)
print("\nLikelihood by Field of Study (%):\n", field_likelihood * 100)

plt.figure(figsize=(10, 6))
field_likelihood.plot(kind='bar')
plt.title('Career Change Likelihood by Field of Study')
plt.ylabel('Mean Likelihood (%)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('visuals/field_bar.png')
plt.show()

# By Education Level
edu_likelihood = df.groupby('Education Level')[
    'Likely to Change Occupation'].mean().sort_values(ascending=False)
print("\nLikelihood by Education Level (%):\n", edu_likelihood * 100)

# 5.3: Distribution Visual (e.g., Age Histogram)
plt.figure(figsize=(8, 5))
sns.histplot(df['Age'], bins=20, kde=True)
plt.title('Age Distribution (Post-Cleaning)')
plt.savefig('visuals/age_hist.png')
plt.show()

print("\nEDA Complete.")

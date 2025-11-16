import pandas as pd

df = pd.read_excel('data/Career data_PDA_4053.xlsx')

print("---Dataset Shape---")
print(df.shape)

print("\n---Column Names---")
print(df.columns.tolist())

print("\n---First 5 rows---")
print(df.head())

print("\n--- Data Types---")
print(df.dtypes)

print("\n--- Missing Values In Each Column---")
print(df.isnull().sum())

print("\n--- Basic Stats")  # Only Numeric Columns
print(df.describe())

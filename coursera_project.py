# Insurance Cost Analysis Project
# This script performs data analysis and machine learning on medical insurance data
# to predict insurance charges based on various patient attributes

# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
import requests


# TASK 1: DATA LOADING
'''
def download(url, filename):
    response = requests.get(url)
    if response.status_code == 200:
        with open(filename, "wb") as f:
            f.write(response.content)
        print(f"✓ Successfully downloaded {filename}")
    else:
        print(f"✗ Failed to download. Status code: {response.status_code}")

# Download the insurance dataset from IBM Cloud
filepath = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-DA0101EN-Coursera/medical_insurance_dataset.csv'
file_name = "insurance.csv"

print("=" * 80)
print("DOWNLOADING DATASET")
print("=" * 80)
download(filepath, file_name)
'''
file_name = "insurance.csv"

# Load the dataset into a pandas DataFrame
# index_col=0 handles the unnamed index column from the CSV
df = pd.read_csv(file_name, index_col=0)
print(f"\n📊 Dataset loaded successfully!")
print(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Columns: {list(df.columns)}")
print(f"\n📊 Row counts per column:\n{df.count()}\n")

# TASK 2: DATA WRANGLING

print("=" * 80)
print("DATA WRANGLING")
print("=" * 80)

# The CSV already has proper headers, so we just verify them
print(f"✓ Dataset columns verified: {list(df.columns)}")

# Replace missing values (represented as '?') with NaN
df.replace('?', np.nan, inplace=True)
print(f"✓ Replaced '?' with NaN for missing values")

# Display initial dataset information
print(f"\n📋 Initial Dataset Info (before cleaning):")
print(df.info())

# Handle missing values in 'smoker' column (categorical)
# Replace NaN with the most frequent value (mode)
is_smoker = df['smoker'].value_counts().idxmax()
df["smoker"].replace(np.nan, is_smoker, inplace=True)
print(f"\n✓ Filled missing 'smoker' values with mode: {is_smoker}")

# Handle missing values in 'age' column (continuous)
# Replace NaN with the mean age
mean_age = df['age'].astype('float').mean(axis=0)
df["age"].replace(np.nan, mean_age, inplace=True)
print(f"✓ Filled missing 'age' values with mean: {mean_age:.2f}")

# Convert data types to appropriate formats
df[["age", "smoker"]] = df[["age", "smoker"]].astype("int")
print(f"✓ Converted 'age' and 'smoker' to integer type")

# Display cleaned dataset information
print(f"\n📋 Cleaned Dataset Info (after cleaning):")
print(df.info())

# Round charges to 2 decimal places for currency formatting
df[["charges"]] = np.round(df[["charges"]], 2)
print(f"\n✓ Rounded 'charges' to 2 decimal places")

# Display first few rows of cleaned data
print(f"\n📊 First 5 rows of cleaned dataset:")
print(df.head())

# TASK 3: EXPLORATORY DATA ANALYSIS (EDA)


print("\n" + "=" * 80)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 80)

# Create regression plot: charges vs BMI
# This shows the relationship between body mass index and insurance charges
print(f"\n📈 Creating regression plot: charges vs bmi")
sns.regplot(x="bmi", y="charges", data=df, line_kws={"color": "red"})
plt.ylim(0,)
plt.title("Insurance Charges vs BMI")
print(f"✓ Regression plot created")

# Create box plot: charges vs smoker status
# This visualizes how smoking status affects insurance charges
print(f"\n📦 Creating box plot: charges vs smoker")
sns.boxplot(x="smoker", y="charges", data=df)
plt.title("Insurance Charges by Smoker Status")
print(f"✓ Box plot created")

# Calculate and display correlation matrix
# This shows how strongly each feature correlates with charges
print(f"\n🔗 Correlation Matrix:")
correlation_matrix = df.corr()
print(correlation_matrix)
print(f"\n💡 Key Insight: 'smoker' has the highest correlation with 'charges': {correlation_matrix.loc['smoker', 'charges']:.4f}")

# TASK 4: MODEL DEVELOPMENT


print("\n" + "=" * 80)
print("MODEL DEVELOPMENT")
print("=" * 80)

# Model 1: Simple Linear Regression using only 'smoker' attribute
print(f"\n🤖 Model 1: Linear Regression (smoker only)")
X = df[['smoker']]
Y = df['charges']
lm = LinearRegression()
lm.fit(X, Y)
r2_smoker = lm.score(X, Y)
print(f"   R² Score: {r2_smoker:.4f}")
print(f"   → This model explains {r2_smoker*100:.2f}% of variance in charges")

# Model 2: Multiple Linear Regression using all attributes
print(f"\n🤖 Model 2: Linear Regression (all features)")
Z = df[["age", "gender", "bmi", "no_of_children", "smoker", "region"]]
lm.fit(Z, Y)
r2_all = lm.score(Z, Y)
print(f"   R² Score: {r2_all:.4f}")
print(f"   → This model explains {r2_all*100:.2f}% of variance in charges")
print(f"   → Improvement over Model 1: {(r2_all - r2_smoker)*100:.2f}%")

# Model 3: Pipeline with StandardScaler, PolynomialFeatures, and LinearRegression
# This creates polynomial features to capture non-linear relationships
print(f"\n🤖 Model 3: Polynomial Regression Pipeline")
print(f"   Pipeline steps: StandardScaler → PolynomialFeatures → LinearRegression")

# Create pipeline with preprocessing and modeling steps
Input = [
    ('scale', StandardScaler()),                           # Normalize features
    ('polynomial', PolynomialFeatures(include_bias=False)), # Create polynomial features
    ('model', LinearRegression())                          # Linear regression model
]
pipe = Pipeline(Input)

# Fit the pipeline
Z = Z.astype(float)
pipe.fit(Z, Y)
ypipe = pipe.predict(Z)
r2_pipeline = r2_score(Y, ypipe)
print(f"   R² Score: {r2_pipeline:.4f}")
print(f"   → This model explains {r2_pipeline*100:.2f}% of variance in charges")
print(f"   → Improvement over Model 2: {(r2_pipeline - r2_all)*100:.2f}%")

# TASK 5: MODEL REFINEMENT
print("\n" + "=" * 80)
print("MODEL REFINEMENT")
print("=" * 80)

# Split data into training (80%) and testing (20%) sets
print(f"\n📊 Splitting data: 80% training, 20% testing")
x_train, x_test, y_train, y_test = train_test_split(Z, Y, test_size=0.2, random_state=1)
print(f"   Training samples: {len(x_train)}")
print(f"   Testing samples: {len(x_test)}")

# Model 4: Ridge Regression (alpha=0.1)
# Ridge regression adds L2 regularization to prevent overfitting
print(f"\n🤖 Model 4: Ridge Regression (α=0.1)")
RidgeModel = Ridge(alpha=0.1)
RidgeModel.fit(x_train, y_train)
yhat = RidgeModel.predict(x_test)
r2_ridge = r2_score(y_test, yhat)
print(f"   R² Score on test set: {r2_ridge:.4f}")
print(f"   → Model explains {r2_ridge*100:.2f}% of variance in unseen data")

# Model 5: Ridge Regression with Polynomial Features (degree=2)
# Combines polynomial transformation with regularization for best performance
print(f"\n🤖 Model 5: Ridge Regression with Polynomial Features (degree=2)")
pr = PolynomialFeatures(degree=2)
x_train_pr = pr.fit_transform(x_train)
x_test_pr = pr.transform(x_test)
print(f"   Original features: {x_train.shape[1]}")
print(f"   Polynomial features: {x_train_pr.shape[1]}")

RidgeModel.fit(x_train_pr, y_train)
y_hat = RidgeModel.predict(x_test_pr)
r2_ridge_poly = r2_score(y_test, y_hat)
print(f"   R² Score on test set: {r2_ridge_poly:.4f}")
print(f"   → Model explains {r2_ridge_poly*100:.2f}% of variance in unseen data")
print(f"   → Improvement over Model 4: {(r2_ridge_poly - r2_ridge)*100:.2f}%")


# SUMMARY
print("\n" + "=" * 80)
print("MODEL PERFORMANCE SUMMARY")
print("=" * 80)
print(f"\n{'Model':<50} {'R² Score':>10}")
print("-" * 80)
print(f"{'1. Linear Regression (smoker only)':<50} {r2_smoker:>10.4f}")
print(f"{'2. Linear Regression (all features)':<50} {r2_all:>10.4f}")
print(f"{'3. Polynomial Regression Pipeline':<50} {r2_pipeline:>10.4f}")
print(f"{'4. Ridge Regression (α=0.1)':<50} {r2_ridge:>10.4f}")
print(f"{'5. Ridge + Polynomial Features (degree=2)':<50} {r2_ridge_poly:>10.4f}")
print("-" * 80)
print(f"\n🏆 Best Model: Ridge Regression with Polynomial Features")
print(f"   Final R² Score: {r2_ridge_poly:.4f}")
print(f"\n✅ Project completed successfully!")
print("=" * 80)

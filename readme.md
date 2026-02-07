# Insurance Cost Analysis Project

## 📊 Dataset Overview

**Dataset loaded successfully!**

- **Shape:** 2771 rows × 7 columns
- **Columns:** `age`, `gender`, `bmi`, `no_of_children`, `smoker`, `region`, `charges`

### Row Counts Per Column

| Column         | Count |
| -------------- | ----- |
| age            | 2771  |
| gender         | 2771  |
| bmi            | 2771  |
| no_of_children | 2771  |
| smoker         | 2771  |
| region         | 2771  |
| charges        | 2771  |

---

## 🔧 Data Wrangling

✓ Dataset columns verified: `age`, `gender`, `bmi`, `no_of_children`, `smoker`, `region`, `charges`

✓ Replaced `?` with NaN for missing values

### Initial Dataset Info (Before Cleaning)

**DataFrame Structure:**
- **Index:** 2771 entries (0 to 2770)
- **Total columns:** 7

| #   | Column         | Non-Null Count | Dtype   |
| --- | -------------- | -------------- | ------- |
| 0   | age            | 2767 non-null  | object  |
| 1   | gender         | 2771 non-null  | int64   |
| 2   | bmi            | 2771 non-null  | float64 |
| 3   | no_of_children | 2771 non-null  | int64   |
| 4   | smoker         | 2764 non-null  | object  |
| 5   | region         | 2771 non-null  | int64   |
| 6   | charges        | 2771 non-null  | float64 |

**Data types:** float64(2), int64(3), object(2)  
**Memory usage:** 173.2+ KB

### Data Cleaning Steps

✓ Filled missing `smoker` values with mode: **0**

✓ Filled missing `age` values with mean: **39.12**

✓ Converted `age` and `smoker` to integer type

### Cleaned Dataset Info (After Cleaning)

**DataFrame Structure:**
- **Index:** 2771 entries (0 to 2770)
- **Total columns:** 7

| #   | Column         | Non-Null Count | Dtype   |
| --- | -------------- | -------------- | ------- |
| 0   | age            | 2771 non-null  | int64   |
| 1   | gender         | 2771 non-null  | int64   |
| 2   | bmi            | 2771 non-null  | float64 |
| 3   | no_of_children | 2771 non-null  | int64   |
| 4   | smoker         | 2771 non-null  | int64   |
| 5   | region         | 2771 non-null  | int64   |
| 6   | charges        | 2771 non-null  | float64 |

**Data types:** float64(2), int64(5)  
**Memory usage:** 173.2 KB

✓ Rounded `charges` to 2 decimal places

### First 5 Rows of Cleaned Dataset

| Index | age | gender | bmi    | no_of_children | smoker | region | charges  |
| ----- | --- | ------ | ------ | -------------- | ------ | ------ | -------- |
| 0     | 18  | 2      | 33.770 | 1              | 0      | 4      | 1725.55  |
| 1     | 28  | 2      | 33.000 | 3              | 0      | 4      | 4449.46  |
| 2     | 33  | 2      | 22.705 | 0              | 0      | 1      | 21984.47 |
| 3     | 32  | 2      | 28.880 | 0              | 0      | 1      | 3866.86  |
| 4     | 31  | 1      | 25.740 | 0              | 0      | 4      | 3756.62  |

---

## 📈 Exploratory Data Analysis

### Visualizations Created

📈 **Regression plot:** charges vs bmi ✓

📦 **Box plot:** charges vs smoker ✓

### Correlation Matrix

|                    | age       | gender    | bmi       | no_of_children | smoker       | region    | charges      |
| ------------------ | --------- | --------- | --------- | -------------- | ------------ | --------- | ------------ |
| **age**            | 1.000000  | -0.026584 | 0.112859  | 0.037126       | -0.022290    | -0.006969 | 0.298892     |
| **gender**         | -0.026584 | 1.000000  | 0.042766  | 0.015693       | 0.083125     | 0.022360  | 0.062959     |
| **bmi**            | 0.112859  | 0.042766  | 1.000000  | -0.001642      | 0.011824     | 0.271200  | 0.199906     |
| **no_of_children** | 0.037126  | 0.015693  | -0.001642 | 1.000000       | 0.007016     | -0.025594 | 0.066551     |
| **smoker**         | -0.022290 | 0.083125  | 0.011824  | 0.007016       | 1.000000     | 0.053839  | **0.789141** |
| **region**         | -0.006969 | 0.022360  | 0.271200  | -0.025594      | 0.053839     | 1.000000  | 0.054018     |
| **charges**        | 0.298892  | 0.062959  | 0.199906  | 0.066551       | **0.789141** | 0.054018  | 1.000000     |

💡 **Key Insight:** `smoker` has the highest correlation with `charges`: **0.7891**

---

## 🤖 Model Development

### Model 1: Linear Regression (smoker only)

- **R² Score:** 0.6227
- → This model explains **62.27%** of variance in charges

### Model 2: Linear Regression (all features)

- **R² Score:** 0.7506
- → This model explains **75.06%** of variance in charges
- → Improvement over Model 1: **12.78%**

### Model 3: Polynomial Regression Pipeline

- **Pipeline steps:** StandardScaler → PolynomialFeatures → LinearRegression
- **R² Score:** 0.8454
- → This model explains **84.54%** of variance in charges
- → Improvement over Model 2: **9.48%**

---

## 🔬 Model Refinement

### Data Split

📊 **Splitting data:** 80% training, 20% testing

- **Training samples:** 2216
- **Testing samples:** 555

### Model 4: Ridge Regression (α=0.1)

- **R² Score on test set:** 0.7254
- → Model explains **72.54%** of variance in unseen data

### Model 5: Ridge Regression with Polynomial Features (degree=2)

- **Original features:** 6
- **Polynomial features:** 28
- **R² Score on test set:** 0.8208
- → Model explains **82.08%** of variance in unseen data
- → Improvement over Model 4: **9.54%**

---

## 📊 Model Performance Summary

| Model                                     | R² Score   |
| ----------------------------------------- | ---------- |
| 1. Linear Regression (smoker only)        | 0.6227     |
| 2. Linear Regression (all features)       | 0.7506     |
| 3. Polynomial Regression Pipeline         | 0.8454     |
| 4. Ridge Regression (α=0.1)               | 0.7254     |
| 5. Ridge + Polynomial Features (degree=2) | **0.8208** |

---

## 🏆 Best Model

**Ridge Regression with Polynomial Features**

- **Final R² Score:** 0.8208

✅ **Project completed successfully!**
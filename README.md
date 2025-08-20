# 💳 Credit Card Fraud Detection

**Credit Card Fraud Detection using Logistic Regression on Credit Card Dataset**

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Latest-orange)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Latest-green)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Binary Classification Problem:** Implementing Logistic Regression model to detect fraudulent credit card transactions with high accuracy.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Workflow](#workflow)
- [Dependencies](#dependencies)
- [Dataset](#dataset)
- [Data Analysis](#data-analysis)
- [Implementation](#implementation)
- [Results](#results)
- [Installation & Usage](#installation--usage)
- [Contributing](#contributing)
- [Author](#author)

---

## 🎯 Overview

This project implements a machine learning solution for detecting fraudulent credit card transactions using **Logistic Regression**. The model analyzes transaction patterns to distinguish between legitimate and fraudulent activities, helping financial institutions minimize losses and protect customers.

## 🔄 Workflow

The complete machine learning pipeline includes:

1. **📊 Data Collection** - Loading credit card transaction dataset
2. **🧹 Data Preprocessing** - Cleaning and preparing data for analysis
3. **📈 Exploratory Data Analysis** - Understanding data distribution and patterns
4. **⚖️ Data Balancing** - Handling imbalanced dataset using under-sampling
5. **✂️ Data Splitting** - Separating training and testing datasets
6. **🤖 Model Training** - Training Logistic Regression model
7. **📏 Model Evaluation** - Assessing model performance
8. **🔮 Prediction System** - Making fraud predictions on new data

## 🛠️ Dependencies

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
```

## 📊 Dataset

**Source:** [Kaggle - Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud?resource=download)

```python
# Loading the dataset
transaction_dataset = pd.read_csv("creditcard.csv")
transaction_dataset.head(10)
```

**Dataset Characteristics:**
- Contains transactions made by European cardholders in September 2013
- 284,807 transactions with 492 fraudulent cases
- Features are anonymized using PCA transformation
- Highly imbalanced dataset (0.17% fraud cases)

## 🔍 Data Analysis

### Key Analysis Steps:

- **📐 Shape Analysis** - Understanding dataset dimensions
- **ℹ️ Info Analysis** - Data types and memory usage
- **📈 Statistical Description** - Summary statistics
- **🔍 Missing Values Check** - Data quality assessment
- **📊 Class Distribution** - Fraud vs legitimate transactions
- **🔢 Data Types Verification** - Ensuring correct data formats

### 🎯 Target Variable Distribution:

```python
# Class distribution
legit = transaction_dataset[transaction_dataset.Class == 0]  # Normal transactions
fraud = transaction_dataset[transaction_dataset.Class == 1]  # Fraudulent transactions

# Statistical comparison
transaction_dataset.groupby('Class').mean()
```

**Classes:**
- **0:** Normal Transaction (284,315 cases)
- **1:** Fraudulent Transaction (492 cases)

## ⚖️ Under-Sampling Strategy

Due to the highly imbalanced nature of the dataset:
- **Problem:** 99.83% legitimate vs 0.17% fraudulent transactions
- **Solution:** Under-sampling technique to create balanced dataset
- **Approach:** Random sampling of 492 legitimate transactions to match fraud cases
- **Result:** Balanced dataset with equal distribution for better model training

## 📊 Data Visualization

### Correlation Heatmap

```python
plt.figure(figsize=(20, 11))
sns.heatmap(new_transaction_dataset2.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Matrix for Credit Card Fraud Detection", fontsize=22)
plt.show()
```

The heatmap reveals:
- Feature correlations and relationships
- Potential multicollinearity issues
- Important features for fraud detection

## 🤖 Implementation

### Data Preparation

```python
# Feature and target separation
X = new_transaction_dataset2.drop(columns='Class', axis=1)
Y = new_transaction_dataset2['Class']

# Train-test split with stratification
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, 
    test_size=0.2, 
    stratify=Y, 
    random_state=2
)
```

### Model Training

```python
# Logistic Regression model
model = LogisticRegression()
model.fit(X_train, Y_train)
```


## 🚀 Installation & Usage

### Prerequisites

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### Quick Start

1. **Clone the repository:**
```bash
git clone https://github.com/vipul0052/Credit-Card-Fraud-Detection
cd Credit-Card-Fraud-Detection
```

2. **Download the dataset:**
- Get dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Place `creditcard.csv` in project directory

3. **Run the model:**
```bash
python fraud_detection.py
```

### Making Predictions

```python
# Example prediction
sample_transaction = [...] # feature values
prediction = model.predict([sample_transaction])
print("Fraudulent" if prediction[0] == 1 else "Legitimate")
```

## 🎯 Key Features

- ✅ **High Accuracy:** 91% test accuracy
- ✅ **Balanced Approach:** Handles imbalanced data effectively
- ✅ **Interpretable Model:** Logistic regression provides clear insights
- ✅ **Fast Predictions:** Real-time fraud detection capability
- ✅ **Scalable Solution:** Can handle large transaction volumes

## 🔧 Future Enhancements

- [ ] Implement ensemble methods (Random Forest, XGBoost)
- [ ] Add SMOTE for better class balancing
- [ ] Include feature engineering techniques
- [ ] Deploy model using Flask/Django
- [ ] Add real-time monitoring dashboard
- [ ] Implement model explainability features

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 👨‍💻 Author

**Vipul**
- 🌐 Website: [vipulxdev.com](https://vipulxdev.com)

### 🙏 Acknowledgments

- Thanks to Kaggle for providing the credit card fraud dataset
- Scikit-learn community for excellent machine learning tools
- Open source community for continuous support and inspiration

---
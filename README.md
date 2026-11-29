# Visit With Us - Wellness Tourism Package Prediction (MLOps Project)

## Project Overview

Visit With Us is a travel company that wants to improve customer targeting for its newly introduced Wellness Tourism Package.

The objective of this project is to build an end-to-end Machine Learning and MLOps pipeline that predicts whether a customer is likely to purchase the Wellness Tourism Package before contacting them.

The project automates the complete ML lifecycle:

- Data validation
- Data preparation
- Feature processing
- Model training
- Hyperparameter tuning
- Model evaluation
- Model saving
- Application deployment

The final solution helps the marketing team identify potential customers, improve campaign efficiency, and increase customer acquisition.

---

# Business Problem

The company currently uses a manual approach to identify potential customers for travel packages.

This approach has challenges:

- Time-consuming customer identification process
- Inconsistent decision-making
- Higher chances of missing potential customers
- Difficulty in scaling marketing campaigns

To solve this problem, a machine learning-based prediction system is developed to identify customers who are more likely to purchase the Wellness Tourism Package.

---

# Project Objective

The objective is to build a classification model that predicts customer purchase behavior.

## Target Variable

**ProdTaken**

- 0 → Customer did not purchase the package
- 1 → Customer purchased the package

The trained model is deployed through a Streamlit application where users can enter customer details and receive predictions.

---

# Dataset Description

The dataset contains customer demographic information and customer interaction details.

## Customer Features

| Feature | Description |
|---|---|
| CustomerID | Unique identifier of customer |
| Age | Age of customer |
| TypeofContact | Contact method used |
| CityTier | City category |
| Occupation | Customer occupation |
| Gender | Customer gender |
| NumberOfPersonVisiting | Number of people travelling |
| PreferredPropertyStar | Preferred hotel rating |
| MaritalStatus | Customer marital status |
| NumberOfTrips | Average annual trips |
| Passport | Passport availability |
| OwnCar | Car ownership |
| NumberOfChildrenVisiting | Number of children travelling |
| Designation | Customer job designation |
| MonthlyIncome | Monthly income |

## Customer Interaction Features

| Feature | Description |
|---|---|
| PitchSatisfactionScore | Customer satisfaction score |
| ProductPitched | Product offered |
| NumberOfFollowups | Number of follow-ups |
| DurationOfPitch | Duration of sales pitch |

---

# Project Folder Structure

```
Visit-With-Us-MLOps/

│
├── data/
│   └── wellness_tourism.csv
│
├── processed_data/
│   ├── train.csv
│   └── test.csv
│
├── model/
│   └── best_model.pkl
│
├── src/
│   ├── data_validation.py
│   ├── data_preparation.py
│   └── model_training.py
│
├── streamlit_app.py
│
├── requirements.txt
│
└── README.md
```

---

# MLOps Pipeline Workflow

```
Dataset CSV

        |
        ↓

Data Registration and Validation

        |
        ↓

Data Cleaning and Preparation

        |
        ↓

Train-Test Split

        |
        ↓

Model Training and Hyperparameter Tuning

        |
        ↓

Model Evaluation

        |
        ↓

Save Best Model

        |
        ↓

Streamlit Deployment

```

---

# Data Registration

The dataset is stored inside the repository data folder.

A validation script is created to check:

- Dataset availability
- Expected columns
- Missing columns
- Data types
- Missing values
- Dataset summary

Validation script:

```
src/data_validation.py
```

Run command:

```bash
python src/data_validation.py
```

---

# Data Preparation

The data preparation stage performs:

- Loading dataset from repository data folder
- Removing duplicate records
- Removing unnecessary columns
- Handling missing values
- Splitting data into training and testing datasets

Generated files:

```
processed_data/train.csv

processed_data/test.csv
```

Run command:

```bash
python src/data_preparation.py
```

---

# Model Building

## Machine Learning Algorithm

The project uses:

**Random Forest Classifier**

The model development process includes:

- Data preprocessing pipeline
- Categorical feature encoding
- Missing value handling
- Hyperparameter tuning using GridSearchCV
- Model evaluation

## Parameters Tuned

- Number of estimators
- Maximum depth
- Minimum samples split

## Evaluation Metrics

The model performance is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Classification Report
- Confusion Matrix

Run command:

```bash
python src/model_training.py
```

The best trained model is saved:

```
model/best_model.pkl
```

---

# Model Deployment

A Streamlit web application is created for prediction.

The application:

- Loads the trained model
- Takes customer inputs
- Creates a dataframe
- Predicts purchase probability

Run locally:

```bash
streamlit run streamlit_app.py
```

---

# Installation Instructions

## Step 1: Clone Repository

```bash
git clone https://github.com/sanjaygc3112-rgb/Visit-With-Us-MLOps
```

## Step 2: Create Virtual Environment

```bash
python -m venv venv
```

Activate environment:

Windows:

```bash
venv\Scripts\activate
```

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Requirements

The project dependencies are maintained in:

```
requirements.txt
```

Main libraries used:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- joblib
- streamlit
- xgboost

---

# Deployment

The Streamlit application can be deployed using:

## Streamlit Community Cloud

Deployment steps:

1. Push the project code to GitHub.
2. Connect GitHub repository with Streamlit Community Cloud.
3. Select the application file:

```
streamlit_app.py
```

4. Deploy the application.

---

# MLOps Implementation

The project follows MLOps practices:

## Data Management

- Dataset registration
- Data validation
- Automated data preparation

## Model Management

- Experiment tracking
- Hyperparameter tuning
- Model evaluation
- Model saving

## Deployment

- Streamlit application
- Dependency management
- Cloud deployment

## CI/CD

GitHub Actions workflow is used for:

- Running pipeline steps
- Managing workflow artifacts
- Automating model updates

---

# Business Recommendations

Based on model predictions:

1. Marketing teams can focus on customers having higher purchase probability.

2. Customers with previous travel experience and valid passports can be prioritized.

3. Customers with higher pitch satisfaction scores have better conversion chances.

4. Customer income and profile information can help create personalized travel offers.

5. Automated prediction reduces manual effort and improves marketing effectiveness.

---

# Future Improvements

Future enhancements can include:

- Using advanced algorithms like XGBoost and LightGBM
- Implementing MLflow experiment tracking
- Automated model retraining
- Model monitoring after deployment
- Integration with customer relationship management systems

---

# Technology Stack

## Programming Language

Python

## Machine Learning

- Scikit-learn
- Random Forest
- GridSearchCV

## Data Processing

- Pandas
- NumPy

## Deployment

- Streamlit Community Cloud

## Version Control

- GitHub

## MLOps Tools

- GitHub Actions
- Workflow Artifacts

---

# Author

**Sanjay Mahto**

AI & ML / MLOps Project

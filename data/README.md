## Maternal Health Risk Prediction Project
This project uses supervised machine learning to predict the maternal health risk level of patients based on their vital signs and health metrics.

It demonstrates how AI can support Sustainable Development Goal (SDG 3): Good Health and Well-being, by improving early detection and intervention for high-risk pregnancies.

## Problem Statement

Maternal health complications remain a major global concern.

Early prediction of health risks such as hypertension, diabetes, or preeclampsia can save lives if we have timely medical intervention.

This project uses AI models to predict a mother’s risk category (low, mid, or high) using clinical data such as:

Age

Systolic Blood Pressure (SBP)

Diastolic Blood Pressure (DBP)

Blood Sugar (BS)

Body Temperature

Heart Rate

## Key Features

Comprehensive ML pipeline – from data loading and cleaning to training, evaluation, and deployment.
Multiple model comparison – Logistic regression, Decision tree, Random forest, MLP, and optional TensorFlow neural network.
Preprocessing pipeline – Handles missing data, scales features, and encodes categorical variables.
Performance metrics – Accuracy, F1-score, MAE, and confusion matrix.
Visualizations – Compares model performance visually.
Deployment-ready scripts:

Streamlitapp.py – An interactive web app for real-time prediction.

flask_api.py – REST API for programmatic integration.

## Machine Learning Workflow

# Data Loading

Loads the Maternal Health Risk Data Set from Kaggle.

Verifies file path and structure.

# Data Preprocessing

Cleans column names and missing values.

Standardizes numerical data and imputes missing values.

Splits dataset into training (80%) and test (20%).

# Model Training

Trains and saves several models:

Logistic regression

Decision tree classifier

Random forest classifier

Multi-layer perceptron (MLP)

TensorFlow Neural Network

## Evaluation

Computes metrics: Accuracy, F1-score, Mean Absolute Error.

Displays classification reports and confusion matrices.

Plots performance comparison chart.

Deployment

Generates:

Streamlit App (STREAMLIT_APP.py)

Flask API (flask_api.py)

## How to Run

## Install dependencies
pip install pandas numpy scikit- matplotlib, joblib, tensorflow, streamlit,flask

## Run the main training script
python maternalhealth.py

## Expected Outputs

Model performance metrics printed to the console.

A bar chart comparing Accuracy and F1-scores.

Saved .joblib and .h5 model files for future use.

Streamlit and Flask deployment scripts.

## Ethical Considerations

Ensuring patient data privacy and compliance with data protection laws (e.g., HIPAA, GDPR).

Ensuring the model is tested across diverse demographics.

Use results only as decision-support tools, not as medical advice.

## File screenshots
![Python file 1](pyfile1-1.png)

![Pythonfile2](pyfile2-1.png)

![Pythonfile3](pyfile3.png)

![Projectdemo1](projectdemoproject-1.png)

![Projectdemo3](projectdemo3-1.png)

"./SUMMARY REPORT OF MY PROJECT.docx"

Presentation demo link: https://gamma.app/docs/Bridging-the-gap-in-maternal-healthcare-with-AI-d7ez8rloddfdp1r
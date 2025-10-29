import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import joblib

# Optional: TensorFlow for neural networks
try:
    import tensorflow as tf
    from tensorflow import keras
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False

# Configuration / Paths

DATA_PATH = "data\Maternal Health Risk Data Set.csv"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

# Helper functions

def load_data(path=DATA_PATH):
    """Load CSV into a Dataframe. If file not found, raise helpful error."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Data file not found at {path}. Please download a maternal health dataset (e.g., from Kaggle) and place it at this path."
        )
    df = pd.read_csv(path)
    print(f"Loaded data with shape: {df.shape}")
    return df


def inspect_data(df, max_rows=5):
    print(df.info())
    display = df.head(max_rows)
    print(display)

# Preprocessing Pipeline
def preprocess_dataframe(df, target_column="RiskLevel"):

# Copy to avoid changing original
    data = df.copy()

    # --- Basic cleaning ---
    # Trim whitespace from column names
    data.columns = [c.strip() for c in data.columns]

    # If target is textual, map to 0/1
    if target_column not in data.columns:
        # try common synonyms
        if "Risk" in data.columns:
            target_column = "Risk"
        elif "riskLevel" in data.columns:
            target_column = "riskLevel"
        else:
            raise ValueError("Target column not found. Please set target_column correctly.")

    # Detect numeric vs categorical
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c != target_column]
    categorical_cols = [c for c in data.columns if c not in numeric_cols + [target_column]]

    # Map common text labels for target to numeric
    if data[target_column].dtype == object:
        data[target_column] = data[target_column].str.strip().str.lower()
        mapping = {}
        # common mappings
        if set(data[target_column].unique()).issubset({"low", "mid", "high"}):
            mapping = {"low": 0, "mid": 1, "high": 2}
        elif set(data[target_column].unique()).issubset({"low", "high"}):
            mapping = {"low": 0, "high": 1}
        elif set(data[target_column].unique()).issubset({"no", "yes"}):
            mapping = {"no": 0, "yes": 1}
        else:
            # fallback: label encode
            data[target_column] = pd.factorize(data[target_column])[0]
        if mapping:
            data[target_column] = data[target_column].map(mapping)

    # Replace obvious missing value markers
    data.replace(["?", "NA", "N/A", "na", ""], np.nan, inplace=True)

    # Simple imputer for numeric and categorical
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent"))
        # optionally add OneHotEncoder if there are categorical variables with many categories
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols)
        ],
        remainder="drop"
    )

    X = data.drop(columns=[target_column])
    y = data[target_column].astype(int)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Fit preprocessor on training data and transform
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    print("Preprocessing complete. Shapes:")
    print("X_train:", X_train_processed.shape)
    print("X_test:", X_test_processed.shape)

    return X_train_processed, X_test_processed, y_train.values, y_test.values, preprocessor

# Model training utilities

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    results = {}

    # Logistic Regression
    print("Training Logistic Regression...")
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    results['LogisticRegression'] = evaluate_model(y_test, y_pred)
    joblib.dump(lr, os.path.join(MODEL_DIR, 'logistic_regression.joblib'))

    # Decision Tree
    print("Training Decision Tree...")
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)
    results['DecisionTree'] = evaluate_model(y_test, y_pred)
    joblib.dump(dt, os.path.join(MODEL_DIR, 'decision_tree.joblib'))

    # Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    results['RandomForest'] = evaluate_model(y_test, y_pred)
    joblib.dump(rf, os.path.join(MODEL_DIR, 'random_forest.joblib'))

    # MLP (sklearn)
    print("Training MLPClassifier (sklearn)...")
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    mlp.fit(X_train, y_train)
    y_pred = mlp.predict(X_test)
    results['MLP'] = evaluate_model(y_test, y_pred)
    joblib.dump(mlp, os.path.join(MODEL_DIR, 'mlp.joblib'))

    # TensorFlow NN (optional)
    if TF_AVAILABLE:
        print("Training simple TensorFlow neural network...")
        n_features = X_train.shape[1]
        model = keras.Sequential([
            keras.layers.InputLayer(input_shape=(n_features,)),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(len(np.unique(y_train)), activation='softmax' if len(np.unique(y_train))>2 else 'sigmoid')
        ])
        loss = 'sparse_categorical_crossentropy' if len(np.unique(y_train))>2 else 'binary_crossentropy'
        model.compile(optimizer='adam', loss=loss, metrics=['accuracy'])
        model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.1, verbose=0)
        y_pred_prob = model.predict(X_test)
        if y_pred_prob.shape[1] > 1:
            y_pred = np.argmax(y_pred_prob, axis=1)
        else:
            y_pred = (y_pred_prob > 0.5).astype(int).reshape(-1)
        results['TF_NN'] = evaluate_model(y_test, y_pred)
        model.save(os.path.join(MODEL_DIR, 'tf_nn.h5'))

    return results

def evaluate_model(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    mae = mean_absolute_error(y_true, y_pred) if y_pred.dtype.kind in 'iu' else None
    cm = confusion_matrix(y_true, y_pred)
    print(classification_report(y_true, y_pred))
    print("Confusion Matrix:\n", cm)
    return {"accuracy": acc, "f1_weighted": f1, "mae": mae, "confusion_matrix": cm}

# Visualizations

def plot_metrics(results):
    names = list(results.keys())
    accs = [results[n]['accuracy'] for n in names]
    f1s = [results[n]['f1_weighted'] for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8,5))
    ax.bar(x - 0.15, accs, width=0.3, label='Accuracy')
    ax.bar(x + 0.15, f1s, width=0.3, label='F1 (weighted)')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45)
    ax.set_ylim(0,1)
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison')
    ax.legend()
    plt.tight_layout()
    plt.show()

# Real-time data integration (stubs)

def append_weather_features(df, lat_col='latitude', lon_col='longitude'):
    print("append_weather_features: This is a stub. Replace with your API calls to fetch weather data.")
    # Example simple addition
    df['dummy_weather_temp'] = 0
    return df


def append_social_media_signals(df, text_column='notes'):
    print("append_social_media_signals: This is a stub. Replace with your social API integration.")
    df['dummy_sentiment'] = 0
    return df

# Deployment scaffolding

def create_streamlit_app(preprocessor_path=os.path.join(MODEL_DIR, 'random_forest.joblib')):
    app_code = f"""
import streamlit as st
import pandas as pd
import joblib

st.title('Maternal Health Risk Predictor')
st.write('Enter patient features to get a risk prediction')

# Load the preprocessor and model
preprocessor = joblib.load('{os.path.join(MODEL_DIR, 'preprocessor.joblib')}') if os.path.exists('{os.path.join(MODEL_DIR, 'preprocessor.joblib')}') else None
model = joblib.load('{preprocessor_path}')

# NOTE: This UI assumes specific numeric inputs. Adjust fields to match your dataset.
age = st.number_input('Age', min_value=10, max_value=60, value=28)
sbp = st.number_input('Systolic BP', min_value=50, max_value=200, value=110)
dbp = st.number_input('Diastolic BP', min_value=30, max_value=140, value=70)
bs = st.number_input('Blood Sugar', min_value=0.0, max_value=30.0, value=5.6)
body_temp = st.number_input('Body Temperature', min_value=34.0, max_value=42.0, value=36.6)
hr = st.number_input('Heart Rate', min_value=40, max_value=200, value=80)

input_df = pd.DataFrame([[age, sbp, dbp, bs, body_temp, hr]], columns=['Age','SystolicBP','DiastolicBP','BS','BodyTemp','HeartRate'])

if st.button('Predict'):
    if preprocessor is None:
        st.warning('Preprocessor not found. Prediction will try to use model directly on raw inputs.')
        pred = model.predict(input_df)
    else:
        Xp = preprocessor.transform(input_df)
        pred = model.predict(Xp)
    st.write('Predicted risk:', pred[0])
"""
    with open('STREAMLIT_APP.py', 'w') as f:
        f.write(app_code)
    print("Streamlit app saved to STREAMLIT_APP.py")


def create_flask_api(model_path=os.path.join(MODEL_DIR, 'random_forest.joblib')):
    flask_code = f"""
from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load('{model_path}')
# optionally load preprocessor too

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    df = pd.DataFrame([data])
    # apply preprocessor if available
    try:
        pred = model.predict(df)
    except Exception as e:
        return jsonify({'error': str(e)}), 400
    return jsonify({'prediction': int(pred[0])})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
"""
    with open('flask_api.py', 'w') as f:
        f.write(flask_code)
    print("Flask API saved to flask_api.py")

# Main: run end-to-end if executed

if __name__ == '__main__':
    # Load data
    try:
        df = load_data()
    except FileNotFoundError as e:
        print(e)
        print("Example datasets (download):")
        print("- Kaggle Maternal Health Risk Data: https://www.kaggle.com/datasets/csafrit2/maternal-health-risk-data")
        print("- WHO / World Bank maternal mortality indicators: use for country-level signals")
        raise SystemExit(1)

    # Optional quick inspect
    print(df.head())

    # Optional: append real-time features (stubs)
    # df = append_weather_features(df)
    # df = append_social_media_signals(df)

    # Preprocess
    X_train, X_test, y_train, y_test, preprocessor = preprocess_dataframe(df, target_column='RiskLevel' if 'RiskLevel' in df.columns else 'Risk')

    # Save preprocessor
    joblib.dump(preprocessor, os.path.join(MODEL_DIR, 'preprocessor.joblib'))

    # Train & evaluate
    results = train_and_evaluate_models(X_train, X_test, y_train, y_test)

    # Visualize
    plot_metrics(results)

    # Save example deployment scripts
    create_streamlit_app()
    create_flask_api()

    print("Done. Models and deployment scripts saved in the project folder.")


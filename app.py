# =====================================================
# LINEAR REGRESSION PROJECT
# =====================================================

# -----------------------------
# Import Libraries
# -----------------------------
import streamlit as st
import pandas as pd
import numpy as np
import os

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.impute import SimpleImputer


# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="Linear Regression Studio",
    layout="wide"
)

st.title("📈 Linear Regression")
st.markdown(
    "Upload dataset → Clean → Train → Evaluate"
)

# =====================================================
# FOLDER CREATION
# =====================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_FOLDER = os.path.join(
    BASE_DIR,
    "data",
    "raw"
)

PROCESSED_FOLDER = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

os.makedirs(RAW_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)


# =====================================================
# SESSION STATE
# Stores dataset
# =====================================================
if "df" not in st.session_state:
    st.session_state.df = None


# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("⚙ Settings")

test_size = st.sidebar.slider(
    "Test Size",
    0.1,
    0.4,
    0.2
)

random_state = st.sidebar.number_input(
    "Random State",
    value=42
)


# =====================================================
# DATA UPLOAD SECTION
# =====================================================
st.header("1️⃣ Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file:

    # Save file in raw folder
    raw_path = os.path.join(
        RAW_FOLDER,
        uploaded_file.name
    )

    with open(raw_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Read CSV
    df = pd.read_csv(raw_path)

    st.session_state.df = df


# =====================================================
# CHECK DATA EXISTS
# =====================================================
if st.session_state.df is not None:

    df = st.session_state.df

    # ==========================================
    # DATA OVERVIEW
    # ==========================================
    st.header("2️⃣ Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Rows",
        df.shape[0]
    )

    col2.metric(
        "Columns",
        df.shape[1]
    )

    col3.metric(
        "Missing Values",
        df.isnull().sum().sum()
    )

    st.dataframe(df.head())


    # ==========================================
    # EDA
    # ==========================================
    st.header("3️⃣ Exploratory Data Analysis")

    tab1, tab2 = st.tabs([
        "Correlation",
        "Distribution"
    ])

    # -------------------------
    # Correlation Heatmap
    # -------------------------
    with tab1:

        numeric_df = df.select_dtypes(
            include=np.number
        )

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            cmap="viridis",
            ax=ax
        )

        st.pyplot(fig)

    # -------------------------
    # Distribution Plot
    # -------------------------
    with tab2:

        numeric_columns = (
            df.select_dtypes(
                include=np.number
            ).columns
        )

        selected_column = st.selectbox(
            "Select Column",
            numeric_columns
        )

        fig, ax = plt.subplots()

        sns.histplot(
            df[selected_column],
            kde=True,
            ax=ax
        )

        st.pyplot(fig)


    # ==========================================
    # DATA CLEANING
    # ==========================================
    st.header("4️⃣ Data Cleaning")

    clean_option = st.selectbox(
        "Missing Value Handling",
        [
            "Mean",
            "Median"
        ]
    )

    clean_df = df.copy()

    numeric_columns = (
        clean_df.select_dtypes(
            include=np.number
        ).columns
    )

    # Mean Imputation
    if clean_option == "Mean":

        imputer = SimpleImputer(
            strategy="mean"
        )

    # Median Imputation
    else:

        imputer = SimpleImputer(
            strategy="median"
        )

    clean_df[numeric_columns] = (
        imputer.fit_transform(
            clean_df[numeric_columns]
        )
    )

    st.success(
        "Data Cleaned Successfully"
    )

    # Save processed dataset
    if st.button(
        "Save Processed Dataset"
    ):

        save_path = os.path.join(
            PROCESSED_FOLDER,
            "processed_data.csv"
        )

        clean_df.to_csv(
            save_path,
            index=False
        )

        st.success(
            "Dataset Saved"
        )


    # ==========================================
    # MODEL TRAINING
    # ==========================================
    st.header("5️⃣ Train Model")

    target = st.selectbox(
        "Select Target Column",
        clean_df.columns
    )

    # Features
    X = clean_df.drop(
        columns=[target]
    )

    # Keep only numeric
    X = X.select_dtypes(
        include=np.number
    )

    # Target
    y = clean_df[target]

    if st.button("Train Model"):

        # Train test split
        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=random_state
            )
        )

        # Model
        model = LinearRegression()

        # Train
        model.fit(
            X_train,
            y_train
        )

        # Predict
        predictions = (
            model.predict(X_test)
        )

        # ==================================
        # METRICS
        # ==================================
        mae = mean_absolute_error(
            y_test,
            predictions
        )

        mse = mean_squared_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(mse)

        r2 = r2_score(
            y_test,
            predictions
        )

        st.subheader(
            "📊 Model Performance"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "MAE",
            f"{mae:.2f}"
        )

        c2.metric(
            "MSE",
            f"{mse:.2f}"
        )

        c3.metric(
            "RMSE",
            f"{rmse:.2f}"
        )

        c4.metric(
            "R² Score",
            f"{r2:.2f}"
        )

        # ==================================
        # ACTUAL VS PREDICTED
        # ==================================
        st.subheader(
            "Actual vs Predicted"
        )

        fig, ax = plt.subplots()

        ax.scatter(
            y_test,
            predictions
        )

        ax.set_xlabel(
            "Actual"
        )

        ax.set_ylabel(
            "Predicted"
        )

        ax.set_title(
            "Actual vs Predicted"
        )

        st.pyplot(fig)

        # ==================================
        # RESULTS TABLE
        # ==================================
        result_df = pd.DataFrame({
            "Actual": y_test,
            "Predicted": predictions
        })

        st.subheader(
            "Prediction Results"
        )

        st.dataframe(
            result_df.head(10)
        )
        # ---------------- USER INPUT PREDICTION ----------------
        st.subheader("Make Custom Prediction")
        user_input = {}
        for column in X.columns:
            user_input[column] = st.number_input(
                f"Enter value for {column}", value=float(X[column].mean())
            )
        input_df = pd.DataFrame([user_input])
        prediction = model.predict(input_df)
        st.success(f"Predicted Value: {prediction[0]:.4f}")

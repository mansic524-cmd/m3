import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from analysis import preprocess_data, train_model

st.set_page_config(
    page_title="ML Classification Analyzer",
    layout="wide"
)

st.title("Machine Learning Classification Analyzer")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    with col3:
        st.metric(
            "Missing Values",
            df.isnull().sum().sum()
        )

    st.subheader("Columns")

    st.write(df.columns.tolist())

    target_column = st.selectbox(
        "Select Target Column",
        df.columns
    )

    model_name = st.selectbox(
        "Choose Model",
        [
            "Random Forest",
            "Decision Tree",
            "Logistic Regression"
        ]
    )

    if st.button("Run Classification"):

        X_train, X_test, y_train, y_test = preprocess_data(
            df,
            target_column
        )

        accuracy, report, matrix = train_model(
            X_train,
            X_test,
            y_train,
            y_test,
            model_name
        )

        st.success("Training Complete")

        st.subheader("Accuracy")

        st.metric(
            "Model Accuracy",
            f"{accuracy:.2%}"
        )

        st.subheader("Classification Report")

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(report_df)

        st.subheader("Confusion Matrix")

        fig, ax = plt.subplots()

        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax
        )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

        st.pyplot(fig)

        st.subheader("Feature Statistics")

        st.dataframe(df.describe())

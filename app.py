
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# Load saved models and dataset
artifacts = joblib.load(
    "student_performance_models/student_models.pkl"
)

data = pd.read_csv(
    "student_performance_models/student_dataset.csv"
)

results_df = pd.read_csv(
    "student_performance_models/model_comparison.csv"
)

linear_model = artifacts["linear_model"]
trained_models = artifacts["trained_models"]
performance_model = artifacts["performance_model"]
scaler = artifacts["scaler"]

features = artifacts["feature_names"]

# Dashboard heading
st.title("🎓 Student Performance Prediction & Analysis System")

st.markdown(
    "### Machine Learning Based Student Academic Performance Analysis"
)

st.divider()

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Page",
    [
        "Home",
        "Student Prediction",
        "Attendance Analysis",
        "Algorithm Comparison",
        "Confusion Matrix",
        "Dataset Overview"
    ]
)

# Home page
if page == "Home":

    st.header("Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Students", len(data))

    col2.metric(
        "Average Marks",
        round(data["final_marks"].mean(), 2)
    )

    col3.metric(
        "Average Attendance",
        str(round(data["attendance"].mean(), 2)) + "%"
    )

    col4.metric(
        "Pass Percentage",
        str(round((data["result"] == "Pass").mean() * 100, 2)) + "%"
    )

    st.subheader("Student Performance Distribution")

    performance_counts = data["performance"].value_counts()

    st.bar_chart(performance_counts)

    st.subheader("Pass and Fail Distribution")

    result_counts = data["result"].value_counts()

    st.bar_chart(result_counts)

    st.subheader("Project Algorithms")

    st.write("""
    - Linear Regression
    - Logistic Regression
    - Decision Tree
    - Random Forest
    - K-Nearest Neighbors (KNN)
    - Support Vector Machine (SVM)
    """)

# Student prediction page
elif page == "Student Prediction":

    st.header("Predict Student Performance")

    st.write("Enter the student's academic details below.")

    with st.form("student_form"):

        attendance = st.number_input(
            "Attendance Percentage",
            min_value=0.0,
            max_value=100.0,
            value=85.0
        )

        study_hours = st.number_input(
            "Daily Study Hours",
            min_value=0.0,
            max_value=24.0,
            value=6.0
        )

        previous_marks = st.number_input(
            "Previous Academic Marks",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        assignment_score = st.number_input(
            "Assignment Score",
            min_value=0.0,
            max_value=100.0,
            value=80.0
        )

        class_participation = st.number_input(
            "Class Participation (1-5)",
            min_value=1,
            max_value=5,
            value=4
        )

        submitted = st.form_submit_button(
            "Predict Student Performance"
        )

    if submitted:

        student = pd.DataFrame([{
            "attendance": attendance,
            "study_hours": study_hours,
            "previous_marks": previous_marks,
            "assignment_score": assignment_score,
            "class_participation": class_participation
        }])

        predicted_marks = linear_model.predict(student)[0]

        pass_fail = trained_models["Random Forest"].predict(
            student
        )[0]

        performance = performance_model.predict(
            student
        )[0]

        st.divider()

        st.subheader("Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Predicted Marks",
            f"{predicted_marks:.2f} / 100"
        )

        col2.metric(
            "Pass/Fail",
            "Pass" if pass_fail == 1 else "Fail"
        )

        col3.metric(
            "Performance",
            performance
        )

        if pass_fail == 1:
            st.success("The student is predicted to PASS.")
        else:
            st.error("The student is predicted to FAIL.")

        st.info(
            "These are model predictions based on the generated training dataset."
        )

# Attendance analysis
elif page == "Attendance Analysis":

    st.header("Attendance Analysis")

    col1, col2 = st.columns(2)

    col1.metric(
        "Average Attendance",
        f"{data['attendance'].mean():.2f}%"
    )

    col2.metric(
        "Students with Attendance Below 75%",
        int((data["attendance"] < 75).sum())
    )

    st.subheader("Attendance Distribution")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.histplot(
        data["attendance"],
        bins=15,
        kde=True,
        ax=ax
    )

    ax.set_xlabel("Attendance Percentage")
    ax.set_ylabel("Number of Students")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Attendance vs Final Marks")

    fig, ax = plt.subplots(figsize=(9, 5))

    sns.scatterplot(
        data=data,
        x="attendance",
        y="final_marks",
        ax=ax
    )

    ax.set_title("Attendance vs Final Marks")

    st.pyplot(fig)
    plt.close(fig)

# Algorithm comparison
elif page == "Algorithm Comparison":

    st.header("Machine Learning Algorithm Comparison")

    st.dataframe(
        results_df.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1 Score": "{:.4f}"
        }),
        use_container_width=True
    )

    st.subheader("Performance Comparison Graph")

    chart_data = results_df.set_index("Algorithm")[
        ["Accuracy", "Precision", "Recall", "F1 Score"]
    ]

    st.bar_chart(chart_data)

    best_model = results_df.loc[
        results_df["Accuracy"].idxmax()
    ]

    st.success(
        "Best model by accuracy: " +
        best_model["Algorithm"] +
        " (" + f"{best_model['Accuracy']:.4f}" + ")"
    )

# Confusion matrix
elif page == "Confusion Matrix":

    st.header("Confusion Matrix Analysis")

    X = data[features]
    y = data["result"].map({"Fail": 0, "Pass": 1})

    _, X_test_cm, _, y_test_cm = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    selected_model = st.selectbox(
        "Select Algorithm",
        list(trained_models.keys())
    )

    model = trained_models[selected_model]

    if selected_model in [
        "Logistic Regression", "KNN", "SVM"
    ]:
        X_test_input = scaler.transform(X_test_cm)
    else:
        X_test_input = X_test_cm

    predictions = model.predict(X_test_input)

    cm = confusion_matrix(y_test_cm, predictions)

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fail", "Pass"],
        yticklabels=["Fail", "Pass"],
        ax=ax
    )

    ax.set_xlabel("Predicted Result")
    ax.set_ylabel("Actual Result")
    ax.set_title(selected_model + " Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Performance Classification Confusion Matrix")

    X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
        X,
        data["performance"].astype(str),
        test_size=0.2,
        random_state=42,
        stratify=data["performance"].astype(str)
    )

    performance_predictions = performance_model.predict(X_test_p)

    performance_cm = confusion_matrix(
        y_test_p,
        performance_predictions,
        labels=["Low", "Medium", "High"]
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    sns.heatmap(
        performance_cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"],
        ax=ax
    )

    ax.set_xlabel("Predicted Performance")
    ax.set_ylabel("Actual Performance")

    st.pyplot(fig)
    plt.close(fig)

# Dataset overview
elif page == "Dataset Overview":

    st.header("Student Dataset Overview")

    st.write("First 20 Student Records")

    st.dataframe(
        data.head(20),
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        data.describe(),
        use_container_width=True
    )

    st.subheader("Dataset Information")

    st.write("Total Students:", len(data))
    st.write("Total Columns:", len(data.columns))
    st.write("Missing Values:", int(data.isnull().sum().sum()))

    st.subheader("Download Student Dataset")

    csv = data.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Dataset CSV",
        csv,
        "student_dataset.csv",
        "text/csv"
    )

st.divider()

st.caption(
    "Student Performance Prediction & Analysis System | "
    "Machine Learning Project"
)

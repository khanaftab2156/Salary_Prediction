import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pickle
from pathlib import Path
from sklearn.metrics import mean_squared_error, r2_score

try:
    import altair as alt
    ALT_INSTALLED = True
except ImportError:
    ALT_INSTALLED = False

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Salary Prediction Dashboard",
    page_icon="💼",
    layout="wide",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, rgba(115, 128, 255, 0.18), transparent 24%),
                        radial-gradient(circle at bottom right, rgba(17, 88, 204, 0.08), transparent 25%),
                        #f6f9ff;
            color: #0f1f44;
        }
        .css-18e3th9 {
            background-color: rgba(255, 255, 255, 0.96) !important;
            box-shadow: 0 20px 50px rgba(15, 23, 42, 0.10) !important;
            border-radius: 24px !important;
            border: 1px solid rgba(15, 23, 42, 0.07) !important;
        }
        .stButton>button {
            background-color: #1f4f91;
            color: #ffffff;
            border-radius: 999px;
            padding: 0.85rem 1.4rem;
            border: none;
            box-shadow: 0 12px 24px rgba(31, 79, 145, 0.18);
        }
        .stButton>button:hover {
            background-color: #163b71;
        }
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
            color: #10213f;
        }
        .stTextInput>div>div>input, .stNumberInput>div>div>input, .stSelectbox>div>div>div>div>div {
            background: rgba(255,255,255,0.95) !important;
        }
        .css-1q8dd3e.egzxvld0, .css-1v0mbdj.e1fqkh3o3, .css-1lcbmhc.e1fqkh3o3 {
            background-color: rgba(255, 255, 255, 0.96) !important;
            box-shadow: 0 18px 40px rgba(15, 23, 42, 0.10) !important;
            border-radius: 24px !important;
        }
        .stTabs [role="tab"] {
            color: #0f1f44;
        }
        .stTabs [role="tab"][data-selected="true"] {
            background-color: rgba(31, 79, 145, 0.12);
            border-radius: 16px;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def load_model_and_metadata():
    model = joblib.load(BASE_DIR / "salary_prediction_model.pkl")
    with open(BASE_DIR / 'label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    with open(BASE_DIR / 'feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    return model, label_encoders, feature_names

@st.cache_data
def load_data():
    X_train = pd.read_csv(BASE_DIR / "X_train.csv")
    X_test = pd.read_csv(BASE_DIR / "X_test.csv")
    y_train = pd.read_csv(BASE_DIR / "y_train.csv")
    y_test = pd.read_csv(BASE_DIR / "y_test.csv")
    return X_train, X_test, y_train, y_test

model, label_encoders, feature_names = load_model_and_metadata()
X_train, X_test, y_train, y_test = load_data()

train_df = pd.concat([X_train.reset_index(drop=True), y_train.reset_index(drop=True)], axis=1)

st.title("Salary Prediction Dashboard")
st.markdown("---")

prediction_tab, insights_tab = st.tabs(["Predict Salary", "Dataset & Model Insights"])

with prediction_tab:
    st.header("Candidate Salary Prediction")
    st.markdown(
        "Use the form below to enter candidate details and predict the expected salary. "
        "The model is trained on real candidate data and includes experience, appraisal rating, and CTC features."
    )

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            experience = st.number_input("Total Experience (years)", min_value=0, step=1, value=3)
            field_experience = st.number_input("Experience in Field Applied (years)", min_value=0, step=1, value=1)
            current_ctc = st.number_input("Current CTC (₹)", min_value=0, step=1000, value=500000)
            companies_worked = st.number_input("Number of Companies Worked", min_value=0, step=1, value=2)

        with col2:
            appraisal_rating = st.selectbox("Last Appraisal Rating", ["A", "B", "C", "D", "Key_Performer"])
            publications = st.number_input("Number of Publications", min_value=0, step=1, value=0)
            show_example = st.checkbox("Show example input values", value=False)

        submit_button = st.form_submit_button("Predict Salary")

    if show_example:
        st.info(
            "Example: 6 years total, 4 years in field, ₹1,200,000 CTC, appraisal rating A, 3 companies, 1 publication."
        )

    if submit_button:
        try:
            input_data = pd.DataFrame(columns=feature_names)
            for col in feature_names:
                input_data[col] = 0

            input_data.loc[0, 'Total_Experience'] = experience
            input_data.loc[0, 'Total_Experience_in_field_applied'] = field_experience
            input_data.loc[0, 'Current_CTC'] = current_ctc
            input_data.loc[0, 'No_Of_Companies_worked'] = companies_worked
            input_data.loc[0, 'Number_of_Publications'] = publications

            if 'Last_Appraisal_Rating' in input_data.columns and 'Last_Appraisal_Rating' in label_encoders:
                input_data.loc[0, 'Last_Appraisal_Rating'] = label_encoders['Last_Appraisal_Rating'].transform([appraisal_rating])[0]

            predicted_salary = model.predict(input_data)[0]
            st.success(f"✓ Predicted Salary: **₹{predicted_salary:,.0f}**")
            st.balloons()

            st.markdown("---")
            st.subheader("Prediction Summary")
            st.write(
                {
                    "Total Experience": experience,
                    "Experience in Field": field_experience,
                    "Current CTC": f"₹{current_ctc:,}",
                    "Appraisal Rating": appraisal_rating,
                    "Companies Worked": companies_worked,
                    "Publications": publications,
                }
            )

        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            st.info("Please check your inputs and try again.")

with insights_tab:
    st.header("Dataset Overview")
    st.markdown("Explore training data characteristics and model performance.")

    if 'Last_Appraisal_Rating' in label_encoders:
        try:
            train_df['Appraisal_Label'] = label_encoders['Last_Appraisal_Rating'].inverse_transform(
                train_df['Last_Appraisal_Rating'].astype(int)
            )
        except Exception:
            train_df['Appraisal_Label'] = train_df['Last_Appraisal_Rating']
    else:
        train_df['Appraisal_Label'] = train_df['Last_Appraisal_Rating']

    avg_current_ctc = train_df['Current_CTC'].mean()
    avg_expected_ctc = train_df['Expected_CTC'].mean()
    avg_experience = train_df['Total_Experience'].mean()
    total_cases = len(train_df)

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    metric_col1.metric("Candidates in training", f"{total_cases:,}")
    metric_col2.metric("Avg Current CTC", f"₹{avg_current_ctc:,.0f}")
    metric_col3.metric("Avg Expected CTC", f"₹{avg_expected_ctc:,.0f}")
    metric_col4.metric("Avg Experience", f"{avg_experience:.1f} years")

    appraisal_order = ["Key_Performer", "A", "B", "C", "D"]
    appraisal_counts = (
        train_df['Appraisal_Label']
        .value_counts()
        .rename_axis('Rating')
        .reset_index(name='Count')
    )

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Appraisal Rating Distribution")
        if ALT_INSTALLED:
            appraisal_chart = (
                alt.Chart(appraisal_counts)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X('Count:Q', title='Candidates'),
                    y=alt.Y('Rating:N', sort=appraisal_order, title='Rating'),
                    color=alt.Color('Rating:N', legend=None),
                    tooltip=[alt.Tooltip('Rating:N', title='Rating'), alt.Tooltip('Count:Q', title='Candidates')],
                )
                .properties(width=500, height=380)
            )
            st.altair_chart(appraisal_chart, use_container_width=True)
        else:
            st.bar_chart(appraisal_counts.set_index('Rating'))

    with chart_col2:
        st.subheader("Current CTC Distribution")
        if ALT_INSTALLED:
            ctc_chart = (
                alt.Chart(train_df)
                .mark_bar(opacity=0.85, color='#1f77b4', cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X('Current_CTC:Q', bin=alt.Bin(maxbins=20), title='Current CTC (₹)'),
                    y=alt.Y('count():Q', title='Candidates'),
                    tooltip=[alt.Tooltip('count():Q', title='Candidates')],
                )
                .properties(width=500, height=380)
            )
            st.altair_chart(ctc_chart, use_container_width=True)
        else:
            ctc_bins = pd.cut(train_df['Current_CTC'], bins=15)
            ctc_counts = train_df.groupby(ctc_bins)['Current_CTC'].count().rename('Candidates')
            ctc_counts = ctc_counts.rename_axis('CTC Range').reset_index()
            ctc_counts['CTC Range'] = ctc_counts['CTC Range'].astype(str)
            st.bar_chart(ctc_counts.set_index('CTC Range'))

    st.subheader("Experience vs Expected Salary")
    sampled = train_df.sample(n=min(1500, len(train_df)), random_state=42)
    scatter_data = sampled[['Total_Experience', 'Expected_CTC', 'Appraisal_Label', 'Current_CTC']].copy()

    if ALT_INSTALLED:
        scatter = (
            alt.Chart(scatter_data)
            .mark_circle(size=80, opacity=0.7)
            .encode(
                x=alt.X('Total_Experience:Q', title='Total Experience (years)'),
                y=alt.Y('Expected_CTC:Q', title='Expected CTC (₹)'),
                color=alt.Color('Appraisal_Label:N', title='Appraisal Rating'),
                tooltip=[
                    alt.Tooltip('Total_Experience:Q', title='Experience'),
                    alt.Tooltip('Expected_CTC:Q', title='Expected CTC'),
                    alt.Tooltip('Current_CTC:Q', title='Current CTC'),
                    alt.Tooltip('Appraisal_Label:N', title='Appraisal Rating'),
                ],
            )
            .interactive()
            .properties(width=900, height=450)
        )

        trend_line = (
            alt.Chart(scatter_data)
            .transform_regression('Total_Experience', 'Expected_CTC', method='linear')
            .mark_line(color='black', size=3)
            .encode(
                x='Total_Experience:Q',
                y='Expected_CTC:Q',
            )
        )

        st.altair_chart(scatter + trend_line, use_container_width=True)
    else:
        st.write(scatter_data)

    st.markdown("---")
    st.header("Model Performance")
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    perf_col1, perf_col2 = st.columns(2)
    perf_col1.metric("Mean Squared Error", f"{mse:,.0f}")
    perf_col2.metric("R² Score", f"{r2:.3f}")

    st.subheader("Top Feature Importance")
    try:
        importance = pd.Series(model.feature_importances_, index=feature_names)
        importance = importance.sort_values(ascending=False).head(12)
        importance_df = importance.reset_index()
        importance_df.columns = ['Feature', 'Importance']

        if ALT_INSTALLED:
            importance_chart = (
                alt.Chart(importance_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X('Importance:Q', title='Importance'),
                    y=alt.Y('Feature:N', sort='-x', title='Feature'),
                    tooltip=[alt.Tooltip('Feature:N', title='Feature'), alt.Tooltip('Importance:Q', title='Importance')],
                )
                .properties(width=900, height=420)
            )
            st.altair_chart(importance_chart, use_container_width=True)
        else:
            st.bar_chart(importance)
    except Exception:
        st.info("Feature importance is not available for this model.")

    with st.expander("Show training dataset sample"):
        st.dataframe(train_df.sample(n=min(20, len(train_df))), use_container_width=True)

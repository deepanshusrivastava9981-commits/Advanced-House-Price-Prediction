import streamlit as st
import pandas as pd
import pickle
import os
import plotly.express as px
import plotly.graph_objects as go

# Page Configuration
st.set_page_config(
    page_title="Advanced House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
.stApp {
    background-color: #0E1117;
    color: white;
}

[data-testid="stMetric"] {
    background-color: #1C2333;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #303846;
}

.stButton button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
}

h1, h2, h3 {
    color: #60A5FA;
}
</style>
""", unsafe_allow_html=True)

# Load Model
try:
    with open("house_price_model.pkl", "rb") as file:
        model = pickle.load(file)
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# Load Dataset
try:
    data = pd.read_csv("house_data.csv")
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

# Load Model Comparison
if os.path.exists("model_comparison.csv"):
    comparison = pd.read_csv("model_comparison.csv")
else:
    comparison = pd.DataFrame()

# Session State
if "history" not in st.session_state:
    st.session_state.history = []

# Header
st.title("🏠 Advanced House Price Prediction")
st.caption("AI Powered Real Estate Analytics & Prediction System")

st.divider()

# Sidebar
st.sidebar.title("🏡 Property Dashboard")
st.sidebar.write("Machine Learning Based Price Estimation")

page = st.sidebar.radio(
    "Navigate Dashboard",
    [
        "Home",
        "Price Prediction",
        "Data Analytics",
        "Model Performance",
        "Prediction History"
    ]
)

# HOME PAGE
if page == "Home":

    st.subheader("📊 Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Properties", f"{len(data):,}")
    col2.metric("Locations", data["location"].nunique())
    col3.metric("Average Price", f"₹{data['price'].mean()/100000:.2f} L")
    col4.metric("Average Area", f"{data['area_sqft'].mean():.0f} sqft")

    st.divider()

    st.subheader("📈 Property Price Distribution")

    st.bar_chart(
        data.groupby("location")["price"].mean()
    )

    st.subheader("🏘️ Dataset Preview")
    st.dataframe(data.head(10), use_container_width=True)

# PRICE PREDICTION PAGE
elif page == "Price Prediction":

    st.subheader("💰 Predict Your Property Price")
    st.write("Enter the property details below.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            area = st.number_input(
                "Area (sq ft)",
                min_value=100,
                max_value=10000,
                value=1200
            )

            bedrooms = st.selectbox(
                "Bedrooms",
                [1, 2, 3, 4, 5, 6]
            )

            bathrooms = st.selectbox(
                "Bathrooms",
                [1, 2, 3, 4]
            )

        with col2:
            age = st.number_input(
                "Property Age (Years)",
                min_value=0,
                max_value=100,
                value=5
            )

            parking = st.selectbox(
                "Parking Spaces",
                [0, 1, 2, 3]
            )

            location = st.selectbox(
                "Property Location",
                sorted(data["location"].unique())
            )

        submitted = st.form_submit_button(
            "🚀 Predict House Price",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame({
            "area_sqft": [area],
            "bedrooms": [bedrooms],
            "bathrooms": [bathrooms],
            "age_years": [age],
            "parking": [parking],
            "location": [location]
        })

        prediction = model.predict(input_data)[0]

        st.success("Prediction Completed Successfully!")

        st.metric(
            "🏠 Estimated Property Price",
            f"₹ {prediction:,.0f}"
        )

        st.info(
            f"Selected Location: {location}"
        )

        st.session_state.history.append({
            "Area": area,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "Age": age,
            "Parking": parking,
            "Location": location,
            "Predicted Price": round(prediction, 2)
        })

        st.caption(
            "Note: This is a machine learning estimate based on synthetic demo data."
        )

# DATA ANALYTICS PAGE
elif page == "Data Analytics":

    st.subheader("📊 Advanced Real Estate Analytics")

    col1, col2 = st.columns(2)

    with col1:
        fig1 = px.bar(
            data.groupby("location", as_index=False)["price"].mean(),
            x="location",
            y="price",
            color="location",
            title="Average House Price by Location"
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col2:
        fig2 = px.histogram(
            data,
            x="price",
            nbins=30,
            title="House Price Distribution",
            color_discrete_sequence=["#60A5FA"]
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    fig3 = px.scatter(
        data,
        x="area_sqft",
        y="price",
        color="location",
        size="bedrooms",
        hover_data=["bathrooms", "age_years"],
        title="Area vs House Price"
    )

    st.plotly_chart(fig3, use_container_width=True)

    fig4 = px.box(
        data,
        x="location",
        y="price",
        color="location",
        title="Price Comparison Across Locations"
    )

    st.plotly_chart(fig4, use_container_width=True)

# MODEL PERFORMANCE PAGE
elif page == "Model Performance":

    st.subheader("🤖 Advanced Model Performance")

    # Load comparison
    comparison = pd.read_csv("model_comparison.csv")

    # Performance Metrics
    best_model = comparison.loc[
        comparison["R2 Score"].idxmax()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Model",
        best_model["Model"]
    )

    col2.metric(
        "R2 Score",
        f"{best_model['R2 Score']:.4f}"
    )

    col3.metric(
        "MAE",
        f"₹{best_model['MAE']:,.0f}"
    )

    st.divider()

    # Model Comparison
    st.subheader("📊 Model Comparison")

    st.dataframe(
        comparison,
        use_container_width=True
    )

    fig1 = px.bar(
        comparison,
        x="Model",
        y="R2 Score",
        color="Model",
        title="Model R2 Score Comparison"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    # Feature Importance
    st.divider()

    st.subheader("🎯 Feature Importance")

    if os.path.exists("feature_importance.csv"):

        feature_df = pd.read_csv(
            "feature_importance.csv"
        )

        fig2 = px.bar(
            feature_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Important Factors Affecting House Price",
            color="Importance"
        )

        fig2.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    # Actual vs Predicted
    st.divider()

    st.subheader("📈 Actual vs Predicted Price")

    if os.path.exists("prediction_results.csv"):

        prediction_df = pd.read_csv(
            "prediction_results.csv"
        )

        fig3 = px.scatter(
            prediction_df,
            x="Actual Price",
            y="Predicted Price",
            title="Actual vs Predicted House Prices",
            opacity=0.7
        )

        fig3.add_shape(
            type="line",
            x0=prediction_df["Actual Price"].min(),
            y0=prediction_df["Actual Price"].min(),
            x1=prediction_df["Actual Price"].max(),
            y1=prediction_df["Actual Price"].max(),
            line=dict(dash="dash")
        )

        st.plotly_chart(
            fig3,
            use_container_width=True
        )

    else:
        st.warning("Prediction results not found.")
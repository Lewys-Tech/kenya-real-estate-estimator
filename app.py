import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams["font.family"] = "sans-serif"

st.set_page_config(
    page_title="Kenya Real Estate Estimator",
    page_icon="🏡",
    layout="centered"
)

# ── Custom styling ──────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0F1B14;
    color: #E8E4D9;
}

h1, h2, h3 {
    font-family: 'Fraunces', serif !important;
    color: #E8E4D9 !important;
}

.hero-title {
    font-family: 'Fraunces', serif;
    font-size: 2.6rem;
    font-weight: 600;
    color: #E8E4D9;
    margin-bottom: 0;
    line-height: 1.1;
}

.hero-eyebrow {
    font-family: 'Inter', sans-serif;
    font-size: 0.78rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #D4A24C;
    margin-bottom: 0.4rem;
}

.hero-sub {
    color: #6B8F71;
    font-size: 1rem;
    margin-top: 0.4rem;
    margin-bottom: 2rem;
}

div[data-testid="stNumberInput"] label, div[data-testid="stSelectbox"] label {
    color: #E8E4D9 !important;
    font-weight: 500;
    font-size: 0.9rem;
}

div[data-testid="stNumberInput"] input, div[data-baseweb="select"] {
    background-color: #1A2B20 !important;
    color: #E8E4D9 !important;
    border: 1px solid #2E4233 !important;
    border-radius: 8px !important;
}

.stButton button {
    background-color: #D4A24C;
    color: #0F1B14;
    font-weight: 600;
    border: none;
    border-radius: 8px;
    padding: 0.6rem 2rem;
    font-size: 0.95rem;
    width: 100%;
    margin-top: 0.5rem;
    transition: background-color 0.15s ease;
}

.stButton button:hover {
    background-color: #E8B968;
    color: #0F1B14;
}

.price-card {
    background-color: #1A2B20;
    border: 1px solid #2E4233;
    border-left: 4px solid #C45B3E;
    border-radius: 10px;
    padding: 1.8rem 2rem;
    margin-top: 1.5rem;
}

.price-label {
    font-size: 0.78rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #6B8F71;
    margin-bottom: 0.3rem;
}

.price-value {
    font-family: 'Fraunces', serif;
    font-size: 2.8rem;
    font-weight: 600;
    color: #C45B3E;
    line-height: 1;
}

.price-meta {
    color: #6B8F71;
    font-size: 0.85rem;
    margin-top: 0.5rem;
}

.section-divider {
    border-top: 1px solid #2E4233;
    margin: 2.5rem 0 1.5rem 0;
}

.section-label {
    font-family: 'Fraunces', serif;
    font-size: 1.3rem;
    color: #E8E4D9;
    margin-bottom: 0.8rem;
}

div[data-testid="stExpander"] {
    background-color: #1A2B20;
    border: 1px solid #2E4233;
    border-radius: 8px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #2E4233;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ── Hero ─────────────────────────────────────────────────
st.markdown('<div class="hero-eyebrow">Kenya · Real Estate Intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">What\'s a home like<br>this actually worth?</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Trained on 905 real listings scraped from the Kenyan market — '
    'tell us the basics, get an instant estimate.</div>',
    unsafe_allow_html=True
)

with st.expander("ℹ️  About this model & its limitations"):
    st.write("""
    This model was trained on 905 property listings scraped from BuyRentKenya,
    using only **bedrooms, bathrooms, and location** as features.

    **Current performance:** R² ≈ 0.52 — explains about half of price variation.

    **Known limitations**
    - No square footage or land size
    - No property condition, age, or finishes
    - No amenities (pool, garden, security, parking)
    - Limited to listings live on BuyRentKenya at scrape time

    Built as an end-to-end portfolio project — scraping → cleaning → modeling →
    deployment — not a production-grade valuation tool.
    """)

# ── Load model & data ────────────────────────────────────
model = joblib.load("models/model.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")
df_clean = pd.read_csv("data/listings_clean.csv")

location_columns = [col for col in feature_columns if col.startswith("loc_")]
locations = sorted([col.replace("loc_", "") for col in location_columns])

# ── Inputs ───────────────────────────────────────────────
st.markdown('<div class="section-label">The property</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=4)
with col2:
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=10, value=4)

location = st.selectbox("Location", locations)

estimate = st.button("Estimate price")

# ── Prediction ───────────────────────────────────────────
if estimate:
    input_data = pd.DataFrame([[0] * len(feature_columns)], columns=feature_columns)
    input_data["bedrooms"] = bedrooms
    input_data["bathrooms"] = bathrooms
    location_col = f"loc_{location}"
    if location_col in input_data.columns:
        input_data[location_col] = 1

    predicted_price = model.predict(input_data)[0]

    st.markdown(f"""
    <div class="price-card">
        <div class="price-label">Estimated price</div>
        <div class="price-value">KES {predicted_price:,.0f}</div>
        <div class="price-meta">{bedrooms} bed · {bathrooms} bath · {location}</div>
    </div>
    """, unsafe_allow_html=True)

    # SHAP explanation
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Why this number?</div>', unsafe_allow_html=True)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)

    fig, ax = plt.subplots(figsize=(10, 2.8))
    fig.patch.set_facecolor("#0F1B14")
    shap.force_plot(
        explainer.expected_value,
        shap_values[0],
        input_data.iloc[0],
        matplotlib=True,
        show=False
    )
    st.pyplot(fig, use_container_width=True)
    plt.close()

    # Similar listings
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-label">Similar listings nearby</div>', unsafe_allow_html=True)

    similar = df_clean[df_clean["location"] == location]
    if len(similar) > 0:
        st.write(f"{len(similar)} other listings found in **{location}**")
        m1, m2 = st.columns(2)
        with m1:
            st.metric("Average price", f"KES {similar['price'].mean():,.0f}")
        with m2:
            st.metric("Price range", f"{similar['price'].min()/1e6:.0f}M – {similar['price'].max()/1e6:.0f}M")
        st.dataframe(
            similar[["price", "bedrooms", "bathrooms"]].sort_values("price"),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.write(f"No other listings found in {location} — it's grouped under *Other* in our model.")
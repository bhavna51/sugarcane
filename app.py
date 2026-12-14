# app.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import numpy as np
import joblib
from PIL import Image
import os

# Optional NLP import (TextBlob). We try to import but keep a safe fallback.
try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except Exception:
    TEXTBLOB_AVAILABLE = False

# --- Page config & simple theme ---
st.set_page_config(page_title="Sugarcane Data & Disease Dashboard", layout="wide")
st.markdown("""
    <style>
    /* soft agricultural background */
    body {
        background-color: #f8fff4;
    }
    </style>
""", unsafe_allow_html=True)

# --- CONFIG ---
MODEL_PATH = "sugarcane_leaf_model.pkl"
CLASS_NAMES = ["Healthy", "Mosaic", "Redrot", "Rust", "Yellow"]

# --- Knowledge Base for Disease Information ---
disease_info = {
    "redrot": {
        "name": "Red Rot Disease",
        "cause": "Caused by the fungus *Colletotrichum falcatum*.",
        "symptoms": "Reddish discoloration inside the stem, foul odor, and drying of the cane top.",
        "prevention": "Use disease-resistant varieties, improve drainage, and remove infected canes."
    },
    "mosaic": {
        "name": "Mosaic Disease",
        "cause": "Caused by a virus transmitted by aphids.",
        "symptoms": "Mottled yellow-green patterns on leaves, reduced sugar content, and stunted growth.",
        "prevention": "Control aphid population, destroy infected plants, and use virus-free planting material."
    },
    "rust": {
        "name": "Rust Disease",
        "cause": "Caused by the fungus *Puccinia melanocephala*.",
        "symptoms": "Orange or brown pustules on leaf surfaces, premature leaf drying, and yield loss.",
        "prevention": "Use resistant varieties and apply fungicides as needed."
    },
    "yellow": {
        "name": "Yellow Leaf Disease",
        "cause": "Caused by phytoplasma infection spread by leafhoppers.",
        "symptoms": "Yellowing of leaves starting from midrib, delayed maturity, and low sucrose content.",
        "prevention": "Use clean seed material and control leafhopper vectors."
    },
    "healthy": {
        "name": "Healthy Leaf",
        "cause": "No disease present.",
        "symptoms": "Green, upright leaves with no spots or discoloration.",
        "prevention": "Maintain good soil health and proper irrigation."
    }
}

# --- Local paths for sample images (put your images in images/ folder) ---
disease_images = {
    "redrot": "images/healthy leaf.jpeg",
    "mosaic": "images/mosaic.jpeg",
    "rust": "images/rust.jpeg",
    "yellow": "images/yellow leaf.jpeg",
    "healthy": "images/healthy leaf.jpeg"
}

# --- Load Dataset ---
@st.cache_data
def load_data():
    return pd.read_csv("sugarcane_quality_dataset.csv")

df = load_data()

# --- Load Model ---
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# --- Feature Extraction for Image ---
def extract_features(img):
    img = np.array(img)
    img = cv2.resize(img, (128, 128))
    hist = cv2.calcHist([img], [0,1,2], None, [8,8,8], [0,256,0,256,0,256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

# --- Sidebar Menu ---
menu = st.sidebar.radio(
    "📌 Choose a Feature",
    ["📊 Data Overview", "📈 Graphs & Analysis", "🍬 Sucrose Calculator", 
     "🌿 Leaf Disease Detection", "💬 Disease Info Chatbot"]
)

st.title("🌱 Sugarcane Data & Disease Dashboard")
st.write("An integrated platform for analyzing sugarcane data and detecting leaf diseases.")

# --- Data Overview ---
if menu == "📊 Data Overview":
    st.subheader("Dataset Preview")
    st.dataframe(df.head())
    st.subheader("Basic Info")
    st.write(df.describe())
    st.subheader("Category Counts")
    st.write(df['Variety'].value_counts())

# --- Graphs & Analysis ---
elif menu == "📈 Graphs & Analysis":
    st.subheader("Graphs and Visualizations")
    graph_type = st.selectbox("Select Graph",
        ["Variety Distribution",
         "Soil Type Distribution",
         "Fertilizer Type Distribution",
         "Quality Distribution",
         "Age vs Sucrose%",
         "Weight vs Sucrose%"]
    )
    if graph_type == "Variety Distribution":
        fig, ax = plt.subplots()
        sns.countplot(x="Variety", data=df, ax=ax)
        st.pyplot(fig)
    elif graph_type == "Soil Type Distribution":
        fig, ax = plt.subplots()
        sns.countplot(x="Soil_type", data=df, ax=ax)
        st.pyplot(fig)
    elif graph_type == "Fertilizer Type Distribution":
        fig, ax = plt.subplots()
        sns.countplot(x="Fertilizer_type", data=df, ax=ax)
        st.pyplot(fig)
    elif graph_type == "Quality Distribution":
        fig, ax = plt.subplots()
        sns.countplot(x="Quality", data=df, ax=ax)
        st.pyplot(fig)
    elif graph_type == "Age vs Sucrose%":
        fig, ax = plt.subplots()
        sns.scatterplot(x="Age_months", y="Sucrose_percent", hue="Variety", data=df, ax=ax)
        st.pyplot(fig)
    elif graph_type == "Weight vs Sucrose%":
        fig, ax = plt.subplots()
        sns.scatterplot(x="Weight_per_bundle_kg", y="Sucrose_percent", hue="Variety", data=df, ax=ax)
        st.pyplot(fig)

# --- Sucrose Calculator ---
elif menu == "🍬 Sucrose Calculator":
    st.subheader("Sucrose Production Calculator")
    variety = st.selectbox("Select Variety", df["Variety"].unique())
    weight = st.number_input("Enter Total Weight (kg)", min_value=1, value=100)
    avg_sucrose = df[df["Variety"] == variety]["Sucrose_percent"].mean()
    total_sucrose = weight * (avg_sucrose / 100)
    st.success(f"Variety: {variety}")
    st.write(f"Average Sucrose % = {avg_sucrose:.2f}%")
    st.write(f"Total Sucrose from {weight} kg sugarcane ≈ **{total_sucrose:.2f} kg**")

# --- Leaf Disease Detection ---
elif menu == "🌿 Leaf Disease Detection":
    st.subheader("Sugarcane Leaf Disease Detection (ML)")
    uploaded_file = st.file_uploader("Upload a leaf image", type=["jpg", "png", "jpeg"])
    if uploaded_file is not None:
        img = Image.open(uploaded_file)
        st.image(img, caption="Uploaded Image", use_column_width=True)
        if st.button("Predict"):
            features = extract_features(img)
            pred = model.predict([features])[0]
            confidence = np.max(model.predict_proba([features]))
            st.success(f"🌿 Predicted: **{CLASS_NAMES[pred]}** (Confidence: {confidence:.2f})")

# --- Disease Information Chatbot ---
elif menu == "💬 Disease Info Chatbot":
    st.subheader("🧠 Sugarcane Disease Information Chatbot")
    st.write("Ask me about sugarcane diseases like *Red Rot*, *Mosaic*, *Rust*, *Yellow Leaf*, or *Healthy Leaves*.")

    if not TEXTBLOB_AVAILABLE:
        st.info("Tip: install 'textblob' for better question understanding (pip install textblob).")

    user_query = st.text_input("💬 Type your question here:")
    if user_query:
        query = user_query.lower()

        # Try to extract noun keywords using TextBlob, else fallback to empty list
        keywords = []
        if TEXTBLOB_AVAILABLE:
            try:
                keywords = [w.lower() for w, tag in TextBlob(user_query).tags if tag.startswith('NN')]
            except Exception:
                keywords = []

        found = False
        for key, details in disease_info.items():
            if key in query or key in keywords:
                found = True
                st.success(f"🌿 **{details['name']}**")
                st.write(f"**Cause:** {details['cause']}")
                st.write(f"**Symptoms:** {details['symptoms']}")
                st.write(f"**Prevention:** {details['prevention']}")

                # show disease image if available
                img_path = disease_images.get(key)
                if img_path and os.path.exists(img_path):
                    st.image(img_path, caption=details['name'], use_column_width=True)
                else:
                    if img_path:
                        st.info(f"Disease image not found at: `{img_path}`. Place an image there to show it.")
                break

        if not found:
            st.warning("❓ Sorry, I don't have information about that disease yet. Try asking about Red Rot, Mosaic, Rust, or Yellow Leaf.")

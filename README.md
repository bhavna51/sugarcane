# 🌱 Sugarcane Data & Disease Dashboard

An integrated machine learning and data analytics platform for sugarcane quality analysis, sucrose production estimation, and sugarcane leaf disease detection.

## 📌 Project Overview

The **Sugarcane Data & Disease Dashboard** is a Python-based web application developed using Streamlit. It combines data analysis, interactive visualizations, machine learning, and disease information into a single platform.

The application helps users explore sugarcane quality data, understand different agricultural parameters, estimate sucrose production, and identify possible diseases from uploaded sugarcane leaf images.

## ✨ Key Features

### 1. 📊 Data Overview
- Displays a preview of the sugarcane quality dataset.
- Provides statistical summaries of numerical attributes.
- Shows the distribution of different sugarcane varieties.

### 2. 📈 Graphs & Data Analysis
Provides interactive visualizations to understand the dataset:

- Variety Distribution
- Soil Type Distribution
- Fertilizer Type Distribution
- Quality Distribution
- Age vs. Sucrose Percentage
- Weight vs. Sucrose Percentage

Visualizations are generated using Matplotlib and Seaborn.

### 3. 🍬 Sucrose Production Calculator
- Allows users to select a sugarcane variety.
- Accepts the total sugarcane weight in kilograms.
- Calculates the average sucrose percentage using the dataset.
- Estimates the total sucrose production.

**Formula:**

`Total Sucrose = Total Sugarcane Weight × (Average Sucrose Percentage / 100)`

### 4. 🌿 Sugarcane Leaf Disease Detection
- Allows users to upload sugarcane leaf images.
- Extracts image features using OpenCV.
- Uses a trained machine learning model to predict the disease class.
- Displays the predicted disease and prediction confidence.

**Supported Classes:**
- Healthy
- Mosaic
- Red Rot
- Rust
- Yellow Leaf

### 5. 💬 Disease Information Chatbot
- Provides information about common sugarcane diseases.
- Uses keyword matching and optional TextBlob-based keyword extraction.
- Displays disease causes, symptoms, and prevention methods.
- Shows relevant disease images when available.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Dataset handling and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| OpenCV | Image preprocessing and feature extraction |
| Scikit-learn | Machine learning model support |
| Joblib / Pickle | Model loading |
| Pillow (PIL) | Image handling |
| TextBlob | Optional keyword extraction |

## 📂 Project Structure

```text
Sugarcane/
│
├── app.py
├── predict.py
├── train.py
├── train_model.py
│
├── sugarcane_quality_dataset.csv
├── sugarcane_leaf_model.pkl
├── sugarcane_leaf_disease_model.pkl
│
├── requirements.txt
│
├── images/
│   ├── healthy leaf.jpeg
│   ├── mosaic.jpeg
│   ├── red rot sugarcane.jpeg
│   ├── rust.jpeg
│   └── yellow leaf.jpeg
│
└── data/
    ├── Rust/
    └── Yellow/
```

## ⚙️ Installation & Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/bhavna51/sugarcane.git
```

### Step 2: Navigate to the Project Directory

```bash
cd sugarcane
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows:**

```powershell
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

`http://localhost:8501`

## 🧠 Machine Learning Workflow

The leaf disease detection module follows this workflow:

1. User uploads a sugarcane leaf image.
2. The image is loaded and resized to 128 × 128 pixels.
3. Color histogram features are extracted using OpenCV.
4. Extracted features are passed to the trained machine learning model.
5. The model predicts the corresponding disease class.
6. The application displays the predicted class and confidence score.

## 🎯 Project Objectives

- Simplify sugarcane quality data analysis.
- Provide visual insights into agricultural parameters.
- Estimate sucrose production based on variety and weight.
- Identify common sugarcane leaf diseases using machine learning.
- Provide accessible information about disease causes, symptoms, and prevention.

## 🚀 Future Enhancements

- Improve disease detection accuracy with a larger and more diverse dataset.
- Add more sugarcane disease categories.
- Integrate weather and soil condition analysis.
- Enhance the chatbot with NLP-based question understanding.
- Add downloadable reports for data analysis and predictions.
- Deploy the application on a cloud platform.

## 👩‍💻 Author

**Bhavna Datal**

GitHub:https://github.com/bhavna51

---


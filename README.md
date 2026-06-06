 🔭 AI-Based Stellar Object Classification

**M.Sc. Data Science (First Year) — Minor Project**
**Savitribai Phule Pune University, Pune | May 2026**

## 📌 About

An intelligent, interactive web application that classifies celestial objects — **Galaxies, Stars, Quasars, Black Holes, and Nebulae** — using both tabular astronomical data and astrophysical images.

This is the **first project in this domain** to combine Machine Learning, Deep Learning (CNN), Explainable AI (SHAP), and NASA API integration into a single interactive Streamlit UI.

---

## 🌟 Key Features

| Feature | Description |
|---------|-------------|
| 📊 **Tabular Prediction** | Enter astronomical parameters → ML model predicts Galaxy / Star / QSO |
| 🖼️ **Image Prediction** | Upload astrophysical image → CNN classifies the object |
| 🧠 **SHAP Explainability** | See exactly which features influenced each prediction |
| 📈 **Feature Exploration** | Interactive distribution plots per class |
| 🔗 **Correlation Analysis** | Heatmap + pairwise scatter plots |
| ⭐ **Feature Importance** | Ranked importance of all astronomical features |
| 🌍 **NASA APOD** | Live NASA Astronomy Picture of the Day |
| 📰 **NASA Live News** | Real-time space news feed |

---

## 🤖 Models Used

### Machine Learning (Tabular Data)
| Model | Accuracy |
|-------|----------|
| 🏆 Random Forest | **97.89%** |
| XGBoost | 97.68% |
| Decision Tree | 96.39% |
| Logistic Regression | 95.50% |

### Deep Learning (Image Data)
| Model | Classes |
|-------|---------|
| CNN (4 Conv Layers) | Galaxy, Star, Quasar, Black Hole, Nebula + more |

---

## 📁 Project Structure
AI-Stellar-Object-Classification/
├── stellar_app.py              # Main Streamlit application
├── requirements.txt            # Python dependencies
├── star_classification1.csv    # SDSS tabular dataset (100K records)
├── stellar_cnn_model.h5        # Pre-trained CNN model (auto-generated)
├── astro_dataset_maxia/        # Astrophysical image dataset
│   ├── training/
│   ├── validation/
│   └── test/
└── README.md

---
---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/shinderiya1912-create/AI_Based_Stellar_Classification.git
cd AI_Based_Stellar_Classification
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run stellar_app.py
```

App opens at **http://localhost:8501**

---

## 📦 Requirements
streamlit
scikit-learn
xgboost
shap
pandas
numpy
matplotlib
seaborn
plotly
pillow
requests
tensorflow

---
---

## 📊 Dataset

| Dataset | Source | Records |
|---------|--------|---------|
| Tabular (SDSS Stellar) | [Kaggle](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17) | 100,000 |
| Image (Astrophysical Objects) | [Kaggle - EngEddy](https://www.kaggle.com/datasets/engeddy/astrophysical-objects-image-dataset) | Multiple classes |

**Most Important Feature:** Redshift (63% importance) — key distinguisher between Stars, Galaxies & Quasars.

---

## 🧠 Explainable AI — SHAP

Unlike traditional black-box models, our system uses **SHAP (SHapley Additive Explanations)** to explain every prediction:
- Which features pushed the prediction UP or DOWN
- Feature contribution scores for each input
- Global feature importance across the entire dataset

---

## 🌐 NASA API Integration

- **APOD** — NASA Astronomy Picture of the Day with scientific description
- **Live News** — Real-time space news via SpaceFlightNews API

> Get your free NASA API key at [api.nasa.gov](https://api.nasa.gov) and replace `NASA_API_KEY` in `stellar_app.py`

---

## 🖥️ App Pages
🏠 Home               → Overview, stats, mode selector, object gallery
📊 Tabular Prediction  → Input params → predict → SHAP analysis
🖼️ Image Prediction    → Upload image → CNN classify → confidence scores
🌍 NASA APOD           → Live astronomy picture of the day
📰 NASA Live News      → Latest space news
🔍 Explore More        → Feature exploration, correlation, importance viewer
---

---

## 📜 Copyright

© 2026 **Riya Shinde & Kunal Maid** | Savitribai Phule Pune University, Pune  
All rights reserved. Unauthorized reproduction or replication of this project is strictly prohibited.

This project was developed as a **Minor Project** for M.Sc. Data Science (First Year) under the guidance of **Dr. Manisha Bharati**, Department of Technology, Savitribai Phule Pune University.

---



Made with ❤️ and ☕ by Riya Shinde & Kunal Maid

⭐ **Star this repo if you found it helpful!**


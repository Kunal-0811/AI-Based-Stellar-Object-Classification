"""
╔══════════════════════════════════════════════════════════════════╗
║     AI-BASED STELLAR OBJECT CLASSIFICATION                       ║                                                             ║
╚══════════════════════════════════════════════════════════════════╝

REQUIREMENTS — install before running:
    pip install streamlit scikit-learn xgboost shap plotly
                matplotlib seaborn pandas numpy pillow requests

HOW TO RUN:
    streamlit run stellar_app.py

IMAGE DATASET:
    Download from Kaggle → "astrophysical-objects-image-dataset" by EngEddy
    Extract so that the folder structure is:
        dataset/
          Galaxy/  Star/  Quasar/  Black Hole/  Nebula/
    Put the 'dataset' folder in the same directory as this script.

TABULAR DATASET:
    Place 'star_classification1.csv' in the same directory as this script.

NASA API KEY:
    Get a free key from https://api.nasa.gov
    Replace NASA_API_KEY below with your key (or keep "DEMO_KEY" for limited use).
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import os, io, warnings, requests, json
from datetime import datetime

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from PIL import Image

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

try:
    from xgboost import XGBClassifier
    XGBOOST_OK = True
except ImportError:
    XGBOOST_OK = False

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_OK = True
except ImportError:
    PLOTLY_OK = False

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
NASA_API_KEY = "lHWLUl1whQWCcQ8tvpJ5zN31IygbW5p2EEWij66q"   # ← Replace with your free key from api.nasa.gov

FEATURES      = ["alpha", "delta", "u", "g", "r", "i", "z", "redshift"]
TARGET        = "class"
CLASS_LABELS  = ["GALAXY", "STAR", "QSO"]
IMAGE_CLASSES = ["Galaxy", "Star", "Quasar", "Black Hole", "Nebula"]
IMG_SIZE      = (224, 224)

MODEL_ACCURACIES = {           # From dissertation; used for display
    "Random Forest":     97.89,
    "XGBoost":           97.68,
    "Decision Tree":     96.39,
    "Logistic Regression": 95.50,
}

CLASS_INFO = {
    # ── Tabular model classes ──────────────────────────────────────────────
    "GALAXY": {
        "icon": "🌌",
        "description": ("A galaxy is a massive system of stars, stellar remnants, "
                        "interstellar gas, dust, dark matter, and energy bound together "
                        "by gravity. Galaxies range from dwarfs with a few hundred "
                        "million stars to giants with 100 trillion stars."),
        "examples": "Milky Way, Andromeda, Sombrero Galaxy",
        "color": "#4FC3F7",
    },
    "STAR": {
        "icon": "⭐",
        "description": ("A star is a luminous spheroid of plasma held together by "
                        "self-gravity. The nearest star to Earth is the Sun. Stars "
                        "generate light and heat from nuclear fusion reactions in their cores."),
        "examples": "Sun, Sirius, Betelgeuse, Proxima Centauri",
        "color": "#FFD54F",
    },
    "QSO": {
        "icon": "✨",
        "description": ("A Quasar (Quasi-Stellar Object) is an extremely luminous active "
                        "galactic nucleus powered by a supermassive black hole. Quasars "
                        "are the brightest objects in the universe and can outshine entire galaxies."),
        "examples": "3C 273, APM 08279+5255, TON 618",
        "color": "#CE93D8",
    },
    # ── Image CNN classes ──────────────────────────────────────────────────
    "Galaxy": {
        "icon": "🌌",
        "description": ("Galaxies are vast collections of stars, gas, and dust. "
                        "They come in spiral, elliptical, and irregular shapes. "
                        "There are an estimated 2 trillion galaxies in the observable universe."),
        "examples": "Milky Way, Andromeda, Sombrero Galaxy",
        "color": "#4FC3F7",
    },
    "Black Hole": {
        "icon": "🕳️",
        "description": ("A black hole is a region of spacetime where gravity is so strong "
                        "that nothing — not even light — can escape. They form from the "
                        "remnants of massive stars after supernova explosions."),
        "examples": "Sagittarius A*, M87*, Cygnus X-1",
        "color": "#B0BEC5",
    },
    "Nebula": {
        "icon": "🔭",
        "description": ("A nebula is a giant cloud of dust and gas in space. Some nebulae "
                        "are regions where new stars are being formed. Others are the "
                        "remnants of dying stars."),
        "examples": "Orion Nebula, Crab Nebula, Eagle Nebula",
        "color": "#80CBC4",
    },
    "Quasar": {
        "icon": "✨",
        "description": ("Quasars are the most energetic and distant objects in the universe, "
                        "powered by supermassive black holes at the centres of galaxies. "
                        "They can outshine entire galaxies containing billions of stars."),
        "examples": "3C 273, APM 08279+5255, TON 618",
        "color": "#CE93D8",
    },
    "Star": {
        "icon": "⭐",
        "description": ("A star is a luminous ball of plasma held together by gravity. "
                        "Stars generate energy through nuclear fusion — converting hydrogen "
                        "into helium in their cores, releasing enormous amounts of energy."),
        "examples": "Sun, Sirius, Betelgeuse, Proxima Centauri",
        "color": "#FFD54F",
    },
    "asteroid": {
        "icon": "🪨",
        "description": ("An asteroid is a rocky, airless body that orbits the Sun. "
                        "Most asteroids are found in the Asteroid Belt between Mars and Jupiter. "
                        "They are remnants from the early formation of our solar system about 4.6 billion years ago."),
        "examples": "Ceres, Vesta, Eros, Apophis, Bennu",
        "color": "#A1887F",
    },
    "Asteroid": {
        "icon": "🪨",
        "description": ("An asteroid is a rocky, airless body that orbits the Sun. "
                        "Most asteroids are found in the Asteroid Belt between Mars and Jupiter. "
                        "They are remnants from the early formation of our solar system about 4.6 billion years ago."),
        "examples": "Ceres, Vesta, Eros, Apophis, Bennu",
        "color": "#A1887F",
    },
    "planet": {
        "icon": "🪐",
        "description": ("A planet is a large celestial body that orbits a star, has enough "
                        "mass for gravity to make it roughly spherical, and has cleared the "
                        "neighbourhood around its orbit."),
        "examples": "Earth, Mars, Jupiter, Saturn, Neptune",
        "color": "#81C784",
    },
    "Planet": {
        "icon": "🪐",
        "description": ("A planet is a large celestial body that orbits a star, has enough "
                        "mass for gravity to make it roughly spherical, and has cleared the "
                        "neighbourhood around its orbit."),
        "examples": "Earth, Mars, Jupiter, Saturn, Neptune",
        "color": "#81C784",
    },
    "moon": {
        "icon": "🌙",
        "description": ("A moon (natural satellite) is a celestial body that orbits a planet. "
                        "Our Moon orbits Earth at an average distance of 384,400 km. "
                        "Some planets like Jupiter and Saturn have dozens of moons."),
        "examples": "Earth's Moon, Titan (Saturn), Europa (Jupiter), Phobos (Mars)",
        "color": "#CFD8DC",
    },
    "Moon": {
        "icon": "🌙",
        "description": ("A moon (natural satellite) is a celestial body that orbits a planet. "
                        "Our Moon orbits Earth at an average distance of 384,400 km. "
                        "Some planets like Jupiter and Saturn have dozens of moons."),
        "examples": "Earth's Moon, Titan (Saturn), Europa (Jupiter), Phobos (Mars)",
        "color": "#CFD8DC",
    },
    "comet": {
        "icon": "☄️",
        "description": ("A comet is an icy body that releases gas or dust when passing close "
                        "to the Sun. The heat causes the ice to vaporize, forming a glowing "
                        "coma and tail that can stretch millions of kilometres."),
        "examples": "Halley's Comet, Comet Hale-Bopp, Comet NEOWISE",
        "color": "#80DEEA",
    },
    "Comet": {
        "icon": "☄️",
        "description": ("A comet is an icy body that releases gas or dust when passing close "
                        "to the Sun. The heat causes the ice to vaporize, forming a glowing "
                        "coma and tail that can stretch millions of kilometres."),
        "examples": "Halley's Comet, Comet Hale-Bopp, Comet NEOWISE",
        "color": "#80DEEA",
    },
}

def get_class_info(pred_class):
    """Get class info with smart case-insensitive fallback."""
    if pred_class in CLASS_INFO:
        return CLASS_INFO[pred_class]
    # Try title case
    if pred_class.title() in CLASS_INFO:
        return CLASS_INFO[pred_class.title()]
    # Try lower case key match
    for key in CLASS_INFO:
        if key.lower() == pred_class.lower():
            return CLASS_INFO[key]
    # Return a generic entry
    return {
        "icon": "🌠",
        "description": f"{pred_class} is a fascinating astrophysical object detected by our CNN model.",
        "examples": "Various objects in our universe",
        "color": "#4FC3F7",
    }

# ── Streamlit Page Setup ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Stellar Object Classification",
    page_icon="🔭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Dark space theme */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0a1a 0%, #0d1b2a 50%, #0a0a1a 100%);
    color: #e0e0e0;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #1a1a3e 100%);
}
.main-title {
    font-size: 2.5rem;
    font-weight: 800;
    background: linear-gradient(90deg, #4FC3F7, #CE93D8, #FFD54F);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    margin-bottom: 0.2rem;
}
.sub-title {
    text-align: center;
    color: #9E9E9E;
    font-size: 0.95rem;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
    backdrop-filter: blur(10px);
}
.prediction-box {
    background: linear-gradient(135deg, rgba(79,195,247,0.15), rgba(206,147,216,0.15));
    border: 2px solid #4FC3F7;
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    margin: 1rem 0;
}
.prediction-label {
    font-size: 2rem;
    font-weight: 800;
    color: #4FC3F7;
}
.confidence-bar-outer {
    background: rgba(255,255,255,0.1);
    border-radius: 8px;
    height: 20px;
    margin: 8px 0;
    overflow: hidden;
}
.info-box {
    background: rgba(255,255,255,0.04);
    border-left: 4px solid #4FC3F7;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
}
.section-header {
    font-size: 1.4rem;
    font-weight: 700;
    color: #4FC3F7;
    margin: 1.5rem 0 0.8rem;
    border-bottom: 1px solid rgba(79,195,247,0.3);
    padding-bottom: 0.3rem;
}
.nav-btn {
    width: 100%;
    padding: 1rem;
    margin: 0.3rem 0;
    border-radius: 10px;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
}
.stButton>button {
    background: linear-gradient(135deg, #1565C0, #4A148C);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.5rem;
    font-weight: 600;
    width: 100%;
    transition: all 0.3s;
}
.stButton>button:hover {
    background: linear-gradient(135deg, #1976D2, #6A1B9A);
    transform: translateY(-2px);
    box-shadow: 0 4px 15px rgba(79,195,247,0.4);
}
.stSlider > div { color: #e0e0e0 !important; }
.stSelectbox > div { color: #e0e0e0 !important; }
div[data-testid="stMetricValue"] { color: #4FC3F7 !important; font-size: 1.8rem !important; }
div[data-testid="stMetricLabel"] { color: #9E9E9E !important; }
h2, h3 { color: #e0e0e0 !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# DATA & MODEL LOADING (cached)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_tabular_data(path="star_classification1.csv"):
    df = pd.read_csv(path)
    df = df[FEATURES + [TARGET]].dropna()
    return df

@st.cache_resource(show_spinner=False)
def train_models(df):
    X = df[FEATURES]
    y = df[TARGET]
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    models = {}
    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    models["Random Forest"] = rf
    # XGBoost
    if XGBOOST_OK:
        xgb = XGBClassifier(n_estimators=150, random_state=42,
                             use_label_encoder=False, eval_metric="mlogloss")
        xgb.fit(X_train, y_train)
        models["XGBoost"] = xgb
    # Decision Tree
    dt = DecisionTreeClassifier(max_depth=15, random_state=42)
    dt.fit(X_train, y_train)
    models["Decision Tree"] = dt
    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    models["Logistic Regression"] = lr

    results = {}
    for name, m in models.items():
        preds = m.predict(X_test)
        results[name] = {
            "accuracy": accuracy_score(y_test, preds) * 100,
            "report": classification_report(y_test, preds,
                                            target_names=le.classes_, output_dict=True),
            "cm": confusion_matrix(y_test, preds),
        }
    return models, scaler, le, X_train, X_test, y_train, y_test, results

@st.cache_resource(show_spinner=False)
def load_cnn_model(dataset_dir="astro_dataset_maxia/training"):
    """
    Loads a CNN model.
    Priority: (1) saved .h5 file, (2) train from dataset/ folder, (3) return None.
    Returns (model, class_names) or (None, IMAGE_CLASSES).
    """
    saved_path = "stellar_cnn_model.h5"

    # ── Detect class names from folder structure ──────────────────────────
    if os.path.isdir(dataset_dir):
        class_names = sorted([
            d for d in os.listdir(dataset_dir)
            if os.path.isdir(os.path.join(dataset_dir, d))
            and not d.startswith(".")
        ])
    else:
        class_names = IMAGE_CLASSES

    # ── Try importing TensorFlow ──────────────────────────────────────────
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models as km
        tf.get_logger().setLevel("ERROR")
    except ImportError:
        return None, class_names   # TF not installed

    # ── Load pre-trained model if it exists ───────────────────────────────
    if os.path.exists(saved_path):
        try:
            model = tf.keras.models.load_model(saved_path)
            return model, class_names
        except Exception:
            pass   # corrupt save — fall through to re-train

    # ── Dataset folder must exist to train ───────────────────────────────
    if not os.path.isdir(dataset_dir) or len(class_names) == 0:
        return None, class_names

    # ── Train CNN from dataset ────────────────────────────────────────────
    try:
        datagen = tf.keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            horizontal_flip=True,
            zoom_range=0.2,
            validation_split=0.2,
        )
        train_gen = datagen.flow_from_directory(
            dataset_dir, target_size=IMG_SIZE, batch_size=32,
            class_mode="categorical", subset="training",
        )
        val_gen = datagen.flow_from_directory(
            dataset_dir, target_size=IMG_SIZE, batch_size=32,
            class_mode="categorical", subset="validation",
        )
        class_names = list(train_gen.class_indices.keys())
        n_classes   = len(class_names)

        model = km.Sequential([
            layers.Input(shape=(*IMG_SIZE, 3)),
            layers.Conv2D(32,  3, activation="relu", padding="same"), layers.MaxPooling2D(),
            layers.Conv2D(64,  3, activation="relu", padding="same"), layers.MaxPooling2D(),
            layers.Conv2D(128, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
            layers.Conv2D(256, 3, activation="relu", padding="same"), layers.MaxPooling2D(),
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(n_classes, activation="softmax"),
        ])
        model.compile(optimizer="adam",
                      loss="categorical_crossentropy",
                      metrics=["accuracy"])
        model.fit(train_gen, validation_data=val_gen, epochs=20, verbose=0)
        model.save(saved_path)
        return model, class_names
    except Exception:
        return None, class_names

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def confidence_bars(probs, class_names, colors=None):
    colors = colors or ["#4FC3F7", "#FFD54F", "#CE93D8", "#80CBC4", "#B0BEC5"]
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor("#0d1b2a")
    ax.set_facecolor("#0d1b2a")
    y_pos = range(len(class_names))
    bars = ax.barh(list(y_pos), probs * 100,
                   color=[colors[i % len(colors)] for i in range(len(class_names))],
                   edgecolor="none", height=0.6)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(class_names, color="#e0e0e0", fontsize=11)
    ax.set_xlabel("Confidence (%)", color="#9E9E9E")
    ax.set_xlim(0, 105)
    ax.tick_params(colors="#9E9E9E")
    ax.spines[:].set_visible(False)
    for bar, p in zip(bars, probs):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{p*100:.1f}%", va="center", color="#e0e0e0", fontsize=10)
    plt.tight_layout()
    return fig

def plot_confusion_matrix(cm, labels):
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.patch.set_facecolor("#0d1b2a")
    ax.set_facecolor("#0d1b2a")
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, linecolor="#1a1a3e")
    ax.set_xlabel("Predicted", color="#9E9E9E")
    ax.set_ylabel("Actual", color="#9E9E9E")
    ax.tick_params(colors="#e0e0e0")
    plt.tight_layout()
    return fig

def plot_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
    elif hasattr(model, "coef_"):
        imps = np.abs(model.coef_).mean(axis=0)
    else:
        return None
    idx = np.argsort(imps)
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor("#0d1b2a")
    ax.set_facecolor("#0d1b2a")
    colors = plt.cm.plasma(np.linspace(0.3, 0.9, len(imps)))
    ax.barh([feature_names[i] for i in idx], imps[idx],
            color=colors, edgecolor="none")
    ax.set_xlabel("Importance", color="#9E9E9E")
    ax.tick_params(colors="#e0e0e0")
    ax.spines[:].set_visible(False)
    plt.tight_layout()
    return fig

def plot_correlation(df):
    corr = df[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#0d1b2a")
    ax.set_facecolor("#0d1b2a")
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="coolwarm", ax=ax, linewidths=0.5,
                linecolor="#1a1a3e", annot_kws={"size": 9})
    ax.tick_params(colors="#e0e0e0")
    plt.tight_layout()
    return fig

def plot_feature_distribution(df, feature):
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#0d1b2a")
    ax.set_facecolor("#0d1b2a")
    palette = {"GALAXY": "#4FC3F7", "STAR": "#FFD54F", "QSO": "#CE93D8"}
    for cls, color in palette.items():
        subset = df[df[TARGET] == cls][feature]
        ax.hist(subset, bins=60, alpha=0.65, label=cls, color=color, edgecolor="none")
    ax.set_xlabel(feature, color="#9E9E9E")
    ax.set_ylabel("Count", color="#9E9E9E")
    ax.tick_params(colors="#e0e0e0")
    ax.spines[:].set_visible(False)
    legend = ax.legend()
    for text in legend.get_texts():
        text.set_color("#e0e0e0")
    legend.get_frame().set_facecolor("#0d1b2a")
    plt.tight_layout()
    return fig

def plot_model_comparison():
    names = list(MODEL_ACCURACIES.keys())
    accs  = list(MODEL_ACCURACIES.values())
    colors = ["#4FC3F7", "#CE93D8", "#FFD54F", "#80CBC4"]
    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#0d1b2a")
    ax.set_facecolor("#0d1b2a")
    bars = ax.bar(names, accs, color=colors, edgecolor="none", width=0.5)
    ax.set_ylim(93, 100)
    ax.set_ylabel("Accuracy (%)", color="#9E9E9E")
    ax.tick_params(colors="#e0e0e0")
    ax.spines[:].set_visible(False)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f"{acc}%", ha="center", color="#e0e0e0", fontsize=10, fontweight="bold")
    plt.xticks(rotation=15)
    plt.tight_layout()
    return fig

def get_nasa_apod():
    try:
        url = f"https://api.nasa.gov/planetary/apod?api_key={NASA_API_KEY}"
        r = requests.get(url, timeout=8)
        return r.json()
    except Exception:
        return None

def get_nasa_news():
    try:
        url = "https://www.nasa.gov/api/2/timeline/?page=1&page_size=8&_format=json"
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
            return r.json().get("results", [])
    except Exception:
        pass
    # fallback to SpaceFlightNews API
    try:
        url = "https://api.spaceflightnewsapi.net/v4/articles/?limit=6"
        r = requests.get(url, timeout=8)
        if r.status_code == 200:
            items = r.json().get("results", [])
            return [{"title": i["title"], "summary": i["summary"],
                     "url": i["url"], "date": i["published_at"][:10]}
                    for i in items]
    except Exception:
        pass
    return []

def predict_image_with_info(img_pil, model, class_names):
    """Predict class of astrophysical image using loaded CNN model."""
    import numpy as np
    img_resized = img_pil.resize(IMG_SIZE)
    arr = np.array(img_resized.convert("RGB")) / 255.0
    arr = np.expand_dims(arr, 0)
    preds = model.predict(arr, verbose=0)[0]
    idx = np.argmax(preds)
    return class_names[idx], preds

def predict_image_heuristic(img_pil):
    """
    Smart multi-feature heuristic fallback when CNN model is not available.
    Uses spatial analysis, texture, color distribution, and dark-region detection
    to correctly identify Black Holes, Galaxies, Stars, Nebulae, and Quasars.
    Handles off-center dark regions (e.g. cropped black hole images).
    """
    img = img_pil.resize((256, 256)).convert("RGB")
    arr = np.array(img) / 255.0
    h, w = arr.shape[:2]

    R, G, B     = arr[:,:,0], arr[:,:,1], arr[:,:,2]
    brightness  = arr.mean()
    mean_r      = R.mean()
    mean_g      = G.mean()
    mean_b      = B.mean()
    std_overall = arr.std()
    bright_map  = arr.mean(axis=2)

    # ── Dark region: works ANYWHERE in image (not just centre)
    very_dark_mask = (R < 0.15) & (G < 0.15) & (B < 0.15)
    dark_frac      = very_dark_mask.mean()

    # ── Warm (orange/yellow) pixels — accretion disk signature
    warm_mask  = (R > 0.3) & (R > B * 1.5) & (R > G * 1.1)
    warm_frac  = warm_mask.mean()

    # ── Combined Black Hole signal: large dark region + warm surround
    has_dark   = dark_frac > 0.15
    has_warm   = warm_frac > 0.08
    hi_contrast= bright_map.std() > 0.15

    # ── Centre-focused signals (Star / Quasar)
    cx, cy   = h // 2, w // 2
    r_small  = h // 8
    Y, X     = np.ogrid[:h, :w]
    cmask    = (X - cx)**2 + (Y - cy)**2 <= r_small**2
    core_b   = arr[cmask].mean() if cmask.any() else brightness
    edge_b   = np.concatenate([arr[0,:], arr[-1,:],
                                arr[:,0], arr[:,-1]]).mean()

    point_src  = (core_b > 0.65) and (edge_b < 0.2) and (brightness < 0.3)
    diffuse    = edge_b > 0.08 and std_overall > 0.12
    blue_dom   = mean_b > mean_r * 1.1 and mean_b > mean_g * 1.05
    multi_col  = std_overall > 0.18 and mean_b > 0.12 and mean_r > 0.10

    # ══ Score each class ══════════════════════════════════════════════════
    scores = {"Galaxy": 0.02, "Star": 0.02, "Quasar": 0.02,
              "Black Hole": 0.02, "Nebula": 0.02}

    # Black Hole — large dark patch + warm/orange accretion glow
    if has_dark and has_warm:
        scores["Black Hole"] += 0.75
    if has_dark and hi_contrast:
        scores["Black Hole"] += 0.20
    if dark_frac > 0.25 and warm_frac > 0.10:
        scores["Black Hole"] += 0.15

    # Star — bright point-source on almost-black background
    if point_src:
        scores["Star"] += 0.60
    if brightness < 0.12 and core_b > 0.5:
        scores["Star"] += 0.20

    # Quasar — very bright compact core, high contrast, often blue-white
    if core_b > 0.8 and brightness < 0.35 and blue_dom:
        scores["Quasar"] += 0.45
    if point_src and blue_dom:
        scores["Quasar"] += 0.25

    # Galaxy — diffuse spread, moderate brightness, no dark+warm combo
    if diffuse and not (has_dark and has_warm):
        scores["Galaxy"] += 0.30
    if blue_dom and 0.1 < brightness < 0.55:
        scores["Galaxy"] += 0.20
    if std_overall > 0.14 and not point_src and not has_dark:
        scores["Galaxy"] += 0.10

    # Nebula — multi-colour diffuse cloud
    if multi_col and diffuse:
        scores["Nebula"] += 0.40
    if mean_b > 0.2 and mean_r > 0.12 and std_overall > 0.14:
        scores["Nebula"] += 0.20

    # ── Softmax → probabilities
    order   = ["Galaxy", "Star", "Quasar", "Black Hole", "Nebula"]
    raw     = np.array([scores[c] for c in order])
    exp_raw = np.exp(raw * 7)
    probs   = exp_raw / exp_raw.sum()

    pred_class = order[int(np.argmax(probs))]
    return pred_class, probs

def shap_bar_chart(shap_vals, feature_names):
    """Matplotlib SHAP-style bar chart (fallback if shap library not installed)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    fig.patch.set_facecolor("#0d1b2a")
    ax.set_facecolor("#0d1b2a")
    colors = ["#F44336" if v > 0 else "#4FC3F7" for v in shap_vals]
    idx = np.argsort(np.abs(shap_vals))
    ax.barh([feature_names[i] for i in idx], shap_vals[idx],
            color=[colors[i] for i in idx], edgecolor="none")
    ax.axvline(0, color="#9E9E9E", linewidth=0.8)
    ax.set_xlabel("SHAP Value (impact on prediction)", color="#9E9E9E")
    ax.tick_params(colors="#e0e0e0")
    ax.spines[:].set_visible(False)
    red_patch  = mpatches.Patch(color="#F44336", label="Pushes prediction UP")
    blue_patch = mpatches.Patch(color="#4FC3F7", label="Pushes prediction DOWN")
    legend = ax.legend(handles=[red_patch, blue_patch],
                       facecolor="#0d1b2a", labelcolor="#e0e0e0")
    plt.tight_layout()
    return fig

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR NAVIGATION  (session_state-driven so Home buttons work)
# ══════════════════════════════════════════════════════════════════════════════

PAGES = ["🏠  Home", "📊  Tabular Prediction", "🖼️  Image Prediction", "🌍  NASA APOD", "📰  NASA Live News", "🔍  Explore More"]

if "active_page" not in st.session_state:
    st.session_state["active_page"] = "🏠  Home"

# Apply any pending navigation request from Home page buttons
if "nav_to" in st.session_state:
    st.session_state["active_page"] = st.session_state.pop("nav_to")

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:1rem 0'>
        <div style='font-size:3rem'>🔭</div>
        <div style='font-size:1.1rem; font-weight:700; color:#4FC3F7'>AI Stellar Classifier</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio(
        "Navigate",
        PAGES,
        index=PAGES.index(st.session_state["active_page"]),
        label_visibility="collapsed",
        key="sidebar_radio",
    )
    st.session_state["active_page"] = page
    st.markdown("---")
    st.markdown("""
    <div style='color:#9E9E9E; font-size:0.78rem; text-align:center'>
        <b>Models Used</b><br>
        Random Forest · XGBoost<br>
        Decision Tree · Logistic Regression<br>CNN (Image)<br><br>
        <b>Best Accuracy</b><br>
        <span style='color:#4FC3F7; font-size:1.1rem'>97.89%</span><br>(Random Forest)<br><br>
        Riya Shinde | Kunal Maid<br>M.Sc. Data Science, 2026 <br>Savitribai Phule Pune University
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 0: HOME
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state["active_page"] == "🏠  Home":
    st.markdown('<div class="main-title">🔭 AI-Based Stellar Object Classification</div>', unsafe_allow_html=True)
    
    # Stats row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="metric-card"><div style="font-size:2rem">🌌</div><div style="font-size:1.6rem;color:#4FC3F7;font-weight:700">3</div><div style="color:#9E9E9E">Object Classes</div></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card"><div style="font-size:2rem">📊</div><div style="font-size:1.6rem;color:#FFD54F;font-weight:700">100K</div><div style="color:#9E9E9E">Training Samples</div></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card"><div style="font-size:2rem">🤖</div><div style="font-size:1.6rem;color:#CE93D8;font-weight:700">97.89%</div><div style="color:#9E9E9E">Best Accuracy</div></div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="metric-card"><div style="font-size:2rem">🧠</div><div style="font-size:1.6rem;color:#80CBC4;font-weight:700">5</div><div style="color:#9E9E9E">AI Models</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Choose mode
    st.markdown('<div class="section-header">Choose Classification Mode</div>', unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        <div class="prediction-box" style="border-color:#FFD54F; cursor:pointer">
            <div style="font-size:3rem">📊</div>
            <div style="font-size:1.3rem; font-weight:700; color:#FFD54F">Tabular Data</div>
            <div style="color:#9E9E9E; margin-top:0.5rem">
                Enter astronomical parameters (alpha, delta, magnitudes, redshift)
                to classify the stellar object using ML models with SHAP explanations.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_b:
        st.markdown("""
        <div class="prediction-box" style="border-color:#CE93D8; cursor:pointer">
            <div style="font-size:3rem">🖼️</div>
            <div style="font-size:1.3rem; font-weight:700; color:#CE93D8">Image Data</div>
            <div style="color:#9E9E9E; margin-top:0.5rem">
                Upload an astrophysical image (galaxy, star, quasar, black hole, nebula)
                and let the CNN model classify it with confidence scores.
            </div>
        </div>
        """, unsafe_allow_html=True)
        

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">About This System</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    This system classifies celestial objects using <b>Machine Learning</b> and <b>Deep Learning</b>.
    It combines tabular SDSS photometric data analysis with CNN-based astrophysical image recognition,
    enhanced by <b>SHAP Explainable AI</b> for transparent predictions and <b>NASA API integration</b>
    for real-time space content.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Celestial Object Gallery</div>', unsafe_allow_html=True)
    gcols = st.columns(5)
    for i, (name, info) in enumerate(list(CLASS_INFO.items())[:5]):
        with gcols[i]:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:2.5rem">{info['icon']}</div>
                <div style="font-weight:700; color:{info['color']}">{name}</div>
                <div style="font-size:0.78rem; color:#9E9E9E; margin-top:0.3rem">{info['examples'].split(',')[0]}</div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: TABULAR PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state["active_page"] == "📊  Tabular Prediction":
    st.markdown('<div class="main-title">📊 Tabular Data Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Enter astronomical parameters to classify the stellar object</div>', unsafe_allow_html=True)

    # Load data & models
    with st.spinner("🔄 Loading dataset and training models (first time only)..."):
        try:
            df = load_tabular_data()
            models, scaler, le, X_train, X_test, y_train, y_test, results = train_models(df)
            data_ok = True
        except FileNotFoundError:
            st.error("⚠️ 'star_classification1.csv' not found. Place it in the same folder as this script.")
            data_ok = False

    if data_ok:
        st.markdown('<div class="section-header">🔭 Input Parameters</div>', unsafe_allow_html=True)

        # Pre-fill examples
        example_templates = {
            "Custom": None,
            "Galaxy Example":  [135.69, 32.49, 23.88, 22.28, 20.40, 19.17, 18.79, 0.635],
            "Star Example":    [338.74, -0.40, 22.14, 23.78, 21.61, 20.50, 19.25, 0.000],
            "Quasar Example":  [144.83, 31.27, 24.78, 22.83, 22.58, 21.17, 21.61, 0.779],
        }
        template = st.selectbox("Load an example", list(example_templates.keys()))

        defaults = example_templates[template] or [135.0, 32.0, 22.0, 21.0, 20.0, 19.0, 18.0, 0.5]

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            alpha    = st.number_input("Alpha (°)", value=float(defaults[0]), format="%.4f",
                                       help="Right ascension angle (0–360°)")
            u_mag    = st.number_input("u magnitude", value=float(defaults[2]), format="%.4f",
                                       help="Ultraviolet filter magnitude")
        with col2:
            delta    = st.number_input("Delta (°)", value=float(defaults[1]), format="%.4f",
                                       help="Declination angle (−90° to +90°)")
            g_mag    = st.number_input("g magnitude", value=float(defaults[3]), format="%.4f",
                                       help="Green filter magnitude")
        with col3:
            r_mag    = st.number_input("r magnitude", value=float(defaults[4]), format="%.4f",
                                       help="Red filter magnitude")
            i_mag    = st.number_input("i magnitude", value=float(defaults[5]), format="%.4f",
                                       help="Near-infrared filter magnitude")
        with col4:
            z_mag    = st.number_input("z magnitude", value=float(defaults[6]), format="%.4f",
                                       help="Infrared filter magnitude")
            redshift = st.number_input("Redshift", value=float(defaults[7]), format="%.6f",
                                       help="Doppler redshift value (0 = local, >0 = moving away)")

        model_choice = st.selectbox("Select ML Model", list(models.keys()))
        selected_model = models[model_choice]

        if st.button("🚀 Predict Stellar Object", key="predict_tab"):
            input_arr = np.array([[alpha, delta, u_mag, g_mag, r_mag, i_mag, z_mag, redshift]])
            input_scaled = scaler.transform(input_arr)
            pred_enc = selected_model.predict(input_scaled)[0]
            pred_class = le.inverse_transform([pred_enc])[0]
            probs = (selected_model.predict_proba(input_scaled)[0]
                     if hasattr(selected_model, "predict_proba") else None)

            info = CLASS_INFO.get(pred_class, {})
            st.markdown(f"""
            <div class="prediction-box">
                <div style="font-size:3rem">{info.get('icon','🌌')}</div>
                <div class="prediction-label">{pred_class}</div>
                <div style="color:#9E9E9E; margin-top:0.5rem">Predicted by {model_choice}</div>
            </div>
            """, unsafe_allow_html=True)

            col_p, col_i = st.columns([1, 1])
            with col_p:
                if probs is not None:
                    st.markdown('<div class="section-header">Confidence Scores</div>', unsafe_allow_html=True)
                    fig_conf = confidence_bars(probs, le.classes_,
                                              ["#4FC3F7", "#FFD54F", "#CE93D8"])
                    st.pyplot(fig_conf, use_container_width=True)
            with col_i:
                st.markdown('<div class="section-header">Object Information</div>', unsafe_allow_html=True)
                st.markdown(f"""
                <div class="info-box">
                    <b style="color:{info.get('color','#4FC3F7')}">{info.get('icon','')} {pred_class}</b><br><br>
                    {info.get('description','')}<br><br>
                    <b>Examples:</b> {info.get('examples','')}
                </div>
                """, unsafe_allow_html=True)

            # SHAP Analysis
            st.markdown('<div class="section-header">🧠 SHAP Explainability Analysis</div>', unsafe_allow_html=True)
            st.markdown(f"*Explaining why the model predicted **{pred_class}***")

            if SHAP_OK:
                try:
                    if hasattr(selected_model, "feature_importances_"):
                        explainer = shap.TreeExplainer(selected_model)
                        shap_values = explainer.shap_values(input_scaled)
                        # Multi-class tree → list of arrays [n_classes][n_samples, n_features]
                        if isinstance(shap_values, list):
                            sv = np.array(shap_values[pred_enc])[0]
                        else:
                            sv = np.array(shap_values)[0]
                    else:
                        explainer = shap.LinearExplainer(selected_model, X_train)
                        shap_values = explainer.shap_values(input_scaled)
                        arr = np.array(shap_values)
                        sv = arr[pred_enc][0] if arr.ndim == 3 else arr[0]

                    fig_shap = shap_bar_chart(sv, FEATURES)
                    st.pyplot(fig_shap, use_container_width=True)
                except Exception as e:
                    # Fallback SHAP-style chart using feature importances
                    if hasattr(selected_model, "feature_importances_"):
                        imps = selected_model.feature_importances_
                        sv = imps * input_scaled[0]
                    elif hasattr(selected_model, "coef_"):
                        sv = selected_model.coef_[pred_enc] * input_scaled[0]
                    else:
                        sv = np.zeros(len(FEATURES))
                    fig_fb = shap_bar_chart(sv, FEATURES)
                    st.pyplot(fig_fb, use_container_width=True)
                    st.caption(f"ℹ️ Feature influence chart (SHAP detail: {str(e)[:80]})")
            else:
                # Compute pseudo-SHAP from model internals
                if hasattr(selected_model, "feature_importances_"):
                    imps = selected_model.feature_importances_
                    sv = imps * input_scaled[0]
                elif hasattr(selected_model, "coef_"):
                    sv = selected_model.coef_[pred_enc] * input_scaled[0]
                else:
                    sv = np.zeros(len(FEATURES))
                fig_fb = shap_bar_chart(sv, FEATURES)
                st.pyplot(fig_fb, use_container_width=True)
                st.info("ℹ️ Install the `shap` library for full SHAP analysis: `pip install shap`")

            # Feature contribution table
            st.markdown("**Feature Contribution Summary**")
            contrib_df = pd.DataFrame({
                "Feature": FEATURES,
                "Your Input": [alpha, delta, u_mag, g_mag, r_mag, i_mag, z_mag, redshift],
                "Scaled Value": input_scaled[0].round(3),
                "Influence": ["🔴 High" if abs(v) > np.percentile(np.abs(sv), 66) else
                              "🟡 Medium" if abs(v) > np.percentile(np.abs(sv), 33) else
                              "🟢 Low" for v in sv]
            })
            st.dataframe(contrib_df, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: IMAGE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state["active_page"] == "🖼️  Image Prediction":
    st.markdown('<div class="main-title">🖼️ Image-Based Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Upload an astrophysical image to classify the celestial object</div>', unsafe_allow_html=True)

    # Load CNN
    with st.spinner("🔄 Loading CNN model..."):
        cnn_model, cnn_classes = load_cnn_model()

    if cnn_model is None:
        dataset_exists = os.path.isdir("dataset") and len([
            d for d in os.listdir("dataset")
            if os.path.isdir(os.path.join("dataset", d)) and not d.startswith(".")
        ]) > 0 if os.path.isdir("dataset") else False

        try:
            import tensorflow as tf
            tf_ok = True
        except ImportError:
            tf_ok = False

        if dataset_exists and not tf_ok:
            st.warning("""
            ⚠️ **Dataset found but TensorFlow not installed.**
            Run: `pip install tensorflow` then restart the app — CNN will train automatically.
            """)
        elif not dataset_exists:
            st.warning("""
            ⚠️ **Dataset folder not found.** Running in heuristic mode.

            To enable full CNN classification:
            1. Download **astrophysical-objects-image-dataset** from Kaggle (by EngEddy)
            2. Extract so you have: `dataset/Galaxy/`, `dataset/Star/`, `dataset/Black Hole/`, etc.
            3. Place the `dataset/` folder in the **same directory** as `stellar_app.py`
            4. Ensure TensorFlow is installed: `pip install tensorflow`
            5. Restart the app — CNN trains automatically and saves as `stellar_cnn_model.h5`
            """)
        else:
            st.warning("⚠️ Could not load CNN model. Running in heuristic mode.")

    uploaded = st.file_uploader(
        "Upload an astrophysical image (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
        help="Best results with clear images of galaxies, stars, quasars, black holes, or nebulae"
    )

    if uploaded:
        img_pil = Image.open(uploaded).convert("RGB")

        col_img, col_result = st.columns([1, 1])
        with col_img:
            st.markdown('<div class="section-header">Uploaded Image</div>', unsafe_allow_html=True)
            st.image(img_pil, use_container_width=True, caption=uploaded.name)
            st.caption(f"Size: {img_pil.size[0]}×{img_pil.size[1]} px")

        with col_result:
            with st.spinner("🧠 Classifying image..."):
                if cnn_model is not None:
                    pred_class, probs = predict_image_with_info(img_pil, cnn_model, cnn_classes)
                    mode_note = "CNN Model"
                else:
                    pred_class, probs = predict_image_heuristic(img_pil)
                    cnn_classes = IMAGE_CLASSES
                    mode_note = "Demo/Heuristic Mode"

            conf = float(probs.max()) * 100
            # Use smart lookup — handles any case variation from CNN class names
            info = get_class_info(pred_class)

            st.markdown('<div class="section-header">Prediction Result</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="prediction-box">
                <div style="font-size:3.5rem">{info.get('icon','🌠')}</div>
                <div class="prediction-label" style="color:{info.get('color','#4FC3F7')}">{pred_class}</div>
                <div style="font-size:1.3rem; color:#FFD54F; font-weight:700; margin-top:0.5rem">
                    {conf:.1f}% Confidence
                </div>
                <div style="color:#9E9E9E; font-size:0.8rem">via {mode_note}</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown('<div class="section-header">About This Object</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div class="info-box">
                {info.get('description','')}<br><br>
                <b>Known examples:</b> {info.get('examples','')}
            </div>
            """, unsafe_allow_html=True)

        # Confidence chart — use actual_classes derived from probs length to avoid shape mismatch
        st.markdown('<div class="section-header">Confidence Scores Across All Classes</div>', unsafe_allow_html=True)
        if len(probs) == len(cnn_classes):
            actual_classes = cnn_classes
        else:
            # probs length doesn't match cnn_classes — build generic labels
            actual_classes = [f"Class {i}" for i in range(len(probs))]
            # Try to label top class with pred_class
            top_idx = int(probs.argmax())
            actual_classes[top_idx] = pred_class
        colors_map = [get_class_info(c).get("color", "#4FC3F7") for c in actual_classes]
        fig_conf = confidence_bars(probs, actual_classes, colors_map)
        st.pyplot(fig_conf, use_container_width=True)

        # Fun facts — covers all possible CNN dataset classes
        st.markdown('<div class="section-header">🌟 Interesting Facts</div>', unsafe_allow_html=True)
        facts = {
            "galaxy":     ["Galaxies can contain anywhere from a few thousand to hundreds of trillions of stars.",
                           "The Milky Way is estimated to be about 100,000 light-years in diameter.",
                           "There are an estimated 2 trillion galaxies in the observable universe."],
            "star":       ["Stars generate energy through nuclear fusion of hydrogen into helium.",
                           "The Sun is a medium-sized star — some stars are 100× larger.",
                           "A neutron star can spin up to 700 times per second."],
            "quasar":     ["Quasars are among the most distant objects ever observed.",
                           "A single quasar can outshine an entire galaxy of 100 billion stars.",
                           "The energy source of a quasar is a supermassive black hole."],
            "black hole": ["Nothing can escape a black hole once past the event horizon.",
                           "Supermassive black holes exist at the centers of most large galaxies.",
                           "The first image of a black hole was captured by the Event Horizon Telescope in 2019."],
            "nebula":     ["Nebulae are stellar nurseries — birthplaces of new stars.",
                           "The Orion Nebula is visible to the naked eye as a fuzzy star.",
                           "Planetary nebulae form when a star like our Sun dies."],
            "asteroid":   ["Most asteroids are found in the Asteroid Belt between Mars and Jupiter.",
                           "The largest asteroid, Ceres, is about 940 km in diameter.",
                           "NASA's OSIRIS-REx mission returned samples from asteroid Bennu in 2023."],
            "planet":     ["Earth is the only known planet to harbour life.",
                           "Jupiter is the largest planet — over 1,300 Earths could fit inside it.",
                           "A day on Venus is longer than a year on Venus."],
            "moon":       ["Earth's Moon is the fifth largest moon in the Solar System.",
                           "Jupiter's moon Europa may have a liquid ocean beneath its icy surface.",
                           "Saturn's moon Titan has lakes of liquid methane."],
            "comet":      ["Halley's Comet is visible from Earth every 75–76 years.",
                           "Comets originate from the outer Solar System in the Oort Cloud.",
                           "The tail of a comet always points away from the Sun."],
        }
        # Lookup by lowercase so it matches regardless of CNN's capitalisation
        key = pred_class.lower()
        matched_facts = None
        for k, v in facts.items():
            if k in key or key in k:
                matched_facts = v
                break
        if matched_facts is None:
            matched_facts = [f"{pred_class} is a fascinating astrophysical object in our universe!",
                             "Space is vast — there are more stars than grains of sand on Earth.",
                             "Light from distant objects takes millions of years to reach us."]
        for fact in matched_facts:
            st.markdown(f"• {fact}")



# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: EXPLORE MORE
# ══════════════════════════════════════════════════════════════════════════════

elif st.session_state["active_page"] == "🌍  NASA APOD":
    st.markdown('<div class="main-title">🌍 NASA Astronomy Picture of the Day</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Daily astronomy image with scientific description from NASA</div>', unsafe_allow_html=True)

    with st.spinner("Fetching from NASA..."):
        apod = get_nasa_apod()

    if apod and "url" in apod:
        media = apod.get("media_type", "image")
        col1, col2 = st.columns([1.2, 1])
        with col1:
            if media == "image":
                st.image(apod["url"], use_container_width=True)
            elif media == "video":
                st.video(apod["url"])
        with col2:
            st.markdown(f"""
            <div class="prediction-box">
                <div style="font-size:1.5rem; font-weight:700; color:#4FC3F7">{apod.get('title','')}</div>
                <div style="color:#9E9E9E; font-size:0.85rem; margin:0.5rem 0">{apod.get('date','')}</div>
            </div>
            """, unsafe_allow_html=True)
            st.markdown(f"""
            <div class="info-box">
                {apod.get('explanation','')}
            </div>
            """, unsafe_allow_html=True)
            if "copyright" in apod:
                st.caption(f"© {apod['copyright']}")
    else:
        st.error("Could not fetch NASA APOD. Check your internet connection or get a free key at api.nasa.gov and replace NASA_API_KEY at the top of this script.")
        st.markdown("""
        <div class="info-box">
        NASA's Astronomy Picture of the Day (APOD) features a different image of our universe each day,
        with a brief explanation written by a professional astronomer.<br><br>
        Visit: <a href="https://apod.nasa.gov" target="_blank" style="color:#4FC3F7">apod.nasa.gov</a>
        </div>
        """, unsafe_allow_html=True)

elif st.session_state["active_page"] == "📰  NASA Live News":
    st.markdown('<div class="main-title">📰 NASA Live Space News</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Latest space news and updates from NASA</div>', unsafe_allow_html=True)

    with st.spinner("Fetching latest space news..."):
        articles = get_nasa_news()

    if articles:
        for art in articles:
            title_n   = art.get("title", "No title")
            summary_n = art.get("summary", art.get("body", "")[:300] + "...")
            url_n     = art.get("url", "#")
            date_n    = art.get("date", art.get("published_at", "")[:10] if "published_at" in art else "")
            st.markdown(f"""
            <div class="info-box" style="margin-bottom:1rem">
                <div style="font-weight:700; color:#4FC3F7; font-size:1.05rem">{title_n}</div>
                <div style="color:#9E9E9E; font-size:0.78rem; margin:0.2rem 0">{date_n}</div>
                <div style="color:#ccc; margin-top:0.5rem">{summary_n[:280]}...</div>
                <a href="{url_n}" target="_blank" style="color:#CE93D8; font-size:0.85rem">Read more →</a>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.warning("Could not fetch live news. Check your internet connection.")
        st.markdown("""
        <div class="info-box">
        📡 For live NASA news, visit:<br>
        • <a href="https://www.nasa.gov/news" target="_blank" style="color:#4FC3F7">nasa.gov/news</a><br>
        • <a href="https://www.spaceflightnewsapi.net" target="_blank" style="color:#4FC3F7">spaceflightnewsapi.net</a>
        </div>
        """, unsafe_allow_html=True)

elif st.session_state["active_page"] == "🔍  Explore More":
    st.markdown('<div class="main-title">🔍 Explore More</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Deep dive into data, models, and live space content</div>', unsafe_allow_html=True)

    explore_feature = st.radio(
        "Choose Feature",
        ["📊 Feature Exploration",
         "📈 Correlation Analysis",
         "⭐ Feature Importance Viewer"],
        horizontal=False,
    )

    # Load data silently for analysis features
    if explore_feature in ["📊 Feature Exploration", "📈 Correlation Analysis",
                           "⭐ Feature Importance Viewer"]:
        try:
            df = load_tabular_data()
            models, scaler, le, X_train, X_test, y_train, y_test, results = train_models(df)
            data_ok = True
        except FileNotFoundError:
            st.error("⚠️ 'star_classification1.csv' not found.")
            data_ok = False
    else:
        data_ok = True

    # ── 1. Feature Exploration ─────────────────────────────────────────────
    if explore_feature == "📊 Feature Exploration" and data_ok:
        st.markdown('<div class="section-header">📊 Feature Distribution by Class</div>', unsafe_allow_html=True)

        feat = st.selectbox("Select Feature", FEATURES)
        fig_dist = plot_feature_distribution(df, feat)
        st.pyplot(fig_dist, use_container_width=True)

        st.markdown('<div class="section-header">Dataset Statistics</div>', unsafe_allow_html=True)
        st.markdown("**Class Distribution**")
        class_dist = df[TARGET].value_counts().reset_index()
        class_dist.columns = ["Class", "Count"]
        class_dist["Percentage"] = (class_dist["Count"] / len(df) * 100).round(1)
        col1, col2, col3 = st.columns(3)
        for i, row in class_dist.iterrows():
            info = CLASS_INFO.get(row["Class"], {})
            col = [col1, col2, col3][i % 3]
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div style="font-size:2rem">{info.get('icon','🌌')}</div>
                    <div style="color:{info.get('color','#4FC3F7')}; font-size:1.1rem; font-weight:700">{row['Class']}</div>
                    <div style="font-size:1.5rem; color:#e0e0e0; font-weight:700">{row['Count']:,}</div>
                    <div style="color:#9E9E9E">{row['Percentage']}% of dataset</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown('<div class="section-header">Descriptive Statistics</div>', unsafe_allow_html=True)
        st.dataframe(df[FEATURES].describe().round(4), use_container_width=True)

        st.markdown('<div class="section-header">Model Accuracy Comparison</div>', unsafe_allow_html=True)
        fig_cmp = plot_model_comparison()
        st.pyplot(fig_cmp, use_container_width=True)

        st.markdown('<div class="section-header">Detailed Model Reports</div>', unsafe_allow_html=True)
        sel_model_report = st.selectbox("Model", list(results.keys()))
        res = results[sel_model_report]
        st.metric("Accuracy", f"{res['accuracy']:.2f}%")
        report_df = pd.DataFrame(res["report"]).T.round(3)
        st.dataframe(report_df, use_container_width=True)
        st.markdown("**Confusion Matrix**")
        fig_cm = plot_confusion_matrix(res["cm"], le.classes_)
        st.pyplot(fig_cm, use_container_width=True)

    # ── 2. Correlation Analysis ────────────────────────────────────────────
    elif explore_feature == "📈 Correlation Analysis" and data_ok:
        st.markdown('<div class="section-header">📈 Feature Correlation Heatmap</div>', unsafe_allow_html=True)
        fig_corr = plot_correlation(df)
        st.pyplot(fig_corr, use_container_width=True)

        st.markdown('<div class="section-header">Key Insights</div>', unsafe_allow_html=True)
        corr_mat = df[FEATURES].corr()
        pairs = []
        for i in range(len(FEATURES)):
            for j in range(i+1, len(FEATURES)):
                pairs.append({
                    "Feature A": FEATURES[i],
                    "Feature B": FEATURES[j],
                    "Correlation": round(corr_mat.iloc[i, j], 3),
                })
        corr_df = pd.DataFrame(pairs).sort_values("Correlation", key=abs, ascending=False)
        st.markdown("**Top Correlated Feature Pairs**")
        st.dataframe(corr_df.head(10), use_container_width=True, hide_index=True)

        st.markdown('<div class="section-header">Pairwise Scatter (Sample)</div>', unsafe_allow_html=True)
        feat_a = st.selectbox("Feature X", FEATURES, index=6)  # z
        feat_b = st.selectbox("Feature Y", FEATURES, index=7)  # redshift
        sample = df.sample(min(3000, len(df)), random_state=42)
        fig_sc, ax_sc = plt.subplots(figsize=(7, 4))
        fig_sc.patch.set_facecolor("#0d1b2a")
        ax_sc.set_facecolor("#0d1b2a")
        palette = {"GALAXY": "#4FC3F7", "STAR": "#FFD54F", "QSO": "#CE93D8"}
        for cls, color in palette.items():
            sub = sample[sample[TARGET] == cls]
            ax_sc.scatter(sub[feat_a], sub[feat_b], c=color, alpha=0.4, s=8, label=cls)
        ax_sc.set_xlabel(feat_a, color="#9E9E9E")
        ax_sc.set_ylabel(feat_b, color="#9E9E9E")
        ax_sc.tick_params(colors="#e0e0e0")
        ax_sc.spines[:].set_visible(False)
        legend = ax_sc.legend()
        for t in legend.get_texts(): t.set_color("#e0e0e0")
        legend.get_frame().set_facecolor("#0d1b2a")
        plt.tight_layout()
        st.pyplot(fig_sc, use_container_width=True)

    # ── 3. Feature Importance Viewer ───────────────────────────────────────
    elif explore_feature == "⭐ Feature Importance Viewer" and data_ok:
        st.markdown('<div class="section-header">⭐ Feature Importance Viewer</div>', unsafe_allow_html=True)

        sel_m = st.selectbox("Select Model", list(models.keys()))
        fig_fi = plot_feature_importance(models[sel_m], FEATURES)
        if fig_fi:
            st.pyplot(fig_fi, use_container_width=True)
        else:
            st.info("Feature importance not available for this model type.")

        st.markdown('<div class="section-header">SHAP Global Summary (Training Data)</div>', unsafe_allow_html=True)
        if SHAP_OK:
            try:
                sample_idx = np.random.choice(len(X_train), min(200, len(X_train)), replace=False)
                X_sample = X_train[sample_idx]
                m = models[sel_m]
                # TreeExplainer for tree-based models, LinearExplainer for others
                if hasattr(m, "feature_importances_"):
                    explainer = shap.TreeExplainer(m)
                    shap_vals = explainer.shap_values(X_sample)
                    # shap_vals is list[n_classes] for multi-class tree models
                    if isinstance(shap_vals, list):
                        # stack → (n_classes, n_samples, n_features), mean over classes & samples
                        mean_shap = np.abs(np.stack(shap_vals, axis=0)).mean(axis=(0, 1))
                    else:
                        mean_shap = np.abs(np.array(shap_vals)).mean(axis=0)
                else:
                    explainer = shap.LinearExplainer(m, X_train)
                    shap_vals = explainer.shap_values(X_sample)
                    arr = np.array(shap_vals)
                    if arr.ndim == 3:
                        mean_shap = np.abs(arr).mean(axis=(0, 1))
                    else:
                        mean_shap = np.abs(arr).mean(axis=0)
                fig_gs = shap_bar_chart(mean_shap, FEATURES)
                st.pyplot(fig_gs, use_container_width=True)
            except Exception as e:
                # Fallback to feature importance chart on any SHAP error
                if hasattr(models[sel_m], "feature_importances_"):
                    sv = models[sel_m].feature_importances_
                elif hasattr(models[sel_m], "coef_"):
                    sv = np.abs(models[sel_m].coef_).mean(axis=0)
                else:
                    sv = np.zeros(len(FEATURES))
                fig_gs = shap_bar_chart(sv, FEATURES)
                st.pyplot(fig_gs, use_container_width=True)
                st.caption(f"ℹ️ Showing feature importance (SHAP detail unavailable: {str(e)[:80]})")
        else:
            # SHAP not installed — use feature importances as proxy
            if hasattr(models[sel_m], "feature_importances_"):
                sv = models[sel_m].feature_importances_
            elif hasattr(models[sel_m], "coef_"):
                sv = np.abs(models[sel_m].coef_).mean(axis=0)
            else:
                sv = np.zeros(len(FEATURES))
            fig_gs = shap_bar_chart(sv, FEATURES)
            st.pyplot(fig_gs, use_container_width=True)
            st.info("Install `shap` for full SHAP analysis: `pip install shap`")

        st.markdown('<div class="section-header">Feature Importance Table</div>', unsafe_allow_html=True)
        if hasattr(models[sel_m], "feature_importances_"):
            imps = models[sel_m].feature_importances_
        elif hasattr(models[sel_m], "coef_"):
            imps = np.abs(models[sel_m].coef_).mean(axis=0)
        else:
            imps = np.zeros(len(FEATURES))
        fi_df = pd.DataFrame({"Feature": FEATURES, "Importance": imps.round(4)})
        fi_df = fi_df.sort_values("Importance", ascending=False).reset_index(drop=True)
        fi_df["Rank"] = range(1, len(fi_df)+1)
        st.dataframe(fi_df[["Rank","Feature","Importance"]], use_container_width=True, hide_index=True)



# ══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#9E9E9E; font-size:0.8rem; padding:1rem'>
    🔭 AI-Based Stellar Object Classification &nbsp;·&nbsp;
</div>
""", unsafe_allow_html=True)
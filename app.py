import io
import json
import os
import threading
import wave

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import AudioProcessorBase, WebRtcMode, webrtc_streamer
from scipy.sparse import hstack


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="🧠 AI-Based Linguistic Early Warning System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CONSTANTS
# ============================================================

TRAINING_SAMPLES = 2256
TESTING_SAMPLES = 564
TOTAL_SAMPLES = TRAINING_SAMPLES + TESTING_SAMPLES
NUMBER_OF_CLASSES = 10

CLASSES = [
    "almosthomeless",
    "anxiety",
    "assistance",
    "domesticviolence",
    "food_pantry",
    "homeless",
    "ptsd",
    "relationships",
    "stress",
    "survivorsofabuse"
]


# ============================================================
# BASE DASHBOARD THEME
# ============================================================

st.markdown(
    """
    <style>

    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: #EAF2F8 !important;
    }

    [data-testid="stHeader"] {
        background-color: #EAF2F8 !important;
    }

    [data-testid="stVerticalBlock"] {
        background-color: transparent !important;
    }

    [data-testid="stMetric"],
    [data-testid="metric-container"] {
        background-color: white !important;
        padding: 15px !important;
        border-radius: 12px !important;
        border: 1px solid #D5DBDB !important;
        box-shadow: 0px 3px 8px rgba(0, 0, 0, 0.08) !important;
    }

    textarea {
        background-color: white !important;
        border-radius: 10px !important;
    }

    input {
        background-color: white !important;
    }

    .stButton > button {
        border-radius: 8px !important;
        font-weight: 600 !important;
    }

    [data-testid="stExpander"] {
        background-color: white !important;
        border-radius: 10px !important;
    }

    [data-testid="stDataFrame"] {
        background-color: white !important;
        border-radius: 10px !important;
    }

    h1,
    h2,
    h3 {
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PAGE THEME FUNCTION
# ============================================================

def set_page_theme(
    background_color,
    sidebar_color,
    card_color="#FFFFFF"
):
    st.markdown(
        f"""
        <style>

        .stApp {{
            background-color: {background_color} !important;
        }}

        [data-testid="stAppViewContainer"] {{
            background-color: {background_color} !important;
        }}

        [data-testid="stMain"] {{
            background-color: {background_color} !important;
        }}

        [data-testid="stHeader"] {{
            background-color: {background_color} !important;
        }}

        [data-testid="stSidebar"] {{
            background-color: {sidebar_color} !important;
        }}

        [data-testid="stSidebar"] > div {{
            background-color: {sidebar_color} !important;
        }}

        [data-testid="stVerticalBlock"] {{
            background-color: transparent !important;
        }}

        [data-testid="stMetric"],
        [data-testid="metric-container"] {{
            background-color: {card_color} !important;
            padding: 15px !important;
            border-radius: 12px !important;
            border: 1px solid rgba(0, 0, 0, 0.08) !important;
            box-shadow: 0px 3px 8px rgba(0, 0, 0, 0.08) !important;
        }}

        textarea {{
            background-color: #FFFFFF !important;
            border-radius: 10px !important;
        }}

        input {{
            background-color: #FFFFFF !important;
            border-radius: 8px !important;
        }}

        [data-baseweb="select"] > div {{
            background-color: #FFFFFF !important;
            border-radius: 8px !important;
        }}

        [data-testid="stExpander"] {{
            background-color: {card_color} !important;
            border-radius: 12px !important;
            border: 1px solid rgba(0, 0, 0, 0.08) !important;
        }}

        [data-testid="stDataFrame"] {{
            background-color: {card_color} !important;
            border-radius: 10px !important;
        }}

        .stButton > button {{
            border-radius: 8px !important;
            font-weight: 600 !important;
        }}

        [data-testid="stAlert"] {{
            border-radius: 10px !important;
        }}

        hr {{
            margin-top: 1rem !important;
            margin-bottom: 1rem !important;
        }}

        </style>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# MODEL COMPARISON RESULTS
# ============================================================

@st.cache_data
def load_model_results():

    base_dir = os.path.dirname(
        os.path.abspath(__file__)
    )

    file_path = os.path.join(
        base_dir,
        "model_comparison_results.csv"
    )

    if not os.path.exists(file_path):
        return None

    try:
        return pd.read_csv(file_path)
    except Exception:
        return None


model_results = load_model_results()


# ============================================================
# CLASS-LEVEL PERFORMANCE
# ============================================================

class_metrics = pd.DataFrame(
    {
        "Class": CLASSES,

        "Precision": [
            20.0,
            69.0,
            55.0,
            45.0,
            25.0,
            48.0,
            62.0,
            67.0,
            33.0,
            32.0
        ],

        "Recall": [
            19.0,
            67.0,
            67.0,
            48.0,
            14.0,
            47.0,
            48.0,
            82.0,
            17.0,
            32.0
        ],

        "F1": [
            19.0,
            68.0,
            60.0,
            46.0,
            18.0,
            48.0,
            54.0,
            74.0,
            22.0,
            32.0
        ]
    }
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

CONFUSION_MATRIX = np.array(
    [
        [3, 1, 2, 4, 1, 4, 1, 0, 0, 0],
        [1, 67, 1, 2, 0, 2, 10, 13, 2, 2],
        [3, 3, 39, 2, 1, 4, 3, 1, 0, 2],
        [1, 2, 6, 30, 0, 0, 4, 13, 0, 7],
        [0, 0, 4, 0, 1, 1, 1, 0, 0, 0],
        [5, 1, 5, 1, 0, 16, 0, 2, 1, 3],
        [0, 14, 10, 12, 1, 1, 56, 9, 1, 13],
        [1, 4, 3, 6, 0, 0, 1, 90, 0, 5],
        [1, 3, 1, 0, 0, 3, 2, 0, 2, 0],
        [0, 2, 0, 10, 0, 2, 12, 6, 0, 15]
    ]
)


# ============================================================
# LINGUISTIC INDICATORS
# ============================================================

LINGUISTIC_INDICATORS = {

    "anxiety": [
        "worry",
        "worried",
        "worrying",
        "anxious",
        "anxiety",
        "nervous",
        "fear",
        "afraid",
        "panic",
        "overthinking",
        "racing thoughts",
        "restless",
        "uncertain"
    ],

    "stress": [
        "stress",
        "stressed",
        "pressure",
        "overwhelmed",
        "exhausted",
        "tired",
        "burnout",
        "burden",
        "struggle",
        "difficult",
        "hard",
        "cannot cope"
    ],

    "ptsd": [
        "trauma",
        "traumatic",
        "flashback",
        "nightmare",
        "trigger",
        "triggered",
        "memory",
        "abuse",
        "fear",
        "panic",
        "survivor"
    ],

    "relationships": [
        "relationship",
        "partner",
        "boyfriend",
        "girlfriend",
        "husband",
        "wife",
        "marriage",
        "breakup",
        "love",
        "friend",
        "family"
    ],

    "domesticviolence": [
        "violence",
        "abuse",
        "abusive",
        "hit",
        "hurt",
        "threat",
        "threatened",
        "partner",
        "control",
        "physical",
        "violent"
    ],

    "survivorsofabuse": [
        "abuse",
        "abused",
        "abusive",
        "survivor",
        "trauma",
        "traumatic",
        "hurt",
        "victim",
        "violence",
        "assault"
    ],

    "homeless": [
        "homeless",
        "homelessness",
        "shelter",
        "street",
        "sleeping outside",
        "housing",
        "evicted",
        "eviction",
        "rent",
        "temporary housing"
    ],

    "almosthomeless": [
        "evicted",
        "eviction",
        "rent",
        "housing",
        "homeless",
        "landlord",
        "apartment",
        "house",
        "pay rent",
        "housing insecurity"
    ],

    "food_pantry": [
        "food",
        "hungry",
        "hunger",
        "food pantry",
        "meal",
        "meals",
        "groceries",
        "food bank",
        "starving",
        "eat"
    ],

    "assistance": [
        "help",
        "assistance",
        "support",
        "need help",
        "resources",
        "aid",
        "service",
        "services",
        "community",
        "program"
    ]
}


# ============================================================
# LINGUISTIC FINGERPRINT
# ============================================================

FINGERPRINT = {

    "💭 Emotional Language": [
        "feel",
        "feeling",
        "felt",
        "sad",
        "happy",
        "angry",
        "hurt",
        "cry",
        "love",
        "hate"
    ],

    "⚡ Stress Language": [
        "stress",
        "stressed",
        "pressure",
        "overwhelmed",
        "exhausted",
        "tired",
        "struggle"
    ],

    "😟 Anxiety Language": [
        "worry",
        "worried",
        "worrying",
        "anxiety",
        "anxious",
        "fear",
        "afraid",
        "nervous",
        "panic"
    ],

    "👥 Social Language": [
        "family",
        "friend",
        "friends",
        "relationship",
        "partner",
        "parents",
        "people"
    ],

    "🆘 Support Seeking": [
        "help",
        "support",
        "advice",
        "need",
        "someone",
        "assistance"
    ],

    "🌧️ Negative Language": [
        "bad",
        "sad",
        "pain",
        "hurt",
        "worst",
        "terrible",
        "awful",
        "hopeless",
        "alone",
        "lonely"
    ]
}


# ============================================================
# MODEL PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

WORD_VECTORIZER_PATH = os.path.join(
    MODEL_DIR,
    "word_tfidf_vectorizer.pkl"
)

CHAR_VECTORIZER_PATH = os.path.join(
    MODEL_DIR,
    "char_tfidf_vectorizer.pkl"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "hybrid_logistic_model.pkl"
)

CLASSES_PATH = os.path.join(
    MODEL_DIR,
    "classes.pkl"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_prediction_artifacts():

    word_vectorizer = joblib.load(
        WORD_VECTORIZER_PATH
    )

    char_vectorizer = joblib.load(
        CHAR_VECTORIZER_PATH
    )

    hybrid_model = joblib.load(
        MODEL_PATH
    )

    saved_classes = joblib.load(
        CLASSES_PATH
    )

    return (
        word_vectorizer,
        char_vectorizer,
        hybrid_model,
        saved_classes
    )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("🧭 DREaDDIT")

st.sidebar.caption(
    "AI-based NLP for early identification of linguistic "
    "patterns associated with mental-health risk"
)

st.sidebar.markdown("---")

st.sidebar.subheader("📌 Dashboard Pages")

page = st.sidebar.selectbox(
    "Select a page:",
    [
        "🏠 Overview",
        "📊 Model Comparison",
        "🔬 Class Performance",
        "🧩 Confusion Matrix",
        "📈 Research Insights",
        "📝 Analyze Text"
    ],
    key="dashboard_page"
)

st.sidebar.markdown("---")

st.sidebar.success(
    "Select **📝 Analyze Text** to analyze "
    "a Reddit post using the linguistic classifier."
)


# ============================================================
# HEADER
# ============================================================

st.title(
    "🧠 AI-Based Linguistic Early Warning System "
    "for Mental Health Risk"
)

st.caption(
    "NLP for identifying linguistic patterns associated "
    "with mental-health risk"
)


# ============================================================
# OVERVIEW
# ============================================================

if page == "🏠 Overview":

    set_page_theme(
        "#EAF4FB",
        "#D6EAF8"
    )

    st.header("🏠 Research Overview")

    st.write(
        """
        DREaDDIT is a linguistic machine-learning research
        system designed to classify written Reddit text into
        ten categories associated with stress, anxiety,
        social circumstances and related experiences.
        """
    )

    st.divider()

    st.subheader("📚 Dataset")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Samples",
            f"{TOTAL_SAMPLES:,}"
        )

    with col2:
        st.metric(
            "Training",
            f"{TRAINING_SAMPLES:,}"
        )

    with col3:
        st.metric(
            "Testing",
            f"{TESTING_SAMPLES:,}"
        )

    with col4:
        st.metric(
            "Categories",
            NUMBER_OF_CLASSES
        )

    st.divider()

    st.subheader("🔬 Feature Architecture")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info(
            """
            **Word TF-IDF**

            Captures word-level linguistic patterns,
            vocabulary and word combinations.
            """
        )

    with col2:
        st.info(
            """
            **Character TF-IDF**

            Captures character-level patterns,
            spelling variations and subword information.
            """
        )

    with col3:
        st.info(
            """
            **Hybrid Classification**

            Word and character representations are
            combined before classification.
            """
        )

    st.divider()

    st.subheader("🏷️ Classification Categories")

    category_cols = st.columns(5)

    for index, category in enumerate(CLASSES):

        category_cols[
            index % 5
        ].markdown(
            f"• **{category}**"
        )

    st.divider()

    st.warning(
        """
        **Research disclaimer:** This system analyzes
        linguistic patterns and should not be interpreted
        as a clinical diagnostic tool. A predicted category
        does not constitute a medical or psychological
        diagnosis.
        """
    )


# ============================================================
# MODEL COMPARISON
# ============================================================

elif page == "📊 Model Comparison":

    set_page_theme(
        "#F3EAF8",
        "#E8D7F1"
    )

    st.header("📊 Model Comparison")

    if model_results is None:

        st.error(
            "model_comparison_results.csv was not found."
        )

        st.info(
            "Place model_comparison_results.csv in the "
            "same folder as app.py."
        )

    else:

        st.subheader("📋 Evaluation Results")

        st.dataframe(
            model_results,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        chart_data = model_results.copy()

        for column in [
            "Accuracy",
            "Weighted_F1",
            "Macro_F1"
        ]:

            if column in chart_data.columns:

                if chart_data[column].max() <= 1:

                    chart_data[column] = (
                        chart_data[column] * 100
                    )

        if "Accuracy" in chart_data.columns:

            st.subheader("🎯 Accuracy")

            accuracy_chart = (
                chart_data[
                    ["Model", "Accuracy"]
                ]
                .sort_values(
                    "Accuracy",
                    ascending=False
                )
            )

            st.bar_chart(
                accuracy_chart.set_index("Model"),
                y="Accuracy"
            )

        if "Weighted_F1" in chart_data.columns:

            st.subheader("📈 Weighted F1")

            weighted_chart = (
                chart_data[
                    ["Model", "Weighted_F1"]
                ]
                .sort_values(
                    "Weighted_F1",
                    ascending=False
                )
            )

            st.bar_chart(
                weighted_chart.set_index("Model"),
                y="Weighted_F1"
            )

        if "Macro_F1" in chart_data.columns:

            st.subheader("⚖️ Macro F1")

            macro_chart = (
                chart_data[
                    ["Model", "Macro_F1"]
                ]
                .sort_values(
                    "Macro_F1",
                    ascending=False
                )
            )

            st.bar_chart(
                macro_chart.set_index("Model"),
                y="Macro_F1"
            )

        st.divider()

        st.subheader("📋 Ranked Model Performance")

        ranked_models = chart_data[
            [
                "Model",
                "Accuracy",
                "Weighted_F1",
                "Macro_F1"
            ]
        ].copy()

        ranked_models["Average_F1"] = (
            ranked_models["Weighted_F1"]
            + ranked_models["Macro_F1"]
        ) / 2

        ranked_models = (
            ranked_models
            .sort_values(
                "Average_F1",
                ascending=False
            )
            .reset_index(drop=True)
        )

        ranked_models.insert(
            0,
            "Rank",
            range(
                1,
                len(ranked_models) + 1
            )
        )

        st.dataframe(
            ranked_models.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("🏆 Selected Research Model")

        st.success(
            """
            **Hybrid Logistic Regression**

            Hybrid Logistic Regression is selected as the
            preferred research model because it provides
            strong overall F1 performance across the
            ten-category classification task.

            Although Logistic Regression with C=0.5 achieved
            the highest raw accuracy, Hybrid Logistic
            Regression provides stronger overall F1 performance.
            """
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Accuracy",
                "56.56%"
            )

        with col2:
            st.metric(
                "Weighted F1",
                "55.83%"
            )

        with col3:
            st.metric(
                "Macro F1",
                "44.20%"
            )


# ============================================================
# CLASS PERFORMANCE
# ============================================================

elif page == "🔬 Class Performance":

    set_page_theme(
        "#F8F3E8",
        "#EFE2C6"
    )

    st.header("🔬 Class Performance")

    class_results = pd.DataFrame(
        {
            "Category": CLASSES,

            "Precision": [
                0.20,
                0.69,
                0.55,
                0.45,
                0.25,
                0.48,
                0.62,
                0.67,
                0.33,
                0.32
            ],

            "Recall": [
                0.19,
                0.67,
                0.67,
                0.48,
                0.14,
                0.47,
                0.48,
                0.82,
                0.17,
                0.32
            ],

            "F1": [
                0.19,
                0.68,
                0.60,
                0.46,
                0.18,
                0.48,
                0.54,
                0.74,
                0.22,
                0.32
            ],

            "Support": [
                16,
                100,
                58,
                63,
                7,
                34,
                117,
                110,
                12,
                47
            ]
        }
    )

    class_display = class_results.copy()

    for column in [
        "Precision",
        "Recall",
        "F1"
    ]:

        class_display[column] = (
            class_display[column] * 100
        ).round(2)

    st.dataframe(
        class_display,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("⚖️ F1 Score by Category")

    f1_chart = (
        class_display[
            ["Category", "F1"]
        ]
        .sort_values(
            "F1",
            ascending=False
        )
    )

    st.bar_chart(
        f1_chart.set_index("Category"),
        y="F1"
    )

    st.divider()

    best_class = class_display.loc[
        class_display["F1"].idxmax()
    ]

    weakest_class = class_display.loc[
        class_display["F1"].idxmin()
    ]

    col1, col2 = st.columns(2)

    with col1:

        st.success(
            f"""
            ### 🟢 Strongest Category

            **{best_class['Category']}**

            F1 Score: **{best_class['F1']:.2f}%**

            Precision: **{best_class['Precision']:.2f}%**

            Recall: **{best_class['Recall']:.2f}%**
            """
        )

    with col2:

        st.error(
            f"""
            ### 🔴 Weakest Category

            **{weakest_class['Category']}**

            F1 Score: **{weakest_class['F1']:.2f}%**

            Precision: **{weakest_class['Precision']:.2f}%**

            Recall: **{weakest_class['Recall']:.2f}%**
            """
        )


# ============================================================
# CONFUSION MATRIX
# ============================================================

elif page == "🧩 Confusion Matrix":

    set_page_theme(
        "#FFF4E5",
        "#FCE5CD"
    )

    st.header("🧩 Confusion Matrix")

    cm_df = pd.DataFrame(
        CONFUSION_MATRIX,
        index=CLASSES,
        columns=CLASSES
    )

    total_samples = int(
        CONFUSION_MATRIX.sum()
    )

    correct_predictions = int(
        np.trace(CONFUSION_MATRIX)
    )

    incorrect_predictions = (
        total_samples
        - correct_predictions
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Test Samples",
            f"{total_samples:,}"
        )

    with col2:
        st.metric(
            "Correct Predictions",
            f"{correct_predictions:,}"
        )

    with col3:
        st.metric(
            "Incorrect Predictions",
            f"{incorrect_predictions:,}"
        )

    st.dataframe(
        cm_df,
        use_container_width=True
    )

    st.divider()

    fig, ax = plt.subplots(
        figsize=(13, 10)
    )

    image = ax.imshow(
        CONFUSION_MATRIX,
        interpolation="nearest"
    )

    ax.set_title(
        "Hybrid Logistic Regression — Confusion Matrix"
    )

    ax.set_xlabel(
        "Predicted Category"
    )

    ax.set_ylabel(
        "True Category"
    )

    ax.set_xticks(
        np.arange(NUMBER_OF_CLASSES)
    )

    ax.set_yticks(
        np.arange(NUMBER_OF_CLASSES)
    )

    ax.set_xticklabels(
        CLASSES,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(
        CLASSES
    )

    for i in range(NUMBER_OF_CLASSES):

        for j in range(NUMBER_OF_CLASSES):

            ax.text(
                j,
                i,
                str(
                    CONFUSION_MATRIX[i, j]
                ),
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Number of Samples"
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


# ============================================================
# RESEARCH INSIGHTS
# ============================================================

elif page == "📈 Research Insights":

    set_page_theme(
        "#E8F6F3",
        "#D1F0EA"
    )

    st.header("📈 Research Insights")

    best_index = class_metrics["F1"].idxmax()

    best_class = class_metrics.loc[
        best_index
    ]

    weakest_index = class_metrics["F1"].idxmin()

    weakest_class = class_metrics.loc[
        weakest_index
    ]

    average_f1 = class_metrics["F1"].mean()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "🥇 Best Category",
            best_class["Class"],
            f"F1: {best_class['F1']:.1f}%"
        )

    with col2:
        st.metric(
            "⚠️ Weakest Category",
            weakest_class["Class"],
            f"F1: {weakest_class['F1']:.1f}%"
        )

    with col3:
        st.metric(
            "📊 Average F1",
            f"{average_f1:.1f}%"
        )

    st.dataframe(
        class_metrics,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("💡 Research Interpretation")

    st.write(
        f"""
        The category-level results indicate that
        **{best_class['Class']}** achieved the highest F1 score
        of **{best_class['F1']:.1f}%**, while
        **{weakest_class['Class']}** recorded the lowest F1
        score of **{weakest_class['F1']:.1f}%**.
        """
    )

    st.write(
        f"""
        The average F1 score across the ten categories was
        **{average_f1:.1f}%**.
        """
    )

    st.divider()

    st.subheader("⚠️ Research Limitations")

    st.markdown(
        """
        - Classification performance varies across categories.
        - Some categories contain overlapping linguistic patterns.
        - Online language may contain slang and abbreviations.
        - Results depend on training-data quality.
        - Predictions are statistical classifications.
        - The system is not a clinical diagnostic tool.
        """
    )


# ============================================================
# ANALYZE TEXT PAGE
# ============================================================

elif page == "📝 Analyze Text":

    set_page_theme(
        "#F4F8E8",
        "#E4EFC8"
    )

    st.header("📝 Analyze Written or Spoken Text")

    st.write(
        """
        The system can analyze either directly typed text or
        speech that has been recorded and converted to text.
        """
    )

    st.info(
        """
        ### 🔎 Analysis Workflow

        **Typed input**

        Enter your text directly.

        **Voice input**

        1. Click the microphone recording control.
        2. Allow microphone access when your browser asks.
        3. Click the recording control to **start**.
        4. Speak your message.
        5. Click the control again to **stop/end** recording.
        6. Play the recording to confirm it was captured.
        7. Click **Convert Voice to Text**.
        8. Review the transcription.
        9. Click **Analyze Linguistic Pattern**.

        The same linguistic model is used for both text and
        transcribed voice input.
        """
    )

    # ========================================================
    # MODEL FILE CHECK
    # ========================================================

    required_files = {
        "Word TF-IDF Vectorizer": WORD_VECTORIZER_PATH,
        "Character TF-IDF Vectorizer": CHAR_VECTORIZER_PATH,
        "Hybrid Logistic Regression Model": MODEL_PATH,
        "Classification Classes": CLASSES_PATH
    }

    missing_files = [
        name
        for name, path in required_files.items()
        if not os.path.exists(path)
    ]

    if missing_files:

        st.error(
            "❌ Required prediction model files are missing."
        )

        for name in missing_files:

            st.write(
                f"- **{name}**: "
                f"`{required_files[name]}`"
            )

        st.stop()

    # ========================================================
    # LOAD MODEL
    # ========================================================

    try:

        (
            word_vectorizer,
            char_vectorizer,
            hybrid_model,
            saved_classes
        ) = load_prediction_artifacts()

    except Exception as e:

        st.error(
            "❌ The trained prediction model could not be loaded."
        )

        st.exception(e)

        st.stop()

    st.success(
        "✅ AI linguistic prediction model loaded successfully."
    )

    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    with st.expander("🔬 Model Information"):

        st.write(
            f"**Machine-learning model:** "
            f"{type(hybrid_model).__name__}"
        )

        st.write(
            f"**Word-level TF-IDF features:** "
            f"{len(word_vectorizer.vocabulary_):,}"
        )

        st.write(
            f"**Character-level TF-IDF features:** "
            f"{len(char_vectorizer.vocabulary_):,}"
        )

        total_features = (
            len(word_vectorizer.vocabulary_)
            +
            len(char_vectorizer.vocabulary_)
        )

        st.write(
            f"**Combined linguistic features:** "
            f"{total_features:,}"
        )

        st.write(
            "**Classification categories:**"
        )

        st.write(
            list(
                hybrid_model.classes_
            )
        )

    # ========================================================
    # INPUT METHOD
    # ========================================================

    st.subheader("📝 Choose Input Method")

    input_method = st.radio(
        "How would you like to provide the text?",
        [
            "⌨️ Type Text",
            "🎙️ Voice Input"
        ],
        horizontal=True,
        key="analysis_input_method"
    )

    user_text = ""

    # ========================================================
    # TYPED TEXT
    # ========================================================

    if input_method == "⌨️ Type Text":

        st.subheader("⌨️ Type Your Text")

        if "voice_transcribed_text" in st.session_state:

            del st.session_state[
                "voice_transcribed_text"
            ]

        user_text = st.text_area(
            "📝 Enter text for linguistic analysis",
            height=220,
            placeholder=(
                "Example:\n\n"
                "I have been feeling overwhelmed lately. "
                "I keep worrying about everything and I "
                "cannot sleep properly. My thoughts keep "
                "racing and I feel exhausted and under "
                "pressure every day."
            ),
            key="typed_analysis_text"
        )

    # ========================================================
    # VOICE INPUT
    # ========================================================

    else:

        st.subheader("🎙️ Voice Recording")

        st.info(
            """
            ### 🎤 Recording Instructions

            **Step 1 — Start**

            Click the microphone recording control below.

            **Step 2 — Speak**

            Talk clearly into your microphone.

            **Step 3 — End**

            Click the recording control again when you
            have finished speaking.

            **Step 4 — Convert**

            Click **🔄 Convert Voice to Text**.
            """
        )

        st.warning(
            """
            ⚠️ Your browser may ask for permission to use
            your microphone. Select **Allow**.
            """
        )

        # ----------------------------------------------------
        # WEBRTC AUDIO RECORDER
        # ----------------------------------------------------

        class AudioRecorderProcessor(AudioProcessorBase):

            def __init__(self):
                self.frames = []
                self.lock = threading.Lock()

            def recv(self, frame):
                with self.lock:
                    self.frames.append(frame)
                return frame

            async def recv_queued(self, frames):
                with self.lock:
                    self.frames.extend(frames)
                return frames

            def get_wav_bytes(self):
                with self.lock:
                    frames = list(self.frames)

                if not frames:
                    return None

                samples = [frame.to_ndarray() for frame in frames]
                audio = np.concatenate(samples, axis=1)

                if audio.dtype != np.int16:
                    audio = np.clip(audio, -1.0, 1.0)
                    audio = (audio * 32767).astype(np.int16)

                buffer = io.BytesIO()

                with wave.open(buffer, "wb") as wav_file:
                    wav_file.setnchannels(audio.shape[0])
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(frames[0].sample_rate)
                    wav_file.writeframes(audio.T.tobytes())

                return buffer.getvalue()

        webrtc_context = webrtc_streamer(
            key="main_voice_input_webrtc",
            mode=WebRtcMode.SENDONLY,
            media_stream_constraints={
                "audio": True,
                "video": False
            },
            audio_processor_factory=AudioRecorderProcessor,
            async_processing=True
        )

        voice_input = None

        if webrtc_context.state.playing:
            st.info("🎙️ Recording in progress. Click STOP when finished.")

        elif webrtc_context.audio_processor is not None:
            recording_bytes = (
                webrtc_context.audio_processor.get_wav_bytes()
            )

            if recording_bytes:
                voice_input = io.BytesIO(recording_bytes)

        if voice_input is None:

            st.markdown(
                """
                <div style="
                    padding:20px;
                    border-radius:12px;
                    background:#FFF3CD;
                    border:1px solid #FFE69C;
                    text-align:center;
                    margin-top:10px;
                    margin-bottom:10px;
                ">
                    <h3>🎙️ No recording yet</h3>
                    <p>
                    Use the microphone control above to
                    start your recording.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        else:

            st.success(
                "✅ Recording captured successfully."
            )

            st.audio(
                voice_input,
                format="audio/wav"
            )

            st.markdown(
                """
                <div style="
                    padding:15px;
                    border-radius:10px;
                    background:#E8F8F5;
                    border:1px solid #A9DFBF;
                    margin-top:10px;
                    margin-bottom:10px;
                ">
                    <strong>🎙️ Recording workflow completed</strong>
                    <br><br>
                    ▶️ Play the recording above to check it.
                    <br>
                    🔄 Then click <strong>Convert Voice to Text</strong>.
                </div>
                """,
                unsafe_allow_html=True
            )

            convert_button = st.button(
                "🔄 Convert Voice to Text",
                type="primary",
                use_container_width=True,
                key="convert_voice_button_unique"
            )

            if convert_button:

                try:

                    import speech_recognition as sr

                except ImportError:

                    st.error(
                        "❌ SpeechRecognition is not installed."
                    )

                    st.code(
                        "pip install SpeechRecognition"
                    )

                    st.stop()

                recognizer = sr.Recognizer()

                try:

                    voice_input.seek(0)

                    with sr.AudioFile(
                        voice_input
                    ) as source:

                        audio_data = recognizer.record(
                            source
                        )

                    with st.spinner(
                        "🔄 Converting your voice to text..."
                    ):

                        voice_text = (
                            recognizer.recognize_google(
                                audio_data
                            )
                        )

                    st.session_state[
                        "voice_transcribed_text"
                    ] = voice_text

                    st.success(
                        "✅ Voice successfully converted to text."
                    )

                except sr.UnknownValueError:

                    st.error(
                        "❌ The speech could not be understood. "
                        "Please record again and speak more clearly."
                    )

                except sr.RequestError:

                    st.error(
                        "❌ Speech recognition service is unavailable. "
                        "Please check your internet connection."
                    )

                except Exception as e:

                    st.error(
                        f"❌ Voice processing error: {e}"
                    )

        # ----------------------------------------------------
        # TRANSCRIPTION
        # ----------------------------------------------------

        if "voice_transcribed_text" in st.session_state:

            user_text = st.session_state[
                "voice_transcribed_text"
            ]

            st.divider()

            st.subheader("📝 Transcribed Text")

            st.text_area(
                "Text extracted from your voice",
                value=user_text,
                height=180,
                disabled=True,
                key="transcribed_text_display_unique"
            )

            st.success(
                "✅ Transcription ready for linguistic analysis."
            )


    # ========================================================
    # TEXT INFORMATION
    # ========================================================

    if user_text and user_text.strip():

        user_text = user_text.strip()

        word_count = len(
            user_text.split()
        )

        character_count = len(
            user_text
        )

        sentence_count = len(
            [
                sentence
                for sentence in
                user_text
                .replace("!", ".")
                .replace("?", ".")
                .split(".")
                if sentence.strip()
            ]
        )

        st.divider()

        st.subheader("📄 Text Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Words",
                word_count
            )

        with col2:

            st.metric(
                "Characters",
                character_count
            )

        with col3:

            st.metric(
                "Approx. Sentences",
                sentence_count
            )

    # ========================================================
    # ANALYZE BUTTON
    # ========================================================

    st.divider()

    analyze_button = st.button(
        "🔍 Analyze Linguistic Pattern",
        type="primary",
        use_container_width=True,
        key="analyze_linguistic_pattern_unique"
    )

    # ========================================================
    # ANALYSIS
    # ========================================================

    if analyze_button:

        if not user_text or not user_text.strip():

            st.warning(
                "⚠️ Please enter text or record a voice "
                "message before analysis."
            )

            st.stop()

        user_text = user_text.strip()

        # ----------------------------------------------------
        # WORD TF-IDF
        # ----------------------------------------------------

        try:

            word_features = (
                word_vectorizer.transform(
                    [user_text]
                )
            )

        except Exception as e:

            st.error(
                "❌ Word-level linguistic transformation failed."
            )

            st.exception(e)

            st.stop()

        # ----------------------------------------------------
        # CHARACTER TF-IDF
        # ----------------------------------------------------

        try:

            char_features = (
                char_vectorizer.transform(
                    [user_text]
                )
            )

        except Exception as e:

            st.error(
                "❌ Character-level linguistic transformation "
                "failed."
            )

            st.exception(e)

            st.stop()

        # ----------------------------------------------------
        # COMBINE FEATURES
        # ----------------------------------------------------

        try:

            X = hstack(
                [
                    word_features,
                    char_features
                ]
            )

        except Exception as e:

            st.error(
                "❌ Linguistic feature representations "
                "could not be combined."
            )

            st.exception(e)

            st.stop()

        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        try:

            prediction_result = (
                hybrid_model.predict(X)
            )

            predicted_value = (
                prediction_result[0]
            )

            predicted_class = str(
                predicted_value
            )

        except Exception as e:

            st.error(
                "❌ Model prediction failed."
            )

            st.exception(e)

            st.stop()

        # ----------------------------------------------------
        # MODEL CLASSES
        # ----------------------------------------------------

        model_classes = [
            str(category)
            for category in
            hybrid_model.classes_
        ]

        # ----------------------------------------------------
        # PROBABILITIES
        # ----------------------------------------------------

        probabilities = None

        if hasattr(
            hybrid_model,
            "predict_proba"
        ):

            try:

                probabilities = (
                    hybrid_model
                    .predict_proba(X)[0]
                )

            except Exception:

                probabilities = None

        # ----------------------------------------------------
        # CONFIDENCE
        # ----------------------------------------------------

        confidence_percentage = None

        if probabilities is not None:

            top_probability = float(
                np.max(probabilities)
            )

            confidence_percentage = (
                top_probability * 100
            )

        # ----------------------------------------------------
        # SAVE SESSION STATE
        # ----------------------------------------------------

        st.session_state[
            "last_predicted_class"
        ] = predicted_class

        st.session_state[
            "last_prediction_confidence"
        ] = confidence_percentage

        st.session_state[
            "last_analyzed_text"
        ] = user_text

        # ====================================================
        # RESULT
        # ====================================================

        st.divider()

        st.header(
            "🎯 Linguistic Early-Warning Result"
        )

        st.success(
            f"""
            ### Predicted Linguistic Category

            # {predicted_class}
            """
        )

        # ====================================================
        # INPUT SOURCE
        # ====================================================

        st.subheader(
            "🎙️ Input Source"
        )

        if input_method == "🎙️ Voice Input":

            st.success(
                """
                🎙️ **Voice-based analysis**

                Your spoken input was converted into text
                before linguistic analysis.
                """
            )

        else:

            st.success(
                """
                ⌨️ **Text-based analysis**

                The prediction was generated from directly
                entered written text.
                """
            )

        # ====================================================
        # EARLY WARNING
        # ====================================================

        st.divider()

        st.subheader(
            "🚦 Early-Warning Signal"
        )

        if probabilities is not None:

            if confidence_percentage < 40:

                st.warning(
                    """
                    **Low-confidence linguistic signal**

                    The classifier found limited evidence
                    for the predicted category.
                    """
                )

            elif confidence_percentage < 70:

                st.info(
                    """
                    **Moderate-confidence linguistic signal**

                    The text contains linguistic patterns
                    associated with the predicted category,
                    but the result should still be interpreted
                    cautiously.
                    """
                )

            else:

                st.success(
                    """
                    **Higher-confidence linguistic signal**

                    The classifier identified relatively
                    strong linguistic similarity to the
                    predicted category.
                    """
                )

            st.metric(
                "Model Prediction Confidence",
                f"{confidence_percentage:.2f}%"
            )

        else:

            st.info(
                """
                Probability estimates are not available
                for this trained model.
                """
            )

        # ====================================================
        # TEXT-TO-SPEECH RESULT
        # ====================================================

        st.divider()

        st.subheader(
            "🔊 Voice Result"
        )

        if confidence_percentage is not None:

            voice_message = (
                "The predicted linguistic category is "
                f"{predicted_class}. "
                "The model prediction confidence is "
                f"{confidence_percentage:.1f} percent. "
                "This is a linguistic classification "
                "and not a clinical diagnosis."
            )

        else:

            voice_message = (
                "The predicted linguistic category is "
                f"{predicted_class}. "
                "Prediction confidence is not available. "
                "This is a linguistic classification "
                "and not a clinical diagnosis."
            )

        safe_voice_message = json.dumps(
            voice_message
        )

        st.info(
            f"""
            🔊 The system identified:

            **{predicted_class}**

            Use the controls below to hear the result.
            """
        )

        st.components.v1.html(
            f"""
            <div style="
                padding:18px;
                border-radius:12px;
                border:1px solid #cccccc;
                margin-top:10px;
                text-align:center;
                background-color:white;
            ">

                <button
                    onclick="speakResult()"
                    style="
                        padding:12px 20px;
                        border:none;
                        border-radius:8px;
                        cursor:pointer;
                        font-size:16px;
                        margin-right:8px;
                    "
                >
                    🔊 Read Result Aloud
                </button>

                <button
                    onclick="stopSpeaking()"
                    style="
                        padding:12px 20px;
                        border:none;
                        border-radius:8px;
                        cursor:pointer;
                        font-size:16px;
                    "
                >
                    ⏹️ Stop
                </button>

            </div>

            <script>

            const resultText = {safe_voice_message};

            function speakResult() {{

                if ("speechSynthesis" in window) {{

                    window.speechSynthesis.cancel();

                    const speech =
                        new SpeechSynthesisUtterance(
                            resultText
                        );

                    speech.rate = 0.95;
                    speech.pitch = 1.0;
                    speech.volume = 1.0;

                    window.speechSynthesis.speak(
                        speech
                    );

                }} else {{

                    alert(
                        "Text-to-speech is not supported "
                        + "by this browser."
                    );

                }}

            }}

            function stopSpeaking() {{

                if ("speechSynthesis" in window) {{

                    window.speechSynthesis.cancel();

                }}

            }}

            </script>
            """,
            height=100
        )

        # ====================================================
        # TOP 3 PREDICTIONS
        # ====================================================

        if probabilities is not None:

            st.divider()

            st.subheader(
                "🥇 Top 3 Linguistic Categories"
            )

            top_n = min(
                3,
                len(probabilities)
            )

            top_indices = (
                np.argsort(
                    probabilities
                )[::-1][:top_n]
            )

            top_prediction_data = []

            for rank, index in enumerate(
                top_indices,
                start=1
            ):

                top_prediction_data.append(
                    {
                        "Rank": rank,
                        "Category": model_classes[index],
                        "Model Probability": round(
                            float(
                                probabilities[index]
                            ) * 100,
                            2
                        )
                    }
                )

            top_prediction_df = pd.DataFrame(
                top_prediction_data
            )

            st.dataframe(
                top_prediction_df,
                use_container_width=True,
                hide_index=True
            )

            st.subheader(
                "📊 Model Probability Distribution"
            )

            probability_data = []

            for index, probability in enumerate(
                probabilities
            ):

                probability_data.append(
                    {
                        "Category": model_classes[index],
                        "Probability": float(
                            probability
                        ) * 100
                    }
                )

            probability_df = pd.DataFrame(
                probability_data
            )

            probability_df = (
                probability_df
                .sort_values(
                    "Probability",
                    ascending=False
                )
                .reset_index(drop=True)
            )

            probability_df[
                "Probability"
            ] = (
                probability_df[
                    "Probability"
                ].round(2)
            )

            st.bar_chart(
                probability_df.set_index(
                    "Category"
                )
            )

        # ====================================================
        # FEATURE INFORMATION
        # ====================================================

        with st.expander(
            "🔬 Linguistic Feature Transformation"
        ):

            st.write(
                f"**Word TF-IDF representation:** "
                f"`{word_features.shape}`"
            )

            st.write(
                f"**Character TF-IDF representation:** "
                f"`{char_features.shape}`"
            )

            st.write(
                f"**Combined representation:** "
                f"`{X.shape}`"
            )

        # ====================================================
        # LINGUISTIC EVIDENCE
        # ====================================================

        st.divider()

        st.subheader(
            "🔎 Linguistic Evidence"
        )

        predicted_key = (
            predicted_class
            .lower()
            .strip()
            .replace(" ", "")
            .replace("-", "")
            .replace("_", "")
        )

        matched_category = None

        for category in LINGUISTIC_INDICATORS:

            normalized_category = (
                category
                .lower()
                .replace(" ", "")
                .replace("-", "")
                .replace("_", "")
            )

            if normalized_category == predicted_key:

                matched_category = category
                break

        if matched_category:

            indicators = (
                LINGUISTIC_INDICATORS[
                    matched_category
                ]
            )

        else:

            indicators = []

        text_lower = user_text.lower()

        detected_indicators = []

        for indicator in indicators:

            if indicator.lower() in text_lower:

                detected_indicators.append(
                    indicator
                )

        if detected_indicators:

            st.success(
                f"""
                **{len(detected_indicators)}
                linguistic indicator(s) detected**
                """
            )

            indicator_columns = st.columns(
                min(
                    4,
                    len(detected_indicators)
                )
            )

            for index, indicator in enumerate(
                detected_indicators
            ):

                indicator_columns[
                    index % len(indicator_columns)
                ].markdown(
                    f"✅ **{indicator}**"
                )

        else:

            st.info(
                """
                No predefined linguistic indicators were
                detected for this category.

                The machine-learning model may still have
                identified the category using vocabulary,
                word combinations, character patterns and
                TF-IDF representations.
                """
            )

        st.caption(
            """
            ⚠️ These indicators are simple lexical
            explanations. They do not represent the internal
            decision process of the machine-learning model
            and are not clinical evidence.
            """
        )

        # ====================================================
        # LINGUISTIC FINGERPRINT
        # ====================================================

        st.divider()

        st.subheader(
            "📊 Linguistic Fingerprint"
        )

        for category, words in FINGERPRINT.items():

            matches = 0

            for word in words:

                matches += text_lower.count(
                    word
                )

            score = min(
                100,
                matches * 20
            )

            col1, col2 = st.columns(
                [2, 5]
            )

            with col1:

                st.write(
                    f"**{category}**"
                )

            with col2:

                st.progress(
                    int(score)
                )

                st.caption(
                    f"{matches} indicator match(es) — "
                    f"{score}%"
                )

        # ====================================================
        # INTERPRETATION
        # ====================================================

        st.divider()

        st.subheader(
            "🧠 Interpretation of the Result"
        )

        st.write(
            f"""
            The submitted text was classified into the
            **{predicted_class}** category based on linguistic
            patterns learned from the training data.
            """
        )

        st.write(
            """
            The system examines patterns in language rather
            than making a clinical assessment of the individual
            who produced the text.
            """
        )

        # ====================================================
        # INPUT USED
        # ====================================================

        with st.expander(
            "📝 View Text Used for Analysis"
        ):

            st.write(
                user_text
            )

        # ====================================================
        # FEATURE ARCHITECTURE
        # ====================================================

        st.divider()

        st.subheader(
            "🔬 Linguistic Feature Architecture"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.info(
                """
                ### 📝 Word TF-IDF

                Represents word-level linguistic patterns,
                vocabulary usage and word combinations.
                """
            )

        with col2:

            st.info(
                """
                ### 🔤 Character TF-IDF

                Represents character-level and subword
                patterns, including partial word structures
                and spelling variations.
                """
            )

        # ====================================================
        # ANALYSIS SUMMARY
        # ====================================================

        st.divider()

        st.subheader(
            "🎙️ Voice / Text Analysis"
        )

        if input_method == "🎙️ Voice Input":

            st.success(
                """
                🎙️ **Voice analysis completed**

                Your spoken input was converted to text
                and the resulting text was passed through
                the linguistic classification pipeline.
                """
            )

        else:

            st.success(
                """
                ⌨️ **Text analysis completed**

                The submitted written text was passed
                through the linguistic classification
                pipeline.
                """
            )

        # ====================================================
        # AUTOMATIC FEATURE GENERATION
        # ====================================================

        st.divider()

        st.subheader(
            "📌 Automatic Linguistic Feature Generation"
        )

        st.success(
            """
            **Prediction input: Written or spoken language**

            The system automatically converts the submitted
            language into Word TF-IDF and Character TF-IDF
            feature representations.

            No manually entered clinical or demographic
            variables are required for prediction.
            """
        )

        # ====================================================
        # RESEARCH DISCLAIMER
        # ====================================================

        st.divider()

        st.warning(
            """
            ### ⚠️ Research Disclaimer

            This system is an AI-based linguistic early-warning
            research prototype.

            It identifies statistical linguistic patterns
            associated with predefined categories in the
            training dataset.

            The system:

            - does not diagnose mental disorders;
            - does not determine whether a person has a
              mental-health condition;
            - does not replace qualified professionals;
            - does not make clinical decisions;
            - should not be used as the sole basis for
              intervention;
            - should not be interpreted as a medical or
              psychological diagnosis.

            A prediction represents a machine-learning
            classification of written or transcribed language
            and should be interpreted within the limitations
            of the dataset, features and trained model.
            """
        )
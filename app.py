
import streamlit as st
import joblib
import pandas as pd
import plotly.express as px
from datetime import datetime
from src.report import create_report
from src.predict_sentiment import predict_sentiment
# Load Model
model = joblib.load("models/sarcasm_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

# Page Config
st.set_page_config(
    page_title="AI Sarcasm Detector",
    page_icon="🤖",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

.stApp{
background:linear-gradient(
135deg,
#0f172a,
#1e293b,
#312e81
);
}

.stButton>button{
width:100%;
height:3em;
border-radius:15px;
font-weight:bold;
background:linear-gradient(
90deg,
#7c3aed,
#2563eb
);
color:white;
border:none;
}

[data-testid="metric-container"]{
background:rgba(255,255,255,0.08);
border:1px solid #7c3aed;
padding:15px;
border-radius:15px;
}

</style>
""", unsafe_allow_html=True)


# Sidebar

st.sidebar.markdown("""
<h1 style="
text-align:center;
color:white;
font-family:Georgia;
font-size:32px;
">
🤖 AI Sarcasm Detector
</h1>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="
background:linear-gradient(
135deg,
#7c3aed,
#2563eb
);
padding:20px;
border-radius:20px;
color:white;
text-align:center;
font-size:22px;
font-weight:bold;
">

🎭 Understanding Meaning
Beyond Words

</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("<br>", unsafe_allow_html=True)

st.sidebar.markdown("""
<div style="
background:rgba(255,255,255,0.08);
padding:20px;
border-radius:20px;
color:white;
line-height:2;
font-size:16px;
">

✨ Sarcasm is the art of saying
one thing and meaning another.

<br>

🧠 AI that listens beyond
the literal meaning.

<br>

💬 Words say one thing,
sarcasm means another.

<br>

🎯 Detecting hidden intent
through Natural Language Processing.

</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("<br>", unsafe_allow_html=True)

st.sidebar.markdown("""
<div style="
background:linear-gradient(
135deg,
#10b981,
#059669
);
padding:20px;
border-radius:20px;
color:white;
text-align:center;
font-size:18px;
font-weight:bold;
">

💡 "Sarcasm is truth
wearing a funny disguise."

</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("<br>", unsafe_allow_html=True)

st.sidebar.markdown("""
<div style="
background:linear-gradient(
135deg,
#f59e0b,
#ea580c
);
padding:18px;
border-radius:20px;
color:white;
text-align:center;
font-size:16px;
font-weight:bold;
">

🚀 Powered by

Machine Learning & NLP

</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div style="
text-align:center;
color:#d1d5db;
font-size:18px;
">

👩‍💻 Developed by

<b>Dhivya P</b>

</div>
""", unsafe_allow_html=True)



# Header
st.markdown("""
<h1 style='text-align:center;color:white;'>
🤖 AI-Powered Sarcasm Detection
</h1>
""", unsafe_allow_html=True)

st.caption(
    "Detect sarcasm in headlines and social media text using Machine Learning"
)

# Session State
if "history" not in st.session_state:
    st.session_state.history = []

# Prediction Function
def predict_sarcasm(text):

    x = vectorizer.transform([text])

    prediction = model.predict(x)[0]

    probability = model.predict_proba(x)[0]

    confidence = round(
        max(probability) * 100,
        2
    )

    if prediction == 1:
        label = "Sarcastic"
    else:
        label = "Non-Sarcastic"

    return label, confidence

# Input
text = st.text_area(
    "Enter Text",
    height=150,
    placeholder="Enter a headline, tweet, comment or social media text..."
)

# Analyze
if st.button("🔍 Analyze"):

    if text.strip():

        label, confidence = predict_sarcasm(text)

        sentiment_label, sentiment_confidence = predict_sentiment(
         text
     )

        create_report(
            text,
            label,
            confidence
        )

        col1, col2 = st.columns(2)

        with col1:

            if label == "Sarcastic":

                st.markdown(f"""
                <div style="
                background:linear-gradient(
                90deg,#ef4444,#dc2626);
                padding:20px;
                border-radius:15px;
                text-align:center;
                color:white;
                font-size:24px;
                font-weight:bold;">
                ⚠ Sarcastic
                </div>
                """,
                unsafe_allow_html=True)

            else:

                st.markdown(f"""
                <div style="
                background:linear-gradient(
                90deg,#10b981,#059669);
                padding:20px;
                border-radius:15px;
                text-align:center;
                color:white;
                font-size:24px;
                font-weight:bold;">
                ✅ Non-Sarcastic
                </div>
                """,
                unsafe_allow_html=True)

        with col2:

            st.metric(
                "Confidence Score",
                f"{confidence}%"
            )

        st.subheader("📈 Confidence Gauge")
        st.progress(int(confidence))

        try:

            with open(
                "reports/predictions.pdf",
                "rb"
            ) as file:

                st.download_button(
                    label="📄 Download PDF Report",
                    data=file,
                    file_name="Sarcasm_Report.pdf",
                    mime="application/pdf"
                )

        except:
            st.warning("PDF not generated.")

        st.session_state.history.append({

            "Time":
            datetime.now().strftime("%H:%M:%S"),

            "Text":
            text,

            "Sarcasm":
            label,

            "Sentiment":
            sentiment_label,

            "Sarcasm Confidence":
            confidence,

            "Sentiment Confidence":
            sentiment_confidence
        })
    else:
        st.warning("Please enter text.")


# History & Dashboard
if len(st.session_state.history) > 0:

    st.markdown("---")
    st.subheader("📜 Prediction History")

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    st.markdown("---")
    st.subheader("📊 Analytics Dashboard")

    # Sarcasm Metrics

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Predictions",
        len(history_df)
    )

    col2.metric(
        "Sarcastic",
        len(
            history_df[
                history_df["Sarcasm"]
                == "Sarcastic"
            ]
        )
    )

    col3.metric(
        "Non-Sarcastic",
        len(
            history_df[
                history_df["Sarcasm"]
                == "Non-Sarcastic"
            ]
        )
    )

    # Sentiment Metrics

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Positive",
        len(
            history_df[
                history_df["Sentiment"]
                == "Positive"
            ]
        )
    )

    col5.metric(
        "Negative",
        len(
            history_df[
                history_df["Sentiment"]
                == "Negative"
            ]
        )
    )

    col6.metric(
        "Neutral",
        len(
            history_df[
                history_df["Sentiment"]
                == "Neutral"
            ]
        )
    )

    prediction_counts = (
        history_df["Sarcasm"]
        .value_counts()
    )

    chart1, chart2 = st.columns(2)

    with chart1:

        fig = px.pie(
            values=prediction_counts.values,
            names=prediction_counts.index,
            hole=0.45,
            title="Sarcasm Distribution"
        )

        fig.update_layout(
            width=500,
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=False
        )

    with chart2:

        bar_df = prediction_counts.reset_index()

        bar_df.columns = [
            "Prediction",
            "Count"
        ]

        fig2 = px.bar(
            bar_df,
            x="Prediction",
            y="Count",
            color="Prediction",
            title="Sarcasm Count"
        )

        fig2.update_layout(
            width=500,
            height=400
        )

        st.plotly_chart(
            fig2,
            use_container_width=False
        )


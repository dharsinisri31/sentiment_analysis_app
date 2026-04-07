import streamlit as st
import pandas as pd
import re
from PyPDF2 import PdfReader
from textblob import TextBlob
import plotly.express as px
from collections import Counter

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Sentiment Analysis App", layout="wide")

st.title("📊 Product Review Sentiment Analysis")
st.markdown("### Upload PDF with Product Reviews")

uploaded_file = st.file_uploader("Drag and drop file here", type=["pdf"])

# -------------------------------
# BEFORE UPLOAD UI
# -------------------------------
if not uploaded_file:
    st.info("👉 Please upload a PDF file containing product reviews to begin analysis")

    st.markdown("## How to use:")
    st.markdown("""
    1. Upload a PDF file with product reviews  
    2. App extracts and analyzes each review  
    3. View charts and statistics  
    4. Download results  
    """)

    st.markdown("## Features:")
    st.markdown("""
    - Sentiment classification  
    - Polarity score  
    - Interactive charts  
    - Filterable table  
    - CSV export  
    """)

# -------------------------------
# FUNCTIONS
# -------------------------------
def extract_text(pdf):
    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def split_reviews(text):
    # Try multiple splitting strategies
    reviews = re.split(r'\n\s*\n|\.\s+', text)

    # Clean and filter
    reviews = [
        r.strip() for r in reviews
        if r.strip() and len(r.strip()) > 30
    ]

    return reviews



def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0.1:
        return "Positive", polarity
    elif polarity < -0.1:
        return "Negative", polarity
    else:
        return "Neutral", polarity


# -------------------------------
# MAIN APP
# -------------------------------
if uploaded_file:

    text = extract_text(uploaded_file)
    reviews = split_reviews(text)

    st.success(f"✅ Successfully extracted {len(reviews)} reviews")

    if len(reviews) == 0:
        st.warning("No valid reviews found")
        st.stop()

    # Create DataFrame
    data = []
    for i, review in enumerate(reviews):
        label, polarity = get_sentiment(review)

        data.append({
            "Review_ID": i + 1,
            "Review": review,
            "Sentiment": label,
            "Polarity_Score": round(polarity, 3)
        })

    df = pd.DataFrame(data)

    # -------------------------------
    # METRICS
    # -------------------------------
    avg_score = df["Polarity_Score"].mean()
    most_common = Counter(df["Sentiment"]).most_common(1)[0][0]

    col1, col2 = st.columns(2)
    col1.metric("Average Polarity Score", f"{avg_score:.3f}")
    col2.metric("Most Common Sentiment", most_common)

    # -------------------------------
    # CHARTS (FIXED)
    # -------------------------------
    st.subheader("📊 Sentiment Analysis Charts")

    sentiment_counts = df["Sentiment"].value_counts().reset_index()
    sentiment_counts.columns = ["Sentiment", "Count"]

    col1, col2 = st.columns(2)

    # PIE CHART
    if not sentiment_counts.empty:
        fig_pie = px.pie(
            sentiment_counts,
            names="Sentiment",
            values="Count",
            title="Sentiment Distribution",
            color="Sentiment",
            color_discrete_map={
                "Positive": "green",
                "Negative": "red",
                "Neutral": "blue"
            }
        )
        col1.plotly_chart(fig_pie, use_container_width=True)
    else:
        col1.warning("No data for pie chart")

    # BAR CHART
    if not sentiment_counts.empty:
        fig_bar = px.bar(
            sentiment_counts,
            x="Sentiment",
            y="Count",
            title="Sentiment Count",
            color="Sentiment",
            color_discrete_map={
                "Positive": "green",
                "Negative": "red",
                "Neutral": "blue"
            }
        )
        col2.plotly_chart(fig_bar, use_container_width=True)
    else:
        col2.warning("No data for bar chart")

    # HISTOGRAM
    if not df.empty:
        st.subheader("Polarity Score Distribution")

        fig_hist = px.histogram(
            df,
            x="Polarity_Score",
            nbins=30
        )

        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.warning("No data for histogram")

    # -------------------------------
    # FILTER TABLE
    # -------------------------------
    st.subheader("📝 Review Details")

    selected = st.multiselect(
        "Filter by Sentiment",
        ["Positive", "Negative", "Neutral"],
        default=["Positive", "Negative", "Neutral"]
    )

    filtered_df = df[df["Sentiment"].isin(selected)]

    if not filtered_df.empty:
        st.dataframe(filtered_df, use_container_width=True)
    else:
        st.warning("No data matches filter")

    # -------------------------------
    # INDIVIDUAL REVIEW (YOUR REQUIREMENT)
    # -------------------------------
    st.subheader("🔍 Individual Review Analysis")

    review_id = st.selectbox("Select Review ID", df["Review_ID"])

    selected_row = df[df["Review_ID"] == review_id]

    if not selected_row.empty:
        row = selected_row.iloc[0]

        st.write(f"### Review ID: {row['Review_ID']}")
        st.write(f"**Sentiment:** {row['Sentiment']}")
        st.write(f"**Polarity Score:** {row['Polarity_Score']}")

        st.info(row["Review"])
    else:
        st.warning("No review found")

    # -------------------------------
    # DOWNLOAD CSV
    # -------------------------------
    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Results as CSV",
        csv,
        "sentiment_results.csv",
        "text/csv"
    )

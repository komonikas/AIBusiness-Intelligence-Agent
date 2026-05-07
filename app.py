import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob

# ---------------- PAGE SETTINGS ---------------- #

st.set_page_config(
    page_title="AI Business Intelligence Agent",
    page_icon="🤖",
    layout="wide"
)



st.title("🤖 AI Powered Business Intelligence Agent")
st.subheader("Customer Sentiment Analysis Dashboard")




df = pd.read_csv("amazon_reviews.csv")



df = df.dropna()

df['Customer_Review'] = df['Customer_Review'].astype(str)

df['Customer_Review'] = df['Customer_Review'].str.lower()



def get_sentiment(text):

    score = TextBlob(text).sentiment.polarity

    if score > 0:
        return "Positive"

    elif score < 0:
        return "Negative"

    else:
        return "Neutral"



df['Predicted_Sentiment'] = df['Customer_Review'].apply(
    get_sentiment
)



positive = df[
    df['Predicted_Sentiment'] == "Positive"
].shape[0]

negative = df[
    df['Predicted_Sentiment'] == "Negative"
].shape[0]

neutral = df[
    df['Predicted_Sentiment'] == "Neutral"
].shape[0]

total = len(df)

st.subheader("📊 KPI Metrics")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Reviews", total)

col2.metric("Positive Reviews", positive)

col3.metric("Negative Reviews", negative)

col4.metric("Neutral Reviews", neutral)


st.subheader("📈 Sentiment Visualization")

col5, col6 = st.columns(2)


with col5:

    fig1, ax1 = plt.subplots()

    df['Predicted_Sentiment'].value_counts().plot.pie(
        autopct='%1.1f%%',
        ax=ax1
    )

    ax1.set_ylabel("")

    ax1.set_title("Sentiment Distribution")

    st.pyplot(fig1)


with col6:

    fig2, ax2 = plt.subplots()

    df['Predicted_Sentiment'].value_counts().plot(
        kind='bar',
        ax=ax2
    )

    ax2.set_title("Sentiment Count")

    ax2.set_xlabel("Sentiment")

    ax2.set_ylabel("Count")

    st.pyplot(fig2)



st.subheader("📉 Sentiment Trend")

fig3, ax3 = plt.subplots()

df['Predicted_Sentiment'].value_counts().plot(
    kind='line',
    marker='o',
    ax=ax3
)

ax3.set_title("Sentiment Trend")

ax3.set_xlabel("Sentiment")

ax3.set_ylabel("Count")

st.pyplot(fig3)



st.subheader("💬 AI Business Chatbot")

query = st.text_input(
    "Ask your question",
    placeholder="Example: overall sentiment"
)



if query:

    query = query.lower()

    if "overall sentiment" in query:

        st.success("Overall Sentiment Distribution")

        st.write(
            df['Predicted_Sentiment'].value_counts()
        )

    elif "top complaints" in query:

        st.error("Top Customer Complaints")

        negative_reviews = df[
            df['Predicted_Sentiment'] == "Negative"
        ]

        st.write(
            negative_reviews[
                'Customer_Review'
            ].head(10)
        )

    elif "positive reviews" in query:

        st.success(
            f"Positive Reviews Count: {positive}"
        )

    elif "negative reviews" in query:

        st.error(
            f"Negative Reviews Count: {negative}"
        )

    elif "neutral reviews" in query:

        st.info(
            f"Neutral Reviews Count: {neutral}"
        )

    elif "recommendation" in query:

        st.warning("""
        Business Recommendations:

        • Improve delivery system

        • Enhance packaging quality

        • Improve customer support

        • Monitor feedback continuously

        • Use AI for customer intelligence
        """)

    else:

        st.warning(
            "Please ask a valid question."
        )



st.subheader("📁 Dataset Preview")

st.dataframe(df.head(20))



st.markdown("---")

st.markdown(
    "Developed for MGNM521 - Disruptive Technologies"
)
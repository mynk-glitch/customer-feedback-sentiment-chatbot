import streamlit as st
from transformers import pipeline
import easyocr
from PIL import Image
import numpy as np
import pandas as pd
import random

# Page Configuration
st.set_page_config(page_title="Customer Feedback & Sentiment Bot", page_icon="🤖", layout="wide")

# Custom UI Styling for a Gorgeous Gradient Hero Banner & Compact Expanders
st.markdown("""
    <style>
    .hero-container {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 25px -5px rgba(79, 70, 229, 0.4);
        margin-bottom: 2rem;
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        letter-spacing: -0.5px;
        color: white !important;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        opacity: 0.95;
        font-weight: 400;
        background: rgba(255, 255, 255, 0.15);
        display: inline-block;
        padding: 0.4rem 1.2rem;
        border-radius: 50px;
        margin-top: 0.5rem;
        backdrop-filter: blur(5px);
    }
    </style>
    
    <div class="hero-container">
        <div class="hero-title">🤖 Customer Feedback & Sentiment Analysis Chatbot</div>
        <div class="hero-subtitle"><b>Group 13</b> &bull; Jitanshu Yadav (12519222) | Mukul (12522681) | Deepika (12517401)</div>
    </div>
""", unsafe_allow_html=True)

# Load AI Sentiment Pipeline (Cached)
@st.cache_resource
def load_sentiment_model():
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

# Load OCR Reader for Photos
@st.cache_resource
def load_ocr_reader():
    return easyocr.Reader(['en'])

with st.spinner("🚀 Initializing AI models... Please wait a moment."):
    sentiment_analyzer = load_sentiment_model()
    ocr_reader = load_ocr_reader()

# Sidebar Navigation & Utilities
app_mode = st.sidebar.radio("⚡ Navigation Hub", ["💬 Live Support Bot", "📸 Photo Analyzer", "📊 Analytics & Reports"])

st.sidebar.markdown("---")
if st.sidebar.button("🗑️ Reset Session History"):
    st.session_state.chat_history = []
    st.rerun()

# Initialize session history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- MODULE 1: LIVE SUPPORT BOT ---
if app_mode == "💬 Live Support Bot":
    st.subheader("💬 AI Customer Support Assistant")
    st.write("Chat naturally with the support bot. Technical AI metrics and urgency levels are neatly tucked away inside clean expandable cards.")

    # Render previous messages from history
    for item in st.session_state.chat_history:
        avatar_icon = "📸" if item.get("source") == "photo" else ("🤖" if item["role"] == "assistant" else "👤")
        with st.chat_message(item["role"], avatar=avatar_icon):
            st.markdown(item["content"])
            if item["role"] == "assistant" and "label" in item:
                with st.expander("🔍 View AI Model Diagnostics & Urgency"):
                    st.markdown(f"**Sentiment Classification:** `{item['label']}`")
                    st.markdown(f"**Confidence Score:** `{item['score']:.1f}%`")
                    st.markdown(f"**Ticket Priority:** `{item.get('priority', 'Standard')}`")

    # User input chat box
    user_input = st.chat_input("Type your review or issue here...")
    
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        # Check conversation context memory
        last_assistant_msg = ""
        for m in reversed(st.session_state.chat_history):
            if m["role"] == "assistant":
                last_assistant_msg = m["content"]
                break

        cleaned_input = user_input.strip().lower()

        # CONTEXT CHECK: Robust handling for human support confirmation
        support_triggers = ["human", "support", "executive", "agent", "connect", "talk", "person"]
        is_accepting_help = any(word in cleaned_input for word in ["yes", "yeah", "yep", "sure", "ok", "okay", "y", "connect"])

        if ("human support executive" in last_assistant_msg.lower() or any(t in last_assistant_msg.lower() for t in support_triggers)) and is_accepting_help:
            diagnosis = "Support Escalation Confirmed"
            bot_reply = (
                "🎧 **Connecting you to a live support executive right now!**\n\n"
                "Your priority ticket has been generated and routed to our human desk. "
                "You can also reach our 24/7 helpline directly at **1800-FEEDBACK (1800-333-3225)** or email us at **support@feedback-bot.com**.\n\n"
                "An agent will join this secure session momentarily. Thank you for your patience!"
            )
            label = "NEGATIVE"
            score = 100.0
            priority = "🚨 Critical Priority"
        else:
            # Standard AI Sentiment Inference
            result = sentiment_analyzer(user_input)[0]
            label = result['label']
            score = result['score'] * 100

            if label == "POSITIVE":
                diagnosis = "Positive Review Detected"
                priority = "🟢 Low Priority (Satisfied)"
                responses = [
                    "That is wonderful to hear! 🌟 Thanks for the fantastic feedback.\n\n*Would you like to share what specific feature you enjoyed the most?*",
                    "We are absolutely thrilled by your kind words! 😊\n\n*Is there anything else we can help you with today?*"
                ]
            else:
                diagnosis = "User Feeling Low / Negative Issue Detected"
                priority = "⚠️ High Priority (Issue Flagged)"
                responses = [
                    "I sense you might be feeling low or frustrated about something. 🙇‍♂️ I'm truly sorry—let me prioritize this for our support team right away.\n\n*Could you provide a few more details so we can fix this for you immediately?*",
                    "It sounds like you're having a difficult experience, and I completely understand your frustration. 📉\n\n*Would you like me to connect you with a human support executive right now?*"
                ]
            
            bot_reply = random.choice(responses)

        # Append bot response and log for analytics
        chat_entry = {
            "role": "assistant", 
            "content": bot_reply, 
            "label": label, 
            "score": score,
            "priority": priority,
            "text": user_input
        }
        st.session_state.chat_history.append(chat_entry)
        
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(bot_reply)
            with st.expander("🔍 View AI Model Diagnostics & Urgency"):
                st.markdown(f"**Sentiment Classification:** `{label}`")
                st.markdown(f"**Confidence Score:** `{score:.1f}%`")
                st.markdown(f"**Ticket Priority:** `{priority}`")

# --- MODULE 2: PHOTO ANALYZER ---
elif app_mode == "📸 Photo Analyzer":
    st.subheader("📸 Photo & Review Sentiment Intelligence")
    st.write("Upload any review photo or screenshot to extract text via OCR, analyze sentiment, and automatically log it into the analytics reports.")

    uploaded_file = st.file_uploader("Upload Review Image (.png, .jpg, .jpeg)", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Review Image", use_column_width=True)

        if st.button("🔍 Extract Text & Run AI Analysis", type="primary"):
            with st.spinner("Processing image via OCR & analyzing customer mood..."):
                image_np = np.array(image)
                ocr_results = ocr_reader.readtext(image_np, detail=0)
                extracted_text = " ".join(ocr_results)

                st.markdown("### 📝 Extracted Review Text:")
                st.info(extracted_text if extracted_text.strip() else "No text detected. Please upload a sharper image.")

                if extracted_text.strip():
                    analysis = sentiment_analyzer(extracted_text[:512])[0]
                    pol = analysis['label']
                    conf = analysis['score'] * 100
                    priority = "⚠️ High Priority" if pol == "NEGATIVE" else "🟢 Low Priority"

                    st.markdown("### 🧠 AI Intelligence Report:")
                    st.markdown(f"- **Detected Mood:** `{'🟢 Positive Review' if pol == 'POSITIVE' else '🔴 Negative / Issue'}`")
                    st.markdown(f"- **Confidence Score:** `{conf:.1f}%`")
                    st.markdown(f"- **Ticket Priority:** `{priority}`")

                    photo_log_entry = {
                        "role": "assistant",
                        "content": f"📸 **Photo OCR Analysis Result**\n*Extracted Text:* {extracted_text[:150]}...",
                        "label": pol,
                        "score": conf,
                        "priority": priority,
                        "text": f"[PHOTO OCR]: {extracted_text}",
                        "source": "photo"
                    }
                    st.session_state.chat_history.append(photo_log_entry)
                    st.success("✅ Successfully analyzed and logged into Analytics & Reports!")

# --- MODULE 3: ANALYTICS & REPORTS ---
elif app_mode == "📊 Analytics & Reports":
    st.subheader("📊 Live Session Analytics Dashboard")
    st.write("Track overall customer satisfaction metrics across chat interactions and photo uploads.")

    all_data = [item for item in st.session_state.chat_history if "label" in item]

    if len(all_data) > 0:
        df = pd.DataFrame(all_data)
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Interactions Processed", len(df))
        col2.metric("Positive Reviews", len(df[df['label'] == 'POSITIVE']))
        col3.metric("Negative / Feeling Low", len(df[df['label'] == 'NEGATIVE']))

        st.markdown("### 📈 Sentiment Breakdown")
        st.bar_chart(df['label'].value_counts())

        st.markdown("### 📋 Recent Evaluated Interactions")
        st.dataframe(df[['text', 'label', 'score', 'priority']])

        st.markdown("### 📥 Export Session Report")
        csv = df[['text', 'label', 'score', 'priority']].to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Complete Report (.CSV)",
            data=csv,
            file_name='feedback_sentiment_report.csv',
            mime='text/csv',
        )
    else:
        st.warning("⚠️ No interaction data yet! Try chatting with the **Live Support Bot** or parsing a review photo first.")
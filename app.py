import streamlit as st
from src.predict import predict_spam

st.set_page_config(
    page_title="AI Email Spam Detector",
    page_icon="📧",
    layout="centered",
)

st.title("📧 Email Spam Detector ML Application")
st.markdown(
    "Enter any email text below to analyze whether it is "
    "**Legitimate (Ham)** or **Unsolicited (Spam)**."
)

email_input = st.text_area(
    "Paste Email Content:",
    height=180,
    placeholder="e.g., Dear Customer, your account security needs urgent verification...",
)

col1, col2 = st.columns([1, 4])
with col1:
    analyze_btn = st.button("🔍 Analyze", type="primary")
with col2:
    clear_btn = st.button("Reset Text")

if clear_btn:
    st.rerun()

if analyze_btn:
    if not email_input.strip():
        st.warning("Please enter email text before running analysis.")
    else:
        res = predict_spam(email_input)
        spam_prob = res["spam_probability"] * 100
        ham_prob = res["ham_probability"] * 100

        st.divider()
        if res["label"] == "SPAM":
            st.error(f"🚨 SPAM DETECTED (Confidence: {res['confidence'] * 100:.1f}%)")
            st.write("This email exhibits characteristics of unsolicited spam or phishing.")
        else:
            st.success(f"✅ CLEAN / HAM EMAIL (Confidence: {res['confidence'] * 100:.1f}%)")
            st.write("This email appears legitimate.")

        with st.expander("Technical Preprocessing Breakdown"):
            st.write("**Cleaned & Stemmed Tokens:**", res["cleaned_text"])
            st.write("**Spam Probability Score:**", f"{spam_prob:.2f}%")
            st.write("**Ham Probability Score:**", f"{ham_prob:.2f}%")
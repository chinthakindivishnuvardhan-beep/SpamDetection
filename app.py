
import streamlit as st
import joblib

# Configure the application
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="centered"
)

# Load the trained model
model = joblib.load("spam_detection_model.pkl")

# Application heading
st.title("📩 SMS Spam Detection")
st.caption("Machine Learning Based Text Classification")

st.divider()

# Project description
st.write(
    "This application uses a trained Machine Learning model "
    "to classify SMS messages as Spam or Ham."
)

# Message input section
st.header("Check Your Message")

message = st.text_area(
    "Enter your SMS message:",
    placeholder="Type or paste your message here..."
)

# Prediction button
if st.button("Predict Message", use_container_width=True):

    if not message.strip():
        st.warning("Please enter a message first.")

    else:
        prediction = model.predict([message])[0]

        st.divider()
        st.subheader("Prediction Result")

        if prediction.lower() == "spam":
            st.error("🚨 SPAM DETECTED!")

        else:
            st.success("✅ This message is HAM (Not Spam).")

# Sidebar
st.sidebar.title("About This Project")

st.sidebar.write(
    "SMS Spam Detection using Machine Learning."
)

st.sidebar.write(
    "Model: Tuned Linear Support Vector Machine (SVM)"
)

st.sidebar.write(
    "Text Vectorization: TF-IDF"
)

st.sidebar.divider()

st.sidebar.caption("Built using Python and Streamlit.")

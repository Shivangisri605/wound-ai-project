import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
from prediction import predict_wound_severity
from tracker import WoundTracker
import json
from datetime import datetime

st.set_page_config(page_title="Wound AI Analysis", layout="wide")

st.title("🏥 Wound Severity Analysis System")
st.markdown("AI-powered wound assessment and tracking")

# Initialize session state
if 'tracker' not in st.session_state:
    st.session_state.tracker = WoundTracker()

# Sidebar for navigation
page = st.sidebar.selectbox("Select Page", ["Analysis", "Tracker", "Settings"])

if page == "Analysis":
    st.header("Wound Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload Wound Image")
        uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Convert to CV2 format
            img_array = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Predict severity
            with st.spinner("Analyzing wound..."):
                severity, confidence = predict_wound_severity(img_array)
            
            with col2:
                st.subheader("Analysis Results")
                st.metric("Severity Level", severity, f"{confidence:.2%} confidence")
                
                # Color coding based on severity
                if severity == "Critical":
                    st.error("⚠️ Immediate medical attention required")
                elif severity == "Severe":
                    st.warning("⚠️ Urgent medical attention needed")
                elif severity == "Moderate":
                    st.info("ℹ️ Medical attention recommended")
                else:
                    st.success("✅ Minor wound - Monitor closely")
                
                # Save analysis
                if st.button("Save Analysis"):
                    st.session_state.tracker.add_record({
                        'timestamp': datetime.now(),
                        'severity': severity,
                        'confidence': float(confidence),
                        'filename': uploaded_file.name
                    })
                    st.success("Analysis saved!")

elif page == "Tracker":
    st.header("Wound Tracking History")
    
    records = st.session_state.tracker.get_records()
    if not records.empty:
        st.dataframe(records)
        
        if st.button("Clear History"):
            st.session_state.tracker.clear_records()
            st.success("History cleared!")
    else:
        st.info("No records yet. Start by analyzing wounds.")

elif page == "Settings":
    st.header("Settings")
    st.write("Model Configuration")
    
    confidence_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.7)
    st.write(f"Current threshold: {confidence_threshold}")
    
    if st.button("Reset to Default"):
        st.info("Settings reset!")

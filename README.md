# Wound AI Analysis System

An AI-powered wound severity assessment and tracking system using deep learning.

## Features
- **Wound Analysis**: Upload images for automated severity assessment
- **Severity Levels**: Minor, Moderate, Severe, Critical
- **Tracking**: Historical record keeping of all analyses
- **Confidence Scores**: Model confidence for each prediction

## Project Structure
```
wound_ai_project/
├── app.py              # Main Streamlit application
├── prediction.py       # ML model and prediction logic
├── tracker.py          # Wound record tracking
├── test_setup.py       # Setup validation
├── data/               # Data storage
├── models/             # Trained models
└── requirements.txt    # Project dependencies
```

## Installation

1. Create virtual environment (already done)
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

Run setup validation:
```bash
python test_setup.py
```

## System Requirements
- Python 3.8+
- OpenCV
- TensorFlow
- Streamlit

## Model Info
The system uses a CNN-based model to classify wound severity based on image analysis.

## Data Privacy
All records are stored locally in the data/ directory.

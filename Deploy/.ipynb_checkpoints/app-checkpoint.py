import streamlit as st
import joblib

@st.cache(allow_output_mutation=True)
def load_models():
    pipe = joblib.load("model_pipeline.joblib")
    le   = joblib.load("label_encoder.joblib")
    return pipe, le

pipe, le = load_models()

# Map GICS codes → human names
sector_names = {
    '10': 'Energy',
    '15': 'Materials',
    '20': 'Industrials',
    '25': 'Consumer Discretionary',
    '30': 'Consumer Staples',
    '35': 'Health Care',
    '40': 'Financials',
    '45': 'Information Technology',
    '50': 'Communication Services',
    '55': 'Utilities',
    '60': 'Real Estate',
    '99': 'Other',
}

st.title("Résumé Industry Classifier")

text = st.text_area("Paste résumé text here:")

if st.button("Classify"):
    # 1) Word-count guard
    word_count = len(text.split())
    if word_count < 500:
        st.warning(f"Please enter at least 500 words (you entered {word_count}).")
    else:
        # 2) Raw prediction (this is an encoded label)
        raw_pred = pipe.predict([text])[0]
        
        # 3) Decode to GICS code string (e.g. "40")
        pred_code = le.inverse_transform([raw_pred])[0]
        
        # 4) Lookup human‐readable name, fallback to code if missing
        pred_name = sector_names.get(pred_code, pred_code)
        
        # 5) Display
        st.success(f"Predicted GICS Sector: **{pred_name}**")

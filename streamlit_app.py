import os
import tempfile
import streamlit as st   # ✅ FIXED
import numpy as np
from PIL import Image
from pipeline import load_image, preprocess_image
from model import predict_from_image
import joblib
import matplotlib.pyplot as plt

MODEL_PATH = 'saved_model'


def get_model():
    return joblib.load("model.pkl")


def main():
    st.set_page_config(page_title='Lung Cancer Detection', page_icon='🩺', layout='centered')
    st.title('🫁 AI Lung Cancer Detection System')
    st.info("📈 Model Accuracy: ~75%")
    st.write('Upload a chest image (DICOM/JPEG/PNG) to get a prediction from the CNN pipeline.')


    uploaded_file = st.file_uploader('Upload chest image', type=['png', 'jpg', 'jpeg', 'dcm'])
    if uploaded_file is None:
        st.info('Upload an image to start prediction.')
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        img = load_image(tmp_path)
    except Exception as e:
        st.error(f'Could not read file: {e}')
        return

    st.markdown('### Original Image')
    if img.ndim == 2:
        st.image(img, width=700, clamp=True)
    else:
        st.image(Image.fromarray(img), width=700)

    preprocessed = preprocess_image(img, target_size=(100, 100))
    st.markdown('### Preprocessed (normalized)')
    st.image((preprocessed * 255).astype(np.uint8), width=240)

    model = get_model()
    with st.spinner("Analyzing image..."):
     prediction, confidence = predict_from_image(model, preprocessed)

    # ✅ FIXED OUTPUT
    if prediction == 1.0:
        label = "Cancerous (Likely)"
    else:
        label = "Non-cancerous (Likely)"

    st.write(f"**Prediction:** {label}")
    st.write(f"**Confidence:** {confidence*100:.2f}%")

    fig, ax = plt.subplots()
    ax.bar(["No Cancer", "Cancer"], [1-confidence, confidence])
    ax.set_ylabel("Probability")
    ax.set_title("Prediction Confidence")

    st.pyplot(fig)

    st.warning("⚠️ This is an AI-based prediction. Please consult a medical professional.")

    st.markdown("### 📄 Report Summary")

    st.write("""
    - The uploaded chest X-ray image was analyzed using a Machine Learning model.
    - The system predicts whether the image shows signs of lung disease.
    - This is a preliminary automated analysis and not a medical diagnosis.
    """)

    st.markdown("---")
    st.write(" AI Lung Cancer Detection Project By Ahemath Mirsaal")

if __name__ == '__main__':
    main()
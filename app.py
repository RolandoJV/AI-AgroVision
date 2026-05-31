import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# =========================
# CONFIGURACIÓN DE PÁGINA
# =========================
st.set_page_config(
    page_title="AgroVisionAI",
    page_icon="🌿",
    layout="centered"
)

# =========================
# CARGAR MODELO
# =========================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("best_model.keras")

model = load_model()

# =========================
# INTERFAZ
# =========================
st.title("🌿 AgroVisionAI")
st.caption("Detección de enfermedades en plantas — Tomate · Maíz · Papa")
st.divider()

uploaded_file = st.file_uploader(
    "Sube una imagen de hoja o fruto",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Imagen subida", use_container_width=True)

    # Preprocesar
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predecir
    prediction = model.predict(img_array)[0][0]

    # Clases: diseased=0, healthy=1
    # sigmoid: valor cercano a 1 = healthy, cercano a 0 = diseased
    is_healthy = prediction >= 0.5
    confidence = prediction if is_healthy else 1 - prediction
    confidence_pct = round(float(confidence) * 100, 1)

    with col2:
        st.subheader("Resultado")

        if is_healthy:
            st.success(f"✅ HEALTHY — Planta saludable")
        else:
            st.error(f"⚠️ DISEASED — Planta enferma")

        st.metric("Confianza del modelo", f"{confidence_pct}%")

        st.progress(float(confidence))

        st.divider()
        st.caption(f"Valor raw del modelo: `{prediction:.4f}`")
        st.caption("0 = Diseased · 1 = Healthy")

st.divider()
st.caption(
    "Modelo: MobileNetV2 · Transfer Learning · "
    "Dataset: PlantVillage · Val accuracy: 94.2%"
)
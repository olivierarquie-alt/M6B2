"""Interface Streamlit de dessin, prédiction et correction MNIST."""

from io import BytesIO

import requests
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

API_URL = "http://fastapi:8000"


def canvas_to_png_bytes(image_data) -> bytes:
    """Convertit le canvas Streamlit en PNG 28x28 niveaux de gris.

    Args:
        image_data: tableau RGBA retourné par ``streamlit-drawable-canvas``.

    Returns:
        Image PNG sous forme de bytes.
    """
    image = Image.fromarray(image_data.astype("uint8"), "RGBA")
    image = image.convert("L").resize((28, 28))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def call_predict_api(image_bytes: bytes) -> dict:
    """Appelle la route FastAPI ``/predict``.

    Args:
        image_bytes: image PNG 28x28 issue du canvas.

    Returns:
        Réponse JSON de l'API contenant prediction, confidence et top3.
    """
    files = {"file": ("canvas.png", BytesIO(image_bytes), "image/png")}
    response = requests.post(f"{API_URL}/predict", files=files, timeout=20)
    response.raise_for_status()
    return response.json()


def call_correct_api(image_bytes: bytes, predicted: int, corrected: int, confidence: float) -> dict:
    """Appelle la route FastAPI ``/correct`` pour sauvegarder un feedback.

    Args:
        image_bytes: image PNG 28x28 issue du canvas.
        predicted: classe prédite par le modèle.
        corrected: classe corrigée par l'utilisateur.
        confidence: score de confiance associé à la prédiction.

    Returns:
        Réponse JSON de l'API indiquant le statut et l'identifiant stocké.
    """
    files = {"file": ("canvas.png", BytesIO(image_bytes), "image/png")}
    data = {"predicted": predicted, "corrected": corrected, "confidence": confidence}
    response = requests.post(f"{API_URL}/correct", files=files, data=data, timeout=20)
    response.raise_for_status()
    return response.json()


st.set_page_config(page_title="FastIA MNIST Feedback", page_icon="🔢", layout="centered")
st.title("FastIA — MNIST Feedback Loop")
st.caption("Dessinez un chiffre, obtenez une prédiction, puis corrigez si nécessaire.")

canvas = st_canvas(
    fill_color="black",
    stroke_width=18,
    stroke_color="white",
    background_color="black",
    width=280,
    height=280,
    drawing_mode="freedraw",
    key="canvas",
)

if canvas.image_data is not None:
    image_bytes = canvas_to_png_bytes(canvas.image_data)
    st.image(Image.open(BytesIO(image_bytes)).resize((140, 140)), caption="Image envoyée au modèle")

    if st.button("Prédire", type="primary"):
        result = call_predict_api(image_bytes)
        st.session_state["last_image"] = image_bytes
        st.session_state["prediction"] = result["prediction"]
        st.session_state["confidence"] = result["confidence"]
        st.session_state["top3"] = result["top3"]

if "prediction" in st.session_state:
    st.success(
        f"Prédiction : {st.session_state['prediction']} "
        f"— confiance : {st.session_state['confidence']:.2%}"
    )
    st.write("Top 3 :", st.session_state["top3"])
    corrected = st.selectbox("Correction réelle", list(range(10)), index=st.session_state["prediction"])

    if st.button("Enregistrer la correction"):
        saved = call_correct_api(
            st.session_state["last_image"],
            st.session_state["prediction"],
            corrected,
            st.session_state["confidence"],
        )
        st.info(f"Correction enregistrée — id feedback : {saved['feedback_id']}")

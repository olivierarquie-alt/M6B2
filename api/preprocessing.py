"""Fonctions de préparation d'images pour le modèle MNIST."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps


def preprocess_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Convertit une image PNG/JPG issue de l'interface en tenseur MNIST.

    Args:
        image_bytes: contenu binaire de l'image envoyée par Streamlit ou par un client API.

    Returns:
        Tableau NumPy de forme ``(1, 28, 28, 1)`` normalisé entre 0 et 1.

    Notes:
        MNIST contient des chiffres clairs sur fond sombre. La fonction inverse donc
        automatiquement l'image si le fond est majoritairement clair.
    """
    image = Image.open(BytesIO(image_bytes)).convert("L")
    image = image.resize((28, 28))
    array = np.array(image).astype("float32")

    if array.mean() > 127:
        array = np.array(ImageOps.invert(Image.fromarray(array.astype("uint8")))).astype("float32")

    array = array / 255.0
    return array.reshape(1, 28, 28, 1)


def image_bytes_to_png(image_bytes: bytes) -> bytes:
    """Normalise une image reçue en PNG 28x28 niveaux de gris.

    Args:
        image_bytes: contenu binaire de l'image source.

    Returns:
        Image PNG sous forme de bytes, prête à être archivée avec le feedback.
    """
    image = Image.open(BytesIO(image_bytes)).convert("L").resize((28, 28))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

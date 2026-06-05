"""Chargement du modèle CNN MNIST et prédiction."""

from pathlib import Path

import numpy as np
import tensorflow as tf

MODEL_PATH = Path("models/mnist_cnn.keras")
_model: tf.keras.Model | None = None


def build_fallback_model() -> tf.keras.Model:
    """Construit une architecture CNN compatible avec les poids du projet.

    Args:
        Aucun.

    Returns:
        Modèle Keras compilé. Il sert uniquement de secours si aucun modèle sauvegardé
        n'est encore disponible dans ``models/mnist_cnn.keras``.
    """
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(28, 28, 1)),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def load_model() -> tf.keras.Model:
    """Charge le modèle MNIST en mémoire avec cache applicatif.

    Args:
        Aucun.

    Returns:
        Instance Keras prête pour l'inférence.
    """
    global _model
    if _model is None:
        if MODEL_PATH.exists():
            _model = tf.keras.models.load_model(MODEL_PATH)
        else:
            _model = build_fallback_model()
    return _model


def predict_digit(image_array: np.ndarray) -> tuple[int, float, list[dict[str, float | int]]]:
    """Prédit le chiffre représenté par une image 28x28.

    Args:
        image_array: tableau de forme ``(1, 28, 28, 1)`` normalisé entre 0 et 1.

    Returns:
        Tuple ``(prediction, confidence, top3)`` où ``prediction`` est la classe
        la plus probable, ``confidence`` son score, et ``top3`` le détail des
        trois classes dominantes.
    """
    model = load_model()
    probabilities = model.predict(image_array, verbose=0)[0]
    indexes = np.argsort(probabilities)[::-1][:3]
    top3 = [{"class": int(i), "score": float(probabilities[i])} for i in indexes]
    prediction = int(indexes[0])
    confidence = float(probabilities[prediction])
    return prediction, confidence, top3

"""API FastAPI pour l'inférence MNIST et la collecte de corrections."""

from fastapi import FastAPI, File, Form, UploadFile

from api.model_loader import predict_digit
from api.preprocessing import image_bytes_to_png, preprocess_image_bytes
from api.schemas import CorrectionResponse, PredictionResponse
from api.storage import init_db, save_feedback

app = FastAPI(title="FastIA MNIST Feedback API", version="1.0.0")


@app.on_event("startup")
def startup_event() -> None:
    """Initialise les ressources de l'API au démarrage.

    Args:
        Aucun.

    Returns:
        None.
    """
    init_db()


@app.get("/health")
def health() -> dict[str, str]:
    """Vérifie que l'API répond.

    Args:
        Aucun.

    Returns:
        Dictionnaire simple indiquant l'état du service.
    """
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    """Prédit le chiffre dessiné par l'utilisateur.

    Args:
        file: fichier image envoyé en multipart/form-data sous le nom ``file``.

    Returns:
        Objet contenant la classe prédite, la confiance et le top 3.
    """
    image_bytes = await file.read()
    image_array = preprocess_image_bytes(image_bytes)
    prediction, confidence, top3 = predict_digit(image_array)
    return PredictionResponse(prediction=prediction, confidence=confidence, top3=top3)


@app.post("/correct", response_model=CorrectionResponse)
async def correct(
    predicted: int = Form(...),
    corrected: int = Form(...),
    confidence: float = Form(...),
    file: UploadFile = File(...),
) -> CorrectionResponse:
    """Stocke une correction humaine après une prédiction.

    Args:
        predicted: classe proposée par le modèle.
        corrected: classe validée par l'utilisateur.
        confidence: score de confiance retourné par ``/predict``.
        file: image source au format multipart/form-data.

    Returns:
        Statut d'enregistrement et identifiant du feedback.
    """
    image_bytes = image_bytes_to_png(await file.read())
    feedback_id = save_feedback(image_bytes, predicted, corrected, confidence)
    return CorrectionResponse(status="saved", feedback_id=feedback_id)

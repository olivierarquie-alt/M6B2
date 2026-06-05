"""Schémas Pydantic retournés par l'API FastAPI."""

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    """Réponse standard de la route /predict.

    Attributes:
        prediction: chiffre prédit entre 0 et 9.
        confidence: probabilité associée à la classe prédite.
        top3: trois classes les plus probables avec leur score.
    """

    prediction: int = Field(..., ge=0, le=9)
    confidence: float = Field(..., ge=0.0, le=1.0)
    top3: list[dict[str, float | int]]


class CorrectionResponse(BaseModel):
    """Réponse standard de la route /correct.

    Attributes:
        status: statut technique de l'enregistrement.
        feedback_id: identifiant SQLite de la correction stockée.
    """

    status: str
    feedback_id: int

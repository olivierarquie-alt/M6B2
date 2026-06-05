"""Persistance des corrections utilisateur dans SQLite."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("data/feedback.db")
RAW_DIR = Path("data/raw_feedback")


def init_db(db_path: Path = DB_PATH) -> None:
    """Crée la table de feedback si elle n'existe pas.

    Args:
        db_path: chemin vers la base SQLite à initialiser.

    Returns:
        None.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                predicted INTEGER NOT NULL,
                corrected INTEGER NOT NULL,
                confidence REAL NOT NULL,
                is_error INTEGER NOT NULL,
                source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                used_for_retraining INTEGER NOT NULL DEFAULT 0
            )
            """
        )


def save_feedback(
    image_bytes: bytes,
    predicted: int,
    corrected: int,
    confidence: float,
    source: str = "streamlit",
    db_path: Path = DB_PATH,
) -> int:
    """Enregistre une correction et son image associée.

    Args:
        image_bytes: image PNG 28x28 à stocker sur disque.
        predicted: classe prédite par le modèle, entre 0 et 9.
        corrected: classe validée/corrigée par l'utilisateur, entre 0 et 9.
        confidence: probabilité associée à la prédiction.
        source: origine du feedback, par défaut ``streamlit``.
        db_path: chemin de la base SQLite.

    Returns:
        Identifiant SQLite de la ligne insérée.
    """
    init_db(db_path)
    created_at = datetime.now(timezone.utc).isoformat()
    is_error = int(predicted != corrected)

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO feedback
            (image_path, predicted, corrected, confidence, is_error, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            ("pending", predicted, corrected, confidence, is_error, source, created_at),
        )
        feedback_id = int(cursor.lastrowid)
        image_path = RAW_DIR / f"feedback_{feedback_id}_label_{corrected}.png"
        image_path.write_bytes(image_bytes)
        conn.execute("UPDATE feedback SET image_path = ? WHERE id = ?", (str(image_path), feedback_id))

    return feedback_id


def fetch_feedback(db_path: Path = DB_PATH, only_unused: bool = False) -> list[dict]:
    """Récupère les corrections stockées pour analyse ou réentraînement.

    Args:
        db_path: chemin de la base SQLite.
        only_unused: si ``True``, ne retourne que les lignes non intégrées au réentraînement.

    Returns:
        Liste de dictionnaires représentant les lignes de feedback.
    """
    init_db(db_path)
    query = "SELECT * FROM feedback"
    if only_unused:
        query += " WHERE used_for_retraining = 0"
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute(query).fetchall()]

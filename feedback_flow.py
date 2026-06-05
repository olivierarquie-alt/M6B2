"""Flow Prefect de surveillance des erreurs et déclenchement du réentraînement."""

import subprocess

import pandas as pd
from prefect import flow, task

from api.storage import fetch_feedback

ERROR_THRESHOLD = 10


@task
def load_feedback_dataframe() -> pd.DataFrame:
    """Charge les feedbacks SQLite dans un DataFrame pandas.

    Args:
        Aucun.

    Returns:
        DataFrame contenant les corrections utilisateur et leurs métadonnées.
    """
    return pd.DataFrame(fetch_feedback())


@task
def detect_drift_candidates(df: pd.DataFrame, threshold: int = ERROR_THRESHOLD) -> list[int]:
    """Identifie les classes avec trop d'erreurs récentes.

    Args:
        df: DataFrame des feedbacks collectés.
        threshold: nombre minimal d'erreurs sur une classe pour déclencher une action.

    Returns:
        Liste des classes corrigées considérées comme problématiques.
    """
    if df.empty or "is_error" not in df:
        return []
    errors = df[df["is_error"] == 1]
    if errors.empty:
        return []
    counts = errors.groupby("corrected").size()
    return [int(label) for label, count in counts.items() if count >= threshold]


@task
def run_retraining(problem_classes: list[int]) -> bool:
    """Lance le script de réentraînement si une dérive est détectée.

    Args:
        problem_classes: classes dont le volume d'erreurs dépasse le seuil.

    Returns:
        ``True`` si un réentraînement a été lancé, sinon ``False``.
    """
    if not problem_classes:
        return False
    subprocess.run(["python", "-m", "training.retrain_optuna"], check=True)
    return True


@flow(name="mnist-feedback-monitoring")
def feedback_monitoring_flow(threshold: int = ERROR_THRESHOLD) -> dict:
    """Analyse les corrections et déclenche le cycle d'amélioration si besoin.

    Args:
        threshold: seuil d'erreurs par classe déclenchant le réentraînement.

    Returns:
        Résumé du flow : classes problématiques et statut du réentraînement.
    """
    df = load_feedback_dataframe()
    problem_classes = detect_drift_candidates(df, threshold)
    retrained = run_retraining(problem_classes)
    return {"problem_classes": problem_classes, "retrained": retrained}


if __name__ == "__main__":
    feedback_monitoring_flow()

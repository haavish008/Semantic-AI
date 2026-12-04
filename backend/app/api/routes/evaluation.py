
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException


router = APIRouter(
    prefix="/api/v1/evaluation",
    tags=["Evaluation"],
)

PROJECT_ROOT = Path(__file__).resolve().parents[4]

REPORT_PATH = (
    PROJECT_ROOT
    / "results"
    / "evaluation"
    / "model_comparison.json"
)


@router.get("")
def get_model_evaluation():
    """Return the latest saved retrieval comparison report."""

    if not REPORT_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Evaluation report not found. Run the evaluation first.",
        )

    try:
        with REPORT_PATH.open("r", encoding="utf-8") as file:
            report = json.load(file)

        return report

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=500,
            detail="Evaluation report contains invalid JSON.",
        )

    except OSError:
        raise HTTPException(
            status_code=500,
            detail="Unable to read evaluation report.",
        )

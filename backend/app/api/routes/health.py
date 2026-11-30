
from fastapi import APIRouter, HTTPException

from app.services.srresnet_service import (
    load_checkpoint_model,
    load_registry_model,
    get_model_status
)

router = APIRouter()


@router.get("/health")
def health():
    return {
        "status": "ok",
        "service": "photo-restoration-api"
    }


@router.get("/models")
def models_status():
    try:
        load_checkpoint_model()
        load_registry_model()

        return get_model_status()

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

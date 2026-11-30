from io import BytesIO

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image, UnidentifiedImageError

from app.services.srresnet_service import super_resolve

router = APIRouter()

@router.post("/super-resolution")
async def super_resolution(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents))
        result = super_resolve(image)

        buffer = BytesIO()
        result.save(buffer, format="PNG")
        buffer.seek(0)

        return StreamingResponse(
            buffer,
            media_type="image/png",
            headers={"Content-Disposition": 'attachment; filename="super_resolved.png"'}
        )

    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Fichier image invalide.")

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Erreur de restauration : {exc}")

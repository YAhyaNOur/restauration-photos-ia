from fastapi import FastAPI
from app.api.routes import health, super_resolution

app = FastAPI(
    title="AI Photo Restoration API",
    description="API de restauration d'images avec SRResNet x4.",
    version="1.0.0"
)

app.include_router(health.router)
app.include_router(super_resolution.router, prefix="/api")

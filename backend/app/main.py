import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.modules import REGISTRY
from app.routers import calibration as calibration_router, he as he_router, images, plots as plots_router, stats as stats_router, validation as validation_router, markers as markers_router

app = FastAPI(title="NeuroEYE API", version="0.1.0")

origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_origin_regex=r"https://.*\.vercel\.app",  # Vercel preview deployments
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Original-Width", "X-Original-Height"],
)


app.include_router(images.router, prefix="/images", tags=["images"])
app.include_router(calibration_router.router, prefix="/calibration", tags=["calibration"])
app.include_router(he_router.router, prefix="/he", tags=["he"])
app.include_router(stats_router.router, prefix="/stats", tags=["stats"])
app.include_router(plots_router.router, prefix="/plots", tags=["plots"])
app.include_router(validation_router.router, prefix="/validation", tags=["validation"])
app.include_router(markers_router.router, prefix="/markers", tags=["ihc-fluo"])


@app.get("/health")
def health():
    return {"status": "ok", "modules": sorted(REGISTRY.keys())}


@app.get("/modules/{name}/parameters")
def module_parameters(name: str):
    mod = REGISTRY.get(name)
    if mod is None:
        return {"error": f"unknown module '{name}'", "available": sorted(REGISTRY.keys())}
    return {"module": name, "parameters": mod.parameters}

from fastapi import FastAPI

from app.api.query import router as query_router
from app.documents import UploadSizeLimit, router

app = FastAPI(title="Regulatory RAG", version="0.1.0")
app.include_router(router)
app.include_router(query_router)
app.add_middleware(UploadSizeLimit)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


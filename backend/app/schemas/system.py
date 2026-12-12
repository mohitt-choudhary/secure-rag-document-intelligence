from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    environment: str


class ReadinessResponse(BaseModel):
    status: str
    database: str
    vector_store: str
    llm_provider: str
    llm_status: str = "ok"
    embedding_provider: str

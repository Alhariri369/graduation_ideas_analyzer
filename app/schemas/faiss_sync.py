from pydantic import BaseModel

class SyncStatusResponse(BaseModel):
    is_sync: bool
    missing_from_faiss: list[int]
    extra_in_faiss: list[int]

class MessageResponse(BaseModel):
    message: str
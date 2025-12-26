# schemas.py
from pydantic import BaseModel
from typing import List, Optional

class Message(BaseModel):
    role: str
    content: str
    sources: Optional[List[str]] = None

class SaveHistoryRequest(BaseModel):
    title: str
    messages: List[Message]
    timestamp: str
    user_id: Optional[str] = None

class HistoryResponse(BaseModel):
    id: str
    title: str
    messages: List[Message]
    timestamp: str

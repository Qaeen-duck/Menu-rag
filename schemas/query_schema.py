from pydantic import BaseModel
from typing import List, Optional


class QueryRequest(BaseModel):
    message: Optional[str] = ""
    session_id: str

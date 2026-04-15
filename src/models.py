from datetime import datetime, timezone
from typing import Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field


class Metadata(BaseModel):
    rating: Optional[int] = None
    edited: bool = False


class Entry(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: UUID = Field(default_factory=uuid4)
    model_id: str
    endpoint_type: str
    prompt: str
    prompt_hash: str
    api_result: str = Field(alias="result")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )
    metadata: Metadata = Field(default_factory=Metadata)

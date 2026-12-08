
from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class WorkspaceCreate(BaseModel):
    # Workspace names must contain 1–100 non-whitespace characters.
    name: str = Field(min_length=1, max_length=100)

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        # Remove accidental spaces around the workspace name.
        value = value.strip()

        if not value:
            raise ValueError("Workspace name cannot be empty.")

        return value


class WorkspaceUpdate(BaseModel):
    # Require a name when renaming a workspace.
    name: str = Field(min_length=1, max_length=100)

    @field_validator("name")
    @classmethod
    def normalize_name(cls, value: str) -> str:
        # Keep the same validation rules as workspace creation.
        value = value.strip()

        if not value:
            raise ValueError("Workspace name cannot be empty.")

        return value


class WorkspaceResponse(BaseModel):
    # Return the existing workspace database fields.
    id: UUID
    name: str
    created_at: datetime
    updated_at: datetime

    # Allow serialization directly from SQLAlchemy objects.
    model_config = ConfigDict(from_attributes=True)


from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field


# ---------------------------------------------------------------------
# User administration
# ---------------------------------------------------------------------

class AdminUserResponse(BaseModel):
    """Safe user information for administrative screens."""

    id: UUID
    name: str
    email: EmailStr
    role_id: UUID
    role: str
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class UserRoleUpdate(BaseModel):
    """Request body for assigning an existing role to a user."""

    role_id: UUID


# ---------------------------------------------------------------------
# Role and permission administration
# ---------------------------------------------------------------------

class AdminRoleResponse(BaseModel):
    """Existing role information with its assigned-user count."""

    id: UUID
    name: str
    description: str | None = None
    created_at: datetime
    updated_at: datetime
    user_count: int


class AdminPermissionResponse(BaseModel):
    """Permission information from the existing permissions table."""

    id: UUID
    name: str
    code: str
    description: str | None = None
    created_at: datetime


class RolePermissionResponse(BaseModel):
    """A role and its currently assigned permissions."""

    role_id: UUID
    role_name: str
    permissions: list[AdminPermissionResponse]


class RolePermissionUpdate(BaseModel):
    """Complete replacement list of permissions for an existing role."""

    permission_ids: list[UUID] = Field(default_factory=list)


# ---------------------------------------------------------------------
# Dashboard statistics
# ---------------------------------------------------------------------

class DocumentStatusStats(BaseModel):
    """Document counts grouped by processing status."""

    pending: int = 0
    processing: int = 0
    ready: int = 0
    failed: int = 0


class AdminDashboardStats(BaseModel):
    """High-level counts derived from existing database tables."""

    total_users: int
    total_documents: int
    total_workspaces: int
    total_conversations: int
    total_messages: int
    documents_by_status: DocumentStatusStats


# ---------------------------------------------------------------------
# Recent administrative activity
# ---------------------------------------------------------------------

class AdminActivityItem(BaseModel):
    """One recent event derived from an existing database record."""

    event_type: str
    description: str
    timestamp: datetime
    resource_id: UUID
    resource_name: str | None = None
    user_id: UUID | None = None
    user_name: str | None = None


class AdminActivityResponse(BaseModel):
    """Recent events returned in reverse chronological order."""

    items: list[AdminActivityItem]

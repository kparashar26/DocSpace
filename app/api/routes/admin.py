
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, or_
from sqlalchemy.orm import Session, joinedload

from app.api.deps import get_current_user, require_permission
from app.db.session import get_db
from app.models.user import User
from app.models.role import Role
from app.models.permission import Permission
from app.models.role_permission import RolePermission
from app.models.document import Document
from app.models.workspace import Workspace
from app.models.chat_conversation import ChatConversation
from app.models.chat_message import ChatMessage
from app.schemas.admin import (
    AdminUserResponse,
    UserRoleUpdate,
    AdminRoleResponse,
    AdminPermissionResponse,
    RolePermissionResponse,
    RolePermissionUpdate,
    AdminDashboardStats,
    DocumentStatusStats,
    AdminActivityItem,
    AdminActivityResponse,
)


router = APIRouter(
    prefix="/admin",
    tags=["Admin"],
    dependencies=[Depends(require_permission("users.manage"))],
)


# ---------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------

def serialize_admin_user(user: User) -> dict:
    """Return safe user fields without exposing password hashes."""

    return {
        "id": user.id,
        "name": user.name,
        "email": user.email,
        "role_id": user.role_id,
        "role": user.role.name,
        "created_at": user.created_at,
        "updated_at": user.updated_at,
    }


def get_admin_user_or_404(db: Session, user_id: UUID) -> User:
    """Load a user together with their role."""

    user = (
        db.query(User)
        .options(joinedload(User.role))
        .filter(User.id == user_id)
        .first()
    )

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found.",
        )

    return user


# ---------------------------------------------------------------------
# User management
# ---------------------------------------------------------------------

@router.get("/users", response_model=list[AdminUserResponse])
def list_users(
    search: str | None = Query(default=None, max_length=255),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """List users with optional name/email search and pagination."""

    query = db.query(User).options(joinedload(User.role))

    if search:
        search_term = f"%{search.strip()}%"
        query = query.filter(
            or_(
                User.name.ilike(search_term),
                User.email.ilike(search_term),
            )
        )

    users = (
        query
        .order_by(User.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    return [serialize_admin_user(user) for user in users]


@router.get("/users/{user_id}", response_model=AdminUserResponse)
def get_user(
    user_id: UUID,
    db: Session = Depends(get_db),
):
    """Retrieve one user's safe administrative details."""

    user = get_admin_user_or_404(db, user_id)
    return serialize_admin_user(user)


@router.patch("/users/{user_id}/role", response_model=AdminUserResponse)
def update_user_role(
    user_id: UUID,
    payload: UserRoleUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Assign an existing role while protecting the last administrator."""

    user = get_admin_user_or_404(db, user_id)

    # Do not allow an administrator to change their own role.
    if user.id == current_user.id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="You cannot change your own role.",
        )

    new_role = (
        db.query(Role)
        .filter(Role.id == payload.role_id)
        .first()
    )

    if new_role is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Role not found.",
        )

    is_current_admin = user.role.name.lower() == "admin"
    is_new_admin = new_role.name.lower() == "admin"

    # Preserve at least one user assigned to the admin role.
    if is_current_admin and not is_new_admin:
        admin_count = (
            db.query(func.count(User.id))
            .join(Role, User.role_id == Role.id)
            .filter(func.lower(Role.name) == "admin")
            .scalar()
        )

        if admin_count <= 1:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The last administrator cannot be demoted.",
            )

    user.role_id = new_role.id
    db.commit()
    db.refresh(user)

    return serialize_admin_user(get_admin_user_or_404(db, user.id))


# ---------------------------------------------------------------------
# Role and permission management
# ---------------------------------------------------------------------

@router.get("/roles", response_model=list[AdminRoleResponse])
def list_roles(db: Session = Depends(get_db)):
    """List existing roles and the number of users assigned to each."""

    rows = (
        db.query(
            Role,
            func.count(User.id).label("user_count"),
        )
        .outerjoin(User, User.role_id == Role.id)
        .group_by(Role.id)
        .order_by(Role.name.asc())
        .all()
    )

    return [
        {
            "id": role.id,
            "name": role.name,
            "description": role.description,
            "created_at": role.created_at,
            "updated_at": role.updated_at,
            "user_count": user_count,
        }
        for role, user_count in rows
    ]


@router.get(
    "/permissions",
    response_model=list[AdminPermissionResponse],
)
def list_permissions(db: Session = Depends(get_db)):
    """List the permissions already registered in the database."""

    return (
        db.query(Permission)
        .order_by(Permission.code.asc())
        .all()
    )


@router.get(
    "/roles/{role_id}/permissions",
    response_model=RolePermissionResponse,
)
def get_role_permissions(
    role_id: UUID,
    db: Session = Depends(get_db),
):
    """Retrieve the permissions currently assigned to a role."""

    role = db.query(Role).filter(Role.id == role_id).first()

    if role is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Role not found.",
        )

    permissions = (
        db.query(Permission)
        .join(
            RolePermission,
            RolePermission.permission_id == Permission.id,
        )
        .filter(RolePermission.role_id == role_id)
        .order_by(Permission.code.asc())
        .all()
    )

    return {
        "role_id": role.id,
        "role_name": role.name,
        "permissions": permissions,
    }


@router.put(
    "/roles/{role_id}/permissions",
    response_model=RolePermissionResponse,
)
def update_role_permissions(
    role_id: UUID,
    payload: RolePermissionUpdate,
    db: Session = Depends(get_db),
):
    """Replace a role's permission assignments using existing records."""

    role = db.query(Role).filter(Role.id == role_id).first()

    if role is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Role not found.",
        )

    # Reject duplicate IDs instead of silently accepting ambiguous input.
    if len(payload.permission_ids) != len(set(payload.permission_ids)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Duplicate permission IDs are not allowed.",
        )

    permissions = (
        db.query(Permission)
        .filter(Permission.id.in_(payload.permission_ids))
        .all()
        if payload.permission_ids
        else []
    )

    if len(permissions) != len(payload.permission_ids):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="One or more permission IDs are invalid.",
        )

    # Any role currently assigned to administrators must retain
    # users.manage, so administrators cannot accidentally lock out
    # the entire admin interface.
    admin_role_ids = (
        db.query(Role.id)
        .join(User, User.role_id == Role.id)
        .filter(func.lower(Role.name) == "admin")
        .distinct()
        .all()
    )

    is_active_admin_role = any(
        row[0] == role_id for row in admin_role_ids
    )

    if is_active_admin_role:
        users_manage = (
            db.query(Permission)
            .filter(Permission.code == "users.manage")
            .first()
        )

        if users_manage is None or users_manage.id not in payload.permission_ids:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An assigned administrator role must retain users.manage.",
            )

    try:
        # Replace only this role's existing permission assignments.
        db.query(RolePermission).filter(
            RolePermission.role_id == role_id
        ).delete(synchronize_session=False)

        for permission in permissions:
            db.add(
                RolePermission(
                    role_id=role_id,
                    permission_id=permission.id,
                )
            )

        db.commit()

    except Exception:
        db.rollback()
        raise

    return get_role_permissions(role_id, db)


# ---------------------------------------------------------------------
# Dashboard statistics
# ---------------------------------------------------------------------

@router.get(
    "/dashboard/stats",
    response_model=AdminDashboardStats,
)
def get_dashboard_stats(db: Session = Depends(get_db)):
    """Calculate dashboard totals from existing database tables."""

    total_users = db.query(func.count(User.id)).scalar() or 0
    total_documents = db.query(func.count(Document.id)).scalar() or 0
    total_workspaces = db.query(func.count(Workspace.id)).scalar() or 0
    total_conversations = (
        db.query(func.count(ChatConversation.id)).scalar() or 0
    )
    total_messages = (
        db.query(func.count(ChatMessage.id)).scalar() or 0
    )

    status_rows = (
        db.query(
            Document.status,
            func.count(Document.id),
        )
        .group_by(Document.status)
        .all()
    )

    # Start with zero counts so statuses with no documents still appear.
    status_counts = {
        "pending": 0,
        "processing": 0,
        "ready": 0,
        "failed": 0,
    }

    for document_status, count in status_rows:
        status_name = getattr(document_status, "value", document_status)
        status_counts[str(status_name).lower()] = count

    return {
        "total_users": total_users,
        "total_documents": total_documents,
        "total_workspaces": total_workspaces,
        "total_conversations": total_conversations,
        "total_messages": total_messages,
        "documents_by_status": DocumentStatusStats(**status_counts),
    }


# ---------------------------------------------------------------------
# Recent activity
# ---------------------------------------------------------------------

@router.get(
    "/dashboard/activity",
    response_model=AdminActivityResponse,
)
def get_dashboard_activity(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    """
    Return recent activity derived from existing database records.

    Supported events:
    - User registration
    - Document upload
    - Google Drive document import
    - Workspace creation
    - Conversation creation
    - User chat message sent

    This endpoint does not claim to provide a complete audit log.
    """

    activities: list[AdminActivityItem] = []

    # 1. Recent user registrations
    users = (
        db.query(User)
        .order_by(User.created_at.desc(), User.id.desc())
        .limit(limit)
        .all()
    )

    for user in users:
        activities.append(
            AdminActivityItem(
                event_type="user_registered",
                description=f"{user.name} registered",
                timestamp=user.created_at,
                resource_id=user.id,
                resource_name=user.name,
                user_id=user.id,
                user_name=user.name,
            )
        )

    # 2. Recent document additions
    documents = (
        db.query(Document, User)
        .join(User, Document.user_id == User.id)
        .order_by(Document.created_at.desc(), Document.id.desc())
        .limit(limit)
        .all()
    )

    for document, user in documents:
        source_type = getattr(
            document.source_type,
            "value",
            document.source_type,
        )

        if source_type == "google_drive":
            event_type = "document_imported"
            description = (
                f"{user.name} imported "
                f"{document.filename} from Google Drive"
            )
        else:
            event_type = "document_uploaded"
            description = f"{user.name} uploaded {document.filename}"

        activities.append(
            AdminActivityItem(
                event_type=event_type,
                description=description,
                timestamp=document.created_at,
                resource_id=document.id,
                resource_name=document.filename,
                user_id=user.id,
                user_name=user.name,
            )
        )

    # 3. Recent workspace creation
    # The existing schema does not store the workspace creator.
    workspaces = (
        db.query(Workspace)
        .order_by(Workspace.created_at.desc(), Workspace.id.desc())
        .limit(limit)
        .all()
    )

    for workspace in workspaces:
        activities.append(
            AdminActivityItem(
                event_type="workspace_created",
                description=f"Workspace {workspace.name} created",
                timestamp=workspace.created_at,
                resource_id=workspace.id,
                resource_name=workspace.name,
            )
        )

    # 4. Recent conversation creation
    conversations = (
        db.query(ChatConversation, User)
        .join(User, ChatConversation.user_id == User.id)
        .order_by(
            ChatConversation.created_at.desc(),
            ChatConversation.id.desc(),
        )
        .limit(limit)
        .all()
    )

    for conversation, user in conversations:
        title = conversation.title or "Untitled conversation"

        activities.append(
            AdminActivityItem(
                event_type="conversation_created",
                description=f"{user.name} created conversation: {title}",
                timestamp=conversation.created_at,
                resource_id=conversation.id,
                resource_name=title,
                user_id=user.id,
                user_name=user.name,
            )
        )

    # 5. Recent user chat messages
    messages = (
        db.query(ChatMessage, ChatConversation, User)
        .join(
            ChatConversation,
            ChatMessage.conversation_id == ChatConversation.id,
        )
        .join(
            User,
            ChatConversation.user_id == User.id,
        )
        .filter(ChatMessage.role == "user")
        .order_by(
            ChatMessage.created_at.desc(),
            ChatMessage.id.desc(),
        )
        .limit(limit)
        .all()
    )

    for message, conversation, user in messages:
        title = conversation.title or "Untitled conversation"

        activities.append(
            AdminActivityItem(
                event_type="chat_message_sent",
                description=f"{user.name} sent a message in {title}",
                timestamp=message.created_at,
                resource_id=message.id,
                resource_name=title,
                user_id=user.id,
                user_name=user.name,
            )
        )

    # 6. Merge all activity events and sort newest first.
    # Resource ID provides deterministic ordering for equal timestamps.
    activities.sort(
        key=lambda item: (
            item.timestamp,
            str(item.resource_id),
        ),
        reverse=True,
    )

    return AdminActivityResponse(items=activities[:limit])

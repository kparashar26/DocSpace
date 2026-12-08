
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import get_current_user, require_permission
from app.db.session import get_db
from app.models.user import User
from app.models.workspace import Workspace
from app.schemas.workspace import (
    WorkspaceCreate,
    WorkspaceResponse,
    WorkspaceUpdate,
)


router = APIRouter(
    prefix="/workspaces",
    tags=["Workspaces"],
)


def get_workspace_or_404(
    db: Session,
    workspace_id: UUID,
) -> Workspace:
    """Retrieve a workspace or return HTTP 404."""

    workspace = db.get(Workspace, workspace_id)

    if workspace is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Workspace not found.",
        )

    return workspace


def ensure_workspace_name_available(
    db: Session,
    name: str,
    exclude_id: UUID | None = None,
) -> None:
    """
    Prevent duplicate workspace names, ignoring letter case.

    The existing database unique constraint remains unchanged.
    """

    statement = select(Workspace.id).where(
        func.lower(Workspace.name) == name.lower()
    )

    # Exclude the current workspace when checking a rename.
    if exclude_id is not None:
        statement = statement.where(
            Workspace.id != exclude_id
        )

    if db.scalar(statement) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A workspace with this name already exists.",
        )


# ---------------------------------------------------------------------
# 1. List all workspaces
# ---------------------------------------------------------------------

@router.get(
    "",
    response_model=list[WorkspaceResponse],
    status_code=status.HTTP_200_OK,
)
def list_workspaces(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """
    List globally available workspaces.

    Any authenticated user can view the available workspaces.
    This does not grant access to other users' documents.
    """

    statement = select(Workspace).order_by(
        Workspace.name.asc()
    )

    return db.scalars(statement).all()


# ---------------------------------------------------------------------
# 2. Create a workspace
# ---------------------------------------------------------------------

@router.post(
    "",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_workspace(
    workspace_data: WorkspaceCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_permission("workspaces.manage")
    ),
):
    """Create a globally shared workspace. Admin permission required."""

    # Check for an existing name before inserting.
    ensure_workspace_name_available(
        db=db,
        name=workspace_data.name,
    )

    workspace = Workspace(
        name=workspace_data.name,
    )

    try:
        db.add(workspace)
        db.commit()
        db.refresh(workspace)

    except IntegrityError as exc:
        # Handle a duplicate-name conflict, including concurrent inserts.
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A workspace with this name already exists.",
        ) from exc

    return workspace


# ---------------------------------------------------------------------
# 3. Get workspace details
# ---------------------------------------------------------------------

@router.get(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_200_OK,
)
def get_workspace_details(
    workspace_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Retrieve details of one globally available workspace."""

    return get_workspace_or_404(
        db=db,
        workspace_id=workspace_id,
    )


# ---------------------------------------------------------------------
# 4. Rename a workspace
# ---------------------------------------------------------------------

@router.patch(
    "/{workspace_id}",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_200_OK,
)
def update_workspace(
    workspace_id: UUID,
    workspace_data: WorkspaceUpdate,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_permission("workspaces.manage")
    ),
):
    """Rename an existing workspace. Admin permission required."""

    workspace = get_workspace_or_404(
        db=db,
        workspace_id=workspace_id,
    )

    # Check the new name while excluding this workspace.
    ensure_workspace_name_available(
        db=db,
        name=workspace_data.name,
        exclude_id=workspace.id,
    )

    workspace.name = workspace_data.name

    try:
        db.commit()
        db.refresh(workspace)

    except IntegrityError as exc:
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="A workspace with this name already exists.",
        ) from exc

    return workspace


# ---------------------------------------------------------------------
# 5. Delete a workspace
# ---------------------------------------------------------------------

@router.delete(
    "/{workspace_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_workspace(
    workspace_id: UUID,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_permission("workspaces.manage")
    ),
):
    """
    Delete a workspace without deleting its documents.

    The existing PostgreSQL foreign key uses ON DELETE SET NULL,
    so associated documents remain available without a workspace.
    """

    workspace = get_workspace_or_404(
        db=db,
        workspace_id=workspace_id,
    )

    db.delete(workspace)
    db.commit()

    return Response(
        status_code=status.HTTP_204_NO_CONTENT
    )

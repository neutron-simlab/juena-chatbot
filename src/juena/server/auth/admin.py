"""Who may open the administration page.

``sudo ./juena prod admin`` decides that on the server. The development
sign-in has one local user, who always may.
"""

from __future__ import annotations

from uuid import UUID

from fastapi import Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from juena.core.config import global_config
from juena.server.database.models import Admin
from juena_core.server.database.connection import get_db_session
from juena_core.server.identity import Principal, session_principal


async def is_admin(session: AsyncSession, user_id: UUID) -> bool:
    """Say whether a user is an administrator.

    Args:
        session: Database session.
        user_id: The user.
    """
    return global_config.AUTH_DEV_BYPASS or await session.get(Admin, user_id) is not None


async def require_admin(
    user: Principal = Depends(session_principal), session: AsyncSession = Depends(get_db_session)
) -> Principal:
    """Let only administrators through. A FastAPI dependency.

    Args:
        user: The signed-in user.
        session: Database session.

    Returns:
        The administrator.

    Raises:
        HTTPException: 401 when nobody is signed in, 403 for everybody else.
    """
    if not await is_admin(session, user.id):
        raise HTTPException(403, "Only administrators can do this.")
    return user

"""Conversation and message persistence."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.conversation import Conversation, Message


class ConversationRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_or_create(self, tenant_id: str, bot_id: str, session_id: str) -> Conversation:
        stmt = select(Conversation).where(
            Conversation.tenant_id == tenant_id,
            Conversation.bot_id == bot_id,
            Conversation.session_id == session_id,
        )
        result = await self.session.execute(stmt)
        conv = result.scalar_one_or_none()
        if conv:
            return conv
        conv = Conversation(tenant_id=tenant_id, bot_id=bot_id, session_id=session_id)
        self.session.add(conv)
        await self.session.flush()
        return conv

    async def add_message(self, conversation_id: str, role: str, content: str, metadata: dict | None = None) -> Message:
        msg = Message(conversation_id=conversation_id, role=role, content=content, metadata_=metadata)
        self.session.add(msg)
        await self.session.flush()
        return msg

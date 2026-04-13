"""ChatRequest, ChatResponse, StreamChunk."""

from pydantic import BaseModel, Field


class ChatHistoryItem(BaseModel):
    role: str
    content: str


class ToolConfigItem(BaseModel):
    """Single tool binding passed from the Node.js BFF to the AI engine.

    The BFF resolves which tools are enabled for the agent, loads their
    tenant-level configuration from the DB, and forwards the relevant
    fields here.  The AI engine must NEVER expose these fields to the end
    user — they are internal orchestration data only.
    """

    tool_config_id: str
    tool_kind: str                              # "api_caller" | future kinds
    display_name: str
    description: str | None = None
    field_mappings: dict[str, str] = {}         # slot → form_field_name

    # HTTP / api_caller fields (present when tool_kind == "api_caller")
    url: str | None = None
    method: str | None = None
    headers: dict[str, str] | None = None
    query_params: dict[str, str] | None = None
    body_template: str | None = None
    auth_type: str | None = None
    auth_basic_user: str | None = None
    auth_basic_password: str | None = None   # kept in-memory only; never logged
    auth_bearer_token: str | None = None
    timeout_seconds: int = 30


class ChatRequest(BaseModel):
    message: str = Field(..., max_length=32_000)
    session_id: str | None = None
    stream: bool = False
    system_prompt: str | None = None
    user_prompt: str | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    fallback_message: str | None = None
    chat_history: list[ChatHistoryItem] | None = None
    form_context: dict | None = None
    top_k: int = 5
    rag_cost_tier: str | None = None  # basic | standard | premium — overrides global setting per tenant
    tools_config: list[ToolConfigItem] | None = None  # enabled tool bindings for this agent


class ChatResponse(BaseModel):
    reply: str
    session_id: str | None = None
    sources: list[dict] | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None


class StreamChunk(BaseModel):
    content: str
    done: bool = False

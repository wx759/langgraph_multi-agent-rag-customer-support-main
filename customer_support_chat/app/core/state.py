from typing import Annotated, Any
from typing_extensions import TypedDict
from langgraph.graph.message import AnyMessage, add_messages

class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    route_decision: dict[str, Any]
    retrieval_query: str
    retrieval_strategy: str
    retrieved_documents: list[dict[str, Any]]
    evidence_sufficient: bool
    evidence_reason: str
    rewrite_count: int
    admin_authorized: bool
    knowledge_change_plan: dict[str, Any]
    knowledge_change_result: dict[str, Any]
    confirmation_result: dict[str, Any]

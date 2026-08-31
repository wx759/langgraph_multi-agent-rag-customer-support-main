from typing import Annotated, Any
from typing_extensions import TypedDict
from langgraph.graph.message import AnyMessage, add_messages

class State(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    query: str
    safety_decision: dict[str, Any]
    route_decision: dict[str, Any]
    retrieval_query: str
    retrieval_strategy: str
    retrieved_documents: list[dict[str, Any]]
    requirements: list[dict[str, Any]]
    query_constraints: dict[str, Any]
    query_complexity: str
    complexity_score: int
    evidence_assessment: dict[str, Any]
    missing_requirements: list[str]
    supported_requirements: list[str]
    evidence_sufficient: bool
    evidence_reason: str
    rewrite_count: int
    targeted_queries: list[str]
    answer_draft: str
    answer_verification: dict[str, Any]
    generation_retry_count: int
    admin_authorized: bool
    knowledge_change_plan: dict[str, Any]
    knowledge_change_result: dict[str, Any]
    confirmation_result: dict[str, Any]

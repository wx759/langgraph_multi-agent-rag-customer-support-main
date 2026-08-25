"""Human-approved knowledge-base publishing for the remote Qdrant collection."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointIdsList,
    PointStruct,
    VectorParams,
)

from customer_support_chat.app.core.settings import chat_model_extra_body, get_settings
from rag_baseline.clients import embedding_client, qdrant_client
from rag_baseline.config import DOCUMENTS_DIR
from rag_baseline.corpus import PolicyDocument, chunk_documents, load_document


POINT_NAMESPACE = uuid.UUID("e88ecf38-3be2-47a4-8497-53b22eac2c7d")
_AUDIT_LOCK = threading.Lock()


class KnowledgeChangePlan(BaseModel):
    action: Literal["publish", "archive", "delete"]
    source_path: str | None = None
    document_id: str | None = None
    version: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    confidence: float = Field(ge=0.0, le=1.0)
    missing_fields: list[str] = Field(default_factory=list)


class KnowledgeAdminService:
    """Prepare and execute allow-listed Qdrant mutations with an audit journal."""

    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
        self.qdrant = qdrant_client()
        self.embedder = embedding_client()
        self.audit_path = Path(settings.KNOWLEDGE_AUDIT_PATH)
        self.planner = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            openai_api_base=settings.OPENAI_BASE_URL or None,
            extra_body=chat_model_extra_body(),
            temperature=0,
            max_tokens=700,
        ).with_structured_output(KnowledgeChangePlan)

    def plan(self, query: str) -> dict[str, Any]:
        publish_match = re.fullmatch(
            r"\s*(?:/admin\s+)?发布知识库文档\s+([^\s]+\.md)\s*", query
        )
        if publish_match:
            return self.prepare({
                "action": "publish",
                "source_path": publish_match.group(1),
                "parameters": {},
                "confidence": 1.0,
            })
        action_match = re.fullmatch(
            r"\s*(下线|删除)知识库文档\s+([a-z0-9][a-z0-9-]{2,79})"
            r"(?:\s+的\s+([A-Za-z0-9][A-Za-z0-9._-]{0,29})\s*版本)?\s*",
            query,
        )
        if action_match:
            return self.prepare({
                "action": "archive" if action_match.group(1) == "下线" else "delete",
                "document_id": action_match.group(2),
                "version": action_match.group(3),
                "parameters": {},
                "confidence": 1.0,
            })
        plan = self.planner.invoke(
            "你是知识库变更规划器，只生成结构化计划，不执行操作。\n"
            "允许的 action：publish（从本地 Markdown 发布或更新）、archive（下线）、delete（永久删除）。\n"
            "publish 必须提供 source_path，文件必须位于 datasets/synthetic_travel/documents。\n"
            "archive/delete 必须提供 document_id；如指定版本则放入 version。不要猜测缺失字段。\n"
            "parameters 只可包含 title/category/version/status/effective_date/expiry_date/source。\n"
            f"管理员请求：{query}"
        ).model_dump()
        return self.prepare(plan)

    def save_policy_document(self, fields: dict[str, Any]) -> Path:
        """Validate and persist a policy authored in the admin workbench."""
        document_id = str(fields.get("document_id", "")).strip()
        version = str(fields.get("version", "")).strip()
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,79}", document_id):
            raise ValueError("document_id 只能包含小写字母、数字和连字符，长度为 3-80")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,29}", version):
            raise ValueError("版本号只能包含字母、数字、点、下划线和连字符")

        metadata = {
            "document_id": document_id,
            "title": str(fields.get("title", "")).strip(),
            "category": str(fields.get("category", "")).strip(),
            "version": version,
            "document_type": "policy",
            "status": "active",
            "effective_date": str(fields.get("effective_date", "")).strip(),
            "source": str(fields.get("source", "internal-policy-center")).strip(),
        }
        expiry_date = str(fields.get("expiry_date") or "").strip()
        if expiry_date:
            metadata["expiry_date"] = expiry_date
        for key in ("title", "category", "effective_date", "source"):
            if not metadata[key]:
                raise ValueError(f"{key} 不能为空")

        body = str(fields.get("body", "")).strip()
        if not body:
            raise ValueError("政策正文不能为空")
        filename = f"{document_id}-{version}.md"
        target = (DOCUMENTS_DIR / filename).resolve()
        if DOCUMENTS_DIR.resolve() not in target.parents:
            raise ValueError("生成的政策路径不安全")

        content = "---\n" + yaml.safe_dump(
            metadata, allow_unicode=True, sort_keys=False
        ) + "---\n\n" + body + "\n"
        if target.exists():
            if target.read_text(encoding="utf-8") == content:
                return target
            raise ValueError("相同文档 ID 和版本的本地政策已存在，请提高版本号")
        target.write_text(content, encoding="utf-8")
        # Parse the result through the indexing contract before returning it.
        load_document(target, DOCUMENTS_DIR)
        return target

    @staticmethod
    def list_local_policies() -> list[dict[str, Any]]:
        policies = []
        for path in sorted(DOCUMENTS_DIR.glob("*.md")):
            try:
                document = load_document(path, DOCUMENTS_DIR)
            except ValueError:
                continue
            policies.append({
                "document_id": document.document_id,
                "title": document.title,
                "category": document.category,
                "version": document.version,
                "status": document.status,
                "effective_date": document.effective_date,
                "source": document.source,
                "filename": path.name,
            })
        return policies

    @staticmethod
    def _source_path(raw_path: str) -> Path:
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            if candidate.parts[:3] == ("datasets", "synthetic_travel", "documents"):
                candidate = Path.cwd() / candidate
            else:
                candidate = DOCUMENTS_DIR / candidate
        resolved = candidate.resolve()
        root = DOCUMENTS_DIR.resolve()
        if root not in resolved.parents or resolved.suffix.lower() != ".md":
            raise ValueError("source_path 必须是 datasets/synthetic_travel/documents 下的 Markdown 文件")
        if not resolved.is_file():
            raise ValueError(f"知识文档不存在：{raw_path}")
        return resolved

    @staticmethod
    def _apply_overrides(document: PolicyDocument, parameters: dict[str, Any]) -> PolicyDocument:
        allowed = {
            "document_id", "title", "category", "version", "document_type", "status",
            "effective_date", "expiry_date", "source",
        }
        overrides = {key: str(value) for key, value in parameters.items() if key in allowed and value is not None}
        return replace(document, **overrides)

    def prepare(self, plan: dict[str, Any]) -> dict[str, Any]:
        prepared = {
            "action": plan.get("action"),
            "source_path": plan.get("source_path"),
            "document_id": plan.get("document_id"),
            "version": plan.get("version"),
            "parameters": dict(plan.get("parameters") or {}),
            "confidence": float(plan.get("confidence", 1.0)),
            "missing_fields": list(plan.get("missing_fields") or []),
        }
        if prepared["action"] == "publish":
            if not prepared["source_path"]:
                prepared["missing_fields"].append("source_path")
            else:
                source = self._source_path(str(prepared["source_path"]))
                document = self._apply_overrides(load_document(source), prepared["parameters"])
                chunks = chunk_documents([document])
                prepared.update({
                    "source_path": str(source.relative_to(Path.cwd())),
                    "document_id": document.document_id,
                    "version": document.version,
                    "metadata_preview": {
                        "title": document.title,
                        "category": document.category,
                        "document_type": document.document_type,
                        "status": document.status,
                        "effective_date": document.effective_date,
                        "expiry_date": document.expiry_date,
                        "source": document.source,
                    },
                    "chunk_count": len(chunks),
                    "content_sha256": hashlib.sha256(document.body.encode("utf-8")).hexdigest(),
                })
        elif prepared["action"] in {"archive", "delete"}:
            if not prepared["document_id"]:
                prepared["missing_fields"].append("document_id")
            prepared["chunk_count"] = None
            prepared["metadata_preview"] = {"target_version": prepared.get("version") or "全部版本"}
        else:
            prepared["missing_fields"].append("有效 action")

        if prepared.get("document_id") and not prepared["missing_fields"]:
            try:
                if self.qdrant.collection_exists(self.settings.QDRANT_COLLECTION):
                    affected = self._count_document_points(
                        prepared["document_id"], prepared.get("version")
                    )
                else:
                    affected = 0
            except Exception as exc:
                raise ValueError(f"无法读取远端 Qdrant 变更范围：{exc}") from exc
            prepared["affected_points"] = affected
            if prepared["action"] in {"archive", "delete"} and affected == 0:
                prepared["missing_fields"].append("远端目标文档不存在")

        prepared["missing_fields"] = sorted(set(prepared["missing_fields"]))
        prepared["operation_id"] = self.operation_id(prepared)
        prepared["summary"] = self._summary(prepared)
        return prepared

    def modify(self, plan: dict[str, Any], changes: dict[str, Any]) -> dict[str, Any]:
        updated = dict(plan)
        parameters = dict(plan.get("parameters") or {})
        for key, value in changes.items():
            if key in {"action", "source_path", "document_id", "version"}:
                updated[key] = value
            else:
                parameters[key] = value
        updated["parameters"] = parameters
        updated["missing_fields"] = []
        return self.prepare(updated)

    @staticmethod
    def operation_id(plan: dict[str, Any]) -> str:
        payload = {
            "action": plan.get("action"), "source_path": plan.get("source_path"),
            "document_id": plan.get("document_id"), "version": plan.get("version"),
            "parameters": plan.get("parameters", {}), "content_sha256": plan.get("content_sha256"),
            "affected_points": plan.get("affected_points"),
        }
        return hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

    def _summary(self, plan: dict[str, Any]) -> str:
        action_names = {"publish": "发布/更新文档", "archive": "下线文档", "delete": "永久删除文档"}
        lines = [
            f"待审批操作：{action_names.get(plan.get('action'), plan.get('action'))}",
            f"文档 ID：{plan.get('document_id') or '待补充'}",
            f"版本：{plan.get('version') or '全部版本'}",
            f"Qdrant 集合：{self.settings.QDRANT_COLLECTION}",
        ]
        if plan.get("source_path"):
            lines.append(f"源文件：{plan['source_path']}")
        if plan.get("chunk_count") is not None:
            lines.append(f"预计 Chunk：{plan['chunk_count']}")
        if plan.get("affected_points") is not None:
            lines.append(f"当前受影响 Point：{plan['affected_points']}")
        lines.append("影响：批准后将修改远端知识库，拒绝不会产生变更。")
        return "\n".join(lines)

    @staticmethod
    def _document_filter(document_id: str, version: str | None = None) -> Filter:
        must = [FieldCondition(key="document_id", match=MatchValue(value=document_id))]
        if version:
            must.append(FieldCondition(key="version", match=MatchValue(value=version)))
        return Filter(must=must)

    def _matching_point_ids(
        self, document_id: str, version: str | None = None
    ) -> list[str | int]:
        """Find document points without requiring Qdrant payload indexes."""
        point_ids: list[str | int] = []
        offset = None
        while True:
            records, offset = self.qdrant.scroll(
                collection_name=self.settings.QDRANT_COLLECTION,
                limit=256,
                offset=offset,
                with_payload=["document_id", "version"],
                with_vectors=False,
            )
            for record in records:
                payload = record.payload or {}
                if payload.get("document_id") != document_id:
                    continue
                if version and str(payload.get("version")) != str(version):
                    continue
                point_ids.append(record.id)
            if offset is None:
                return point_ids

    def _count_document_points(self, document_id: str, version: str | None = None) -> int:
        try:
            return self.qdrant.count(
                collection_name=self.settings.QDRANT_COLLECTION,
                count_filter=self._document_filter(document_id, version),
                exact=True,
            ).count
        except Exception as exc:
            if "Index required" not in str(exc):
                raise
            return len(self._matching_point_ids(document_id, version))

    def _already_completed(self, operation_id: str) -> bool:
        if not self.audit_path.exists():
            return False
        for line in self.audit_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("operation_id") == operation_id and item.get("status") == "completed":
                return True
        return False

    def _record_audit(self, plan: dict[str, Any], result: dict[str, Any]) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "operation_id": plan["operation_id"],
            "action": plan["action"],
            "document_id": plan.get("document_id"),
            "version": plan.get("version"),
            "status": "completed",
            "result": result,
        }
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def execute(self, plan: dict[str, Any]) -> dict[str, Any]:
        approved_operation_id = plan.get("operation_id")
        prepared = self.prepare(plan)
        if approved_operation_id != prepared["operation_id"]:
            raise ValueError("审批后文档内容或参数已变化，必须重新生成预览并再次审批")
        if prepared["missing_fields"]:
            raise ValueError("缺少必要字段：" + "、".join(prepared["missing_fields"]))
        with _AUDIT_LOCK:
            if self._already_completed(prepared["operation_id"]):
                return {"ok": True, "duplicate": True, "message": "该知识库操作已执行，未重复提交。"}
            result = self._execute_remote(prepared)
            self._record_audit(prepared, result)
        return {"ok": True, "duplicate": False, "message": "知识库变更已执行。", **result}

    def _execute_remote(self, plan: dict[str, Any]) -> dict[str, Any]:
        collection = self.settings.QDRANT_COLLECTION
        if plan["action"] == "publish":
            source = self._source_path(plan["source_path"])
            document = self._apply_overrides(load_document(source), plan.get("parameters", {}))
            chunks = chunk_documents([document])
            if not self.qdrant.collection_exists(collection):
                self.qdrant.create_collection(
                    collection_name=collection,
                    vectors_config=VectorParams(size=self.settings.EMBEDDING_DIMENSIONS, distance=Distance.COSINE),
                )
                for field_name in (
                    "document_id", "version", "status", "category", "domain", "document_type"
                ):
                    self.qdrant.create_payload_index(
                        collection_name=collection,
                        field_name=field_name,
                        field_schema=PayloadSchemaType.KEYWORD,
                        wait=True,
                    )
            existing_ids = self._matching_point_ids(document.document_id, document.version)
            if existing_ids:
                self.qdrant.delete(
                    collection_name=collection,
                    points_selector=PointIdsList(points=existing_ids),
                    wait=True,
                )
            vectors = self.embedder.embed_documents([chunk.embedding_text for chunk in chunks])
            points = []
            for chunk, vector in zip(chunks, vectors):
                point_key = f"{chunk.document_id}:{chunk.chunk_index}:{chunk.version}"
                points.append(PointStruct(
                    id=str(uuid.uuid5(POINT_NAMESPACE, point_key)), vector=vector,
                    payload={
                        "document_id": chunk.document_id, "title": chunk.title,
                        "category": chunk.category, "domain": chunk.category.split("_", 1)[0],
                        "document_type": chunk.document_type, "version": chunk.version,
                        "status": chunk.status, "effective_date": chunk.effective_date,
                        "expiry_date": chunk.expiry_date, "source": chunk.source,
                        "source_path": chunk.source_path, "section_title": chunk.section_title,
                        "chunk_index": chunk.chunk_index, "content": chunk.content,
                    },
                ))
            self.qdrant.upsert(collection_name=collection, points=points, wait=True)
            return {"document_id": document.document_id, "version": document.version, "chunks": len(points)}

        point_ids = self._matching_point_ids(plan["document_id"], plan.get("version"))
        selector = PointIdsList(points=point_ids)
        if plan["action"] == "archive":
            self.qdrant.set_payload(
                collection_name=collection,
                payload={"status": "archived", "archived_at": datetime.now(timezone.utc).isoformat()},
                points=selector,
                wait=True,
            )
            return {"document_id": plan["document_id"], "version": plan.get("version"), "status": "archived"}
        self.qdrant.delete(collection_name=collection, points_selector=selector, wait=True)
        return {"document_id": plan["document_id"], "version": plan.get("version"), "status": "deleted"}


knowledge_admin_service = KnowledgeAdminService()

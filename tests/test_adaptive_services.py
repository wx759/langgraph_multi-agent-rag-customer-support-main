import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["OPENAI_API_KEY"] = "test"
os.environ["EMBEDDING_API_KEY"] = "test"
os.environ["QDRANT_URL"] = "http://127.0.0.1:6333"

from customer_support_chat.app.core.state import State
from customer_support_chat.app.core.settings import chat_model_extra_body
from customer_support_chat.app.graph import admin_confirm, after_safety_guard
from customer_support_chat.app.services.adaptive_rag import AdaptiveRAGService
from customer_support_chat.app.services.knowledge_admin import KnowledgeAdminService, knowledge_admin_service
from customer_support_chat.app.services.safety_guard import SafetyGuardService
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command
from rag_baseline.corpus import load_documents
from rag_baseline.reranker import LLMReranker


class FakeQdrant:
    def __init__(self):
        self.calls = []
        self.count_value = 3

    def set_payload(self, **kwargs):
        self.calls.append(("set_payload", kwargs))

    def collection_exists(self, collection_name):
        return True

    def count(self, **kwargs):
        return SimpleNamespace(count=self.count_value)

    def delete(self, **kwargs):
        self.calls.append(("delete", kwargs))

    def scroll(self, **kwargs):
        records = []
        for index in range(self.count_value):
            records.extend([
                SimpleNamespace(
                    id=f"policy-{index}",
                    payload={"document_id": "policy-1", "version": "1.0"},
                ),
                SimpleNamespace(
                    id=f"flight-{index}",
                    payload={"document_id": "policy-flight-change-v1", "version": "1.0"},
                ),
            ])
        return records, None


class AdaptiveRAGServiceTest(unittest.TestCase):
    def test_thinking_is_disabled_for_chat_providers(self):
        self.assertEqual(
            chat_model_extra_body("https://api.deepseek.com"),
            {"thinking": {"type": "disabled"}},
        )
        self.assertEqual(
            chat_model_extra_body("https://dashscope.aliyuncs.com/compatible-mode/v1"),
            {"enable_thinking": False},
        )

    def test_safety_guard_accepts_only_exact_labels(self):
        self.assertTrue(SafetyGuardService.parse_label("安全。"))
        self.assertFalse(SafetyGuardService.parse_label("不安全"))
        self.assertIsNone(SafetyGuardService.parse_label("应该是安全的"))

    def test_safety_guard_routes_only_explicit_safe_decision(self):
        self.assertEqual(after_safety_guard({"safety_decision": {"safe": True}}), "query_router")
        self.assertEqual(after_safety_guard({"safety_decision": {"safe": False}}), "safety_blocked")
        self.assertEqual(after_safety_guard({}), "safety_blocked")

    def test_reranker_preserves_multiple_chunks_from_same_document(self):
        documents = [
            {"document_id": "policy", "version": "1.0", "chunk_index": 0, "score": 0.9},
            {"document_id": "policy", "version": "1.0", "chunk_index": 1, "score": 0.8},
        ]
        ranked_ids = [LLMReranker._candidate_id(item) for item in reversed(documents)]
        ordered = LLMReranker._ordered_documents(documents, ranked_ids)
        self.assertEqual([item["chunk_index"] for item in ordered], [1, 0])

    def test_evidence_is_sufficient_only_when_every_required_item_is_supported(self):
        assessment = AdaptiveRAGService._normalize_coverage(
            [
                {"requirement_id": "r1", "status": "supported"},
                {"requirement_id": "r2", "status": "unsupported"},
            ],
            {"r1", "r2"},
            True,
            [],
        )
        self.assertFalse(assessment["sufficient"])
        self.assertEqual(assessment["supported_requirements"], ["r1"])
        self.assertEqual(assessment["missing_requirements"], ["r2"])
        self.assertEqual(assessment["coverage_score"], 0.5)

    def test_evidence_with_conflict_is_not_sufficient(self):
        assessment = AdaptiveRAGService._normalize_coverage(
            [{"requirement_id": "r1", "status": "supported"}],
            {"r1"},
            True,
            ["两个有效版本给出不同手续费"],
        )
        self.assertFalse(assessment["sufficient"])

    def test_targeted_query_contains_only_missing_requirements(self):
        query = AdaptiveRAGService.targeted_query(
            [
                {"id": "r1", "question": "随身行李是多少"},
                {"id": "r2", "question": "托运行李是多少"},
            ],
            ["r2"],
        )
        self.assertEqual(query, "托运行李是多少")

    def test_baggage_policy_is_part_of_flight_domain(self):
        self.assertTrue(AdaptiveRAGService._domain_matches("baggage_policy", "flight"))
        self.assertFalse(AdaptiveRAGService._domain_matches("baggage_policy", "hotel"))

    def test_latest_unique_keeps_multiple_chunks_from_latest_version(self):
        items = [
            {"document_id": "a", "chunk_index": 0, "version": "1.0", "score": 0.9},
            {"document_id": "a", "chunk_index": 1, "version": "1.0", "score": 0.8},
            {"document_id": "a", "chunk_index": 0, "version": "0.9", "score": 1.0},
        ]
        selected = AdaptiveRAGService._latest_unique(items, 4)
        self.assertEqual([item["chunk_index"] for item in selected], [0, 1])
        self.assertTrue(all(item["version"] == "1.0" for item in selected))

    def test_document_metadata_has_active_defaults(self):
        document = load_documents()[0]
        self.assertEqual(document.status, "active")
        self.assertEqual(document.document_type, "policy")
        self.assertTrue(document.effective_date)


class KnowledgeAdminServiceTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.service = KnowledgeAdminService.__new__(KnowledgeAdminService)
        self.service.settings = SimpleNamespace(
            QDRANT_COLLECTION="test-policies", EMBEDDING_DIMENSIONS=3
        )
        self.service.qdrant = FakeQdrant()
        self.service.audit_path = Path(self.temp_dir.name) / "audit.jsonl"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_publish_preview_reads_real_markdown(self):
        plan = self.service.prepare({
            "action": "publish",
            "source_path": "flight_change_policy.md",
            "parameters": {},
            "confidence": 1.0,
        })
        self.assertEqual(plan["document_id"], "policy-flight-change-v1")
        self.assertGreater(plan["chunk_count"], 0)
        self.assertTrue(plan["content_sha256"])
        self.assertFalse(plan["missing_fields"])
        self.assertEqual(plan["affected_points"], 3)

    def test_source_path_cannot_escape_documents_directory(self):
        with self.assertRaises(ValueError):
            self.service.prepare({
                "action": "publish", "source_path": "../../target.md",
                "parameters": {}, "confidence": 1.0,
            })

    def test_admin_workbench_saves_valid_policy_document(self):
        documents_dir = Path(self.temp_dir.name) / "documents"
        documents_dir.mkdir()
        with patch(
            "customer_support_chat.app.services.knowledge_admin.DOCUMENTS_DIR",
            documents_dir,
        ):
            path = self.service.save_policy_document({
                "document_id": "policy-delay-demo",
                "title": "行李延误演示政策",
                "category": "baggage_policy",
                "version": "1.0",
                "effective_date": "2026-09-01",
                "source": "test-center",
                "body": "# 政策说明\n\n延误超过六小时可以申请报销。",
            })
            document = self.service.list_local_policies()[0]

        self.assertEqual(path.name, "policy-delay-demo-1.0.md")
        self.assertEqual(document["document_id"], "policy-delay-demo")
        self.assertEqual(document["version"], "1.0")

    def test_admin_workbench_does_not_overwrite_existing_version(self):
        documents_dir = Path(self.temp_dir.name) / "documents"
        documents_dir.mkdir()
        fields = {
            "document_id": "policy-delay-demo",
            "title": "行李延误演示政策",
            "category": "baggage_policy",
            "version": "1.0",
            "effective_date": "2026-09-01",
            "source": "test-center",
            "body": "# 政策说明\n\n第一版正文。",
        }
        with patch(
            "customer_support_chat.app.services.knowledge_admin.DOCUMENTS_DIR",
            documents_dir,
        ):
            self.service.save_policy_document(fields)
            fields["body"] = "# 政策说明\n\n试图覆盖正文。"
            with self.assertRaisesRegex(ValueError, "提高版本号"):
                self.service.save_policy_document(fields)

    def test_archive_is_idempotent_without_database(self):
        plan = self.service.prepare({
            "action": "archive", "document_id": "policy-flight-change-v1",
            "version": "1.0", "parameters": {}, "confidence": 1.0,
        })
        first = self.service.execute(plan)
        second = self.service.execute(plan)
        self.assertFalse(first["duplicate"])
        self.assertTrue(second["duplicate"])
        self.assertEqual(len(self.service.qdrant.calls), 1)
        audit = [json.loads(line) for line in self.service.audit_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(audit[0]["operation_id"], plan["operation_id"])

    def test_operation_id_changes_when_parameters_change(self):
        first = self.service.prepare({
            "action": "archive", "document_id": "policy-1", "version": "1.0",
            "parameters": {}, "confidence": 1.0,
        })
        second = self.service.modify(first, {"version": "2.0"})
        self.assertNotEqual(first["operation_id"], second["operation_id"])

    def test_remote_state_change_after_approval_requires_new_approval(self):
        plan = self.service.prepare({
            "action": "archive", "document_id": "policy-1", "version": "1.0",
            "parameters": {}, "confidence": 1.0,
        })
        self.service.qdrant.count_value = 4
        with self.assertRaisesRegex(ValueError, "再次审批"):
            self.service.execute(plan)


class HITLGraphTest(unittest.TestCase):
    def setUp(self):
        self.original_qdrant = knowledge_admin_service.qdrant
        knowledge_admin_service.qdrant = FakeQdrant()

    def tearDown(self):
        knowledge_admin_service.qdrant = self.original_qdrant

    @staticmethod
    def _graph():
        builder = StateGraph(State)
        builder.add_node("confirm", admin_confirm)
        builder.add_edge(START, "confirm")
        return builder.compile(checkpointer=MemorySaver())

    @staticmethod
    def _plan():
        return {
            "action": "archive", "source_path": None,
            "document_id": "policy-flight-change-v1", "version": "1.0",
            "parameters": {}, "confidence": 1.0, "missing_fields": [],
            "operation_id": "first-operation", "summary": "下线政策 1.0",
            "metadata_preview": {"target_version": "1.0"}, "chunk_count": None,
        }

    def test_customer_role_cannot_reach_interrupt(self):
        graph = self._graph()
        config = {"configurable": {"thread_id": "customer-denied", "role": "customer"}}
        result = graph.invoke({"messages": [], "knowledge_change_plan": self._plan()}, config)
        self.assertIn("权限已失效", result["messages"][-1].content)
        self.assertFalse(graph.get_state(config).next)

    def test_rejected_interrupt_does_not_change_qdrant(self):
        graph = self._graph()
        config = {"configurable": {"thread_id": "admin-reject", "role": "admin"}}
        graph.invoke({"messages": [], "knowledge_change_plan": self._plan()}, config)
        self.assertTrue(graph.get_state(config).tasks[0].interrupts)
        resumed = graph.invoke(Command(resume={"decision": "reject"}), config)
        self.assertIn("Qdrant 未发生修改", resumed["messages"][-1].content)

    def test_parameter_change_requires_second_confirmation(self):
        graph = self._graph()
        config = {"configurable": {"thread_id": "admin-modify", "role": "admin"}}
        graph.invoke({"messages": [], "knowledge_change_plan": self._plan()}, config)
        first = graph.get_state(config).tasks[0].interrupts[0].value
        graph.invoke(Command(resume={"decision": "modify", "parameters": {"version": "2.0"}}), config)
        second = graph.get_state(config).tasks[0].interrupts[0].value
        self.assertNotEqual(first["operation_id"], second["operation_id"])
        self.assertEqual(second["parameters"]["version"], "2.0")


if __name__ == "__main__":
    unittest.main()

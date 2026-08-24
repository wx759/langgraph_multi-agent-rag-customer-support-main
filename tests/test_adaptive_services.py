import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ["OPENAI_API_KEY"] = "test"
os.environ["EMBEDDING_API_KEY"] = "test"
os.environ["QDRANT_URL"] = "http://127.0.0.1:6333"

from customer_support_chat.app.core.state import State
from customer_support_chat.app.graph import admin_confirm
from customer_support_chat.app.services.adaptive_rag import AdaptiveRAGService
from customer_support_chat.app.services.knowledge_admin import KnowledgeAdminService, knowledge_admin_service
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command
from rag_baseline.corpus import load_documents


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


class AdaptiveRAGServiceTest(unittest.TestCase):
    def test_weighted_rrf_combines_dense_and_sparse_rankings(self):
        service = AdaptiveRAGService.__new__(AdaptiveRAGService)
        service.settings = SimpleNamespace(RAG_DENSE_WEIGHT=0.7, RAG_BM25_WEIGHT=0.3)
        dense = [
            {"document_id": "a", "chunk_index": 0, "score": 0.9},
            {"document_id": "b", "chunk_index": 0, "score": 0.8},
        ]
        sparse = [
            {"document_id": "b", "chunk_index": 0, "score": 8.0},
            {"document_id": "a", "chunk_index": 0, "score": 7.0},
        ]
        fused = service._rrf(dense, sparse)
        self.assertEqual([item["document_id"] for item in fused], ["a", "b"])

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

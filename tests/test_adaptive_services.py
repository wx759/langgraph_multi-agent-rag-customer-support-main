import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ["OPENAI_API_KEY"] = "test"
os.environ["EMBEDDING_API_KEY"] = "test"
os.environ["QDRANT_URL"] = "http://127.0.0.1:6333"

from customer_support_chat.app.services.adaptive_rag import AdaptiveRAGService
from customer_support_chat.app.services.database_service import DatabaseService
from customer_support_chat.app.core.state import State
from customer_support_chat.app.graph import database_confirm
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command
from rag_baseline.corpus import load_documents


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
        self.assertGreater(fused[0]["score"], 0)

    def test_document_metadata_has_active_defaults(self):
        document = load_documents()[0]
        self.assertEqual(document.status, "active")
        self.assertEqual(document.document_type, "policy")
        self.assertTrue(document.effective_date)
        self.assertTrue(document.source)


class DatabaseServiceTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "travel.sqlite"
        shutil.copyfile("customer_support_chat/data/travel2.sqlite", self.db_path)
        self.service = DatabaseService.__new__(DatabaseService)
        self.service.db_path = str(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_read_uses_current_passenger_scope(self):
        result = self.service.execute_read(
            {"action": "list_user_flights", "parameters": {}}, "5102 899977"
        )
        self.assertTrue(result["ok"])
        self.assertTrue(all("ticket_no" in row for row in result["rows"]))

    def test_confirmed_write_is_idempotent(self):
        with self.service._connection() as connection:
            ticket = connection.execute(
                "SELECT ticket_no FROM tickets WHERE passenger_id=? LIMIT 1", ("5102 899977",)
            ).fetchone()
        self.assertIsNotNone(ticket)
        plan = {"action": "cancel_ticket", "parameters": {"ticket_no": ticket["ticket_no"]}}
        first = self.service.execute_write(plan, "5102 899977")
        second = self.service.execute_write(plan, "5102 899977")
        self.assertFalse(first["duplicate"])
        self.assertTrue(second["duplicate"])
        self.assertEqual(first["operation_id"], second["operation_id"])

    def test_operation_id_changes_when_confirmed_parameters_change(self):
        first = {"action": "update_ticket_flight", "parameters": {"ticket_no": "T1", "new_flight_id": 1}}
        second = {"action": "update_ticket_flight", "parameters": {"ticket_no": "T1", "new_flight_id": 2}}
        self.assertNotEqual(
            self.service.operation_id(first, "P1"), self.service.operation_id(second, "P1")
        )


class HITLGraphTest(unittest.TestCase):
    def test_rejected_interrupt_does_not_execute_write(self):
        builder = StateGraph(State)
        builder.add_node("confirm", database_confirm)
        builder.add_edge(START, "confirm")
        graph = builder.compile(checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": "hitl-reject", "passenger_id": "P1"}}
        graph.invoke({
            "messages": [],
            "database_plan": {
                "operation": "write", "action": "cancel_ticket", "domain": "flight",
                "parameters": {"ticket_no": "T1"}, "summary": "取消票号 T1",
                "confidence": 1.0, "missing_fields": [],
            },
        }, config)
        snapshot = graph.get_state(config)
        self.assertEqual(snapshot.next, ("confirm",))
        self.assertTrue(snapshot.tasks[0].interrupts)
        resumed = graph.invoke(Command(resume={"decision": "reject"}), config)
        self.assertIn("数据库未发生修改", resumed["messages"][-1].content)

    def test_parameter_change_creates_a_second_confirmation(self):
        builder = StateGraph(State)
        builder.add_node("confirm", database_confirm)
        builder.add_edge(START, "confirm")
        graph = builder.compile(checkpointer=MemorySaver())
        config = {"configurable": {"thread_id": "hitl-modify", "passenger_id": "P1"}}
        graph.invoke({
            "messages": [],
            "database_plan": {
                "operation": "write", "action": "cancel_ticket", "domain": "flight",
                "parameters": {"ticket_no": "T1"}, "summary": "取消票号 T1",
                "confidence": 1.0, "missing_fields": [],
            },
        }, config)
        first = graph.get_state(config).tasks[0].interrupts[0].value
        graph.invoke(Command(resume={"decision": "modify", "parameters": {"ticket_no": "T2"}}), config)
        second = graph.get_state(config).tasks[0].interrupts[0].value
        self.assertNotEqual(first["operation_id"], second["operation_id"])
        self.assertEqual(second["parameters"]["ticket_no"], "T2")
        resumed = graph.invoke(Command(resume={"decision": "reject"}), config)
        self.assertIn("数据库未发生修改", resumed["messages"][-1].content)


if __name__ == "__main__":
    unittest.main()

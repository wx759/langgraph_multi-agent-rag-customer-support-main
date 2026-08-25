import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from web_app.app import main as web_main
from web_app.app.core import user_data_manager


class WebAuthTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir_patch = patch.object(
            user_data_manager, "USER_DATA_DIR", self.temp_dir.name
        )
        self.settings_patch = patch.object(
            web_main,
            "get_settings",
            return_value=SimpleNamespace(KNOWLEDGE_ADMIN_TOKEN="test-admin-token"),
        )
        self.data_dir_patch.start()
        self.settings_patch.start()
        self.client = TestClient(web_main.app)

    def tearDown(self):
        self.client.close()
        self.settings_patch.stop()
        self.data_dir_patch.stop()
        self.temp_dir.cleanup()

    def test_chat_page_redirects_to_login(self):
        response = self.client.get("/", follow_redirects=False)
        self.assertEqual(response.status_code, 303)
        self.assertEqual(response.headers["location"], "/login")

    def test_customer_login_opens_customer_workspace(self):
        response = self.client.post(
            "/auth/login",
            json={"role": "customer"},
        )
        self.assertEqual(response.status_code, 200)

        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("访客", page.text)
        self.assertIn("普通用户", page.text)
        self.assertNotIn('id="governance-mode"', page.text)

    def test_admin_login_rejects_invalid_token(self):
        response = self.client.post(
            "/auth/login",
            json={
                "role": "admin",
                "admin_token": "wrong-token",
            },
        )
        self.assertEqual(response.status_code, 403)

    def test_admin_login_opens_governance_workspace(self):
        response = self.client.post(
            "/auth/login",
            json={
                "role": "admin",
                "admin_token": "test-admin-token",
            },
        )
        self.assertEqual(response.status_code, 200)

        page = self.client.get("/")
        self.assertIn("治理工作台", page.text)
        self.assertIn('id="governance-mode"', page.text)
        self.assertIn('id="policy-form"', page.text)
        self.assertIn("管理已发布政策", page.text)
        self.assertIn('id="policy-action-form"', page.text)
        self.assertNotIn("Markdown 政策源文件", page.text)
        self.assertIn("知识库变更审批", page.text)
        self.assertIn('id="pending-action-impact"', page.text)
        self.assertIn('id="pending-action-technical"', page.text)
        self.assertIn("确认下线政策", page.text)

    def test_unicode_admin_token_is_supported(self):
        self.settings_patch.stop()
        with patch.object(
            web_main,
            "get_settings",
            return_value=SimpleNamespace(KNOWLEDGE_ADMIN_TOKEN="中文令牌-安全"),
        ):
            response = self.client.post(
                "/auth/login",
                json={
                    "role": "admin",
                    "admin_token": "中文令牌-安全",
                },
            )
        self.settings_patch.start()
        self.assertEqual(response.status_code, 200)

    def test_policy_preview_requires_admin_and_starts_hitl_flow(self):
        self.client.post(
            "/auth/login",
            json={
                "role": "admin",
                "admin_token": "test-admin-token",
            },
        )
        payload = {
            "document_id": "policy-delay-demo",
            "title": "行李延误演示政策",
            "category": "baggage_policy",
            "version": "1.0",
            "effective_date": "2026-09-01",
            "source": "test-center",
            "body": "# 政策说明\n\n延误超过六小时可以申请报销。",
        }
        with (
            patch.object(
                web_main.knowledge_admin_service,
                "save_policy_document",
                return_value=Path("policy-delay-demo-1.0.md"),
            ),
            patch.object(
                web_main,
                "process_user_message",
                new=AsyncMock(return_value="需要管理员确认"),
            ) as process,
        ):
            response = self.client.post(
                "/admin/policies/preview",
                json=payload,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["filename"], "policy-delay-demo-1.0.md")
        self.assertEqual(
            process.await_args.args[1],
            "发布知识库文档 policy-delay-demo-1.0.md",
        )
        session = user_data_manager.load_user_data(
            self.client.cookies.get("session_id")
        )
        self.assertEqual(session["chat_history"], [])

    def test_policy_archive_preview_is_not_added_to_chat_history(self):
        self.client.post(
            "/auth/login",
            json={"role": "admin", "admin_token": "test-admin-token"},
        )
        pending = {
            "action": "archive",
            "parameters": {"document_id": "policy-baggage-v1", "version": "1.0"},
            "affected_points": 3,
        }
        with (
            patch.object(
                web_main,
                "process_user_message",
                new=AsyncMock(return_value="需要管理员确认"),
            ) as process,
            patch.object(web_main, "get_pending_action", return_value=pending),
        ):
            response = self.client.post(
                "/admin/policies/action-preview",
                json={
                    "action": "archive",
                    "document_id": "policy-baggage-v1",
                    "version": "1.0",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["pending_action"], pending)
        self.assertEqual(
            process.await_args.args[1],
            "下线知识库文档 policy-baggage-v1 的 1.0 版本",
        )
        session = user_data_manager.load_user_data(
            self.client.cookies.get("session_id")
        )
        self.assertEqual(session["chat_history"], [])

    def test_admin_session_can_approve_without_replaying_password(self):
        self.client.post(
            "/auth/login",
            json={"role": "admin", "admin_token": "test-admin-token"},
        )
        with patch.object(
            web_main,
            "process_user_decision",
            new=AsyncMock(return_value="知识库变更已执行。"),
        ) as decision:
            response = self.client.post("/approve-action")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["response"], "知识库变更已执行。")
        decision.assert_awaited_once()

    def test_customer_session_cannot_approve(self):
        self.client.post("/auth/login", json={"role": "customer"})
        self.assertEqual(self.client.post("/approve-action").status_code, 403)

    def test_logout_removes_login_state(self):
        self.client.post(
            "/auth/login",
            json={"role": "customer"},
        )
        response = self.client.post("/auth/logout")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get("/", follow_redirects=False).status_code, 303)


if __name__ == "__main__":
    unittest.main()

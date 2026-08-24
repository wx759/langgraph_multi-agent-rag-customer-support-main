import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
            json={"display_name": "小云", "role": "customer"},
        )
        self.assertEqual(response.status_code, 200)

        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("小云", page.text)
        self.assertIn("普通用户", page.text)
        self.assertNotIn('id="governance-mode"', page.text)

    def test_admin_login_rejects_invalid_token(self):
        response = self.client.post(
            "/auth/login",
            json={
                "display_name": "管理员",
                "role": "admin",
                "admin_token": "wrong-token",
            },
        )
        self.assertEqual(response.status_code, 403)

    def test_admin_login_opens_governance_workspace(self):
        response = self.client.post(
            "/auth/login",
            json={
                "display_name": "管理员",
                "role": "admin",
                "admin_token": "test-admin-token",
            },
        )
        self.assertEqual(response.status_code, 200)

        page = self.client.get("/")
        self.assertIn("治理工作台", page.text)
        self.assertIn('id="governance-mode"', page.text)

    def test_logout_removes_login_state(self):
        self.client.post(
            "/auth/login",
            json={"display_name": "小云", "role": "customer"},
        )
        response = self.client.post("/auth/logout")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get("/", follow_redirects=False).status_code, 303)


if __name__ == "__main__":
    unittest.main()

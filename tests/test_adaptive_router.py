import unittest

from customer_support_chat.app.services.routing import route_user_request


class AdaptiveRouterTest(unittest.TestCase):
    def test_identity_question_routes_to_chat(self):
        decision = route_user_request("你是谁")
        self.assertEqual(decision.route, "direct")
        self.assertEqual(decision.domain, "general")

    def test_greeting_routes_to_chat(self):
        self.assertEqual(route_user_request("你好！").route, "direct")

    def test_capability_question_routes_to_chat(self):
        self.assertEqual(route_user_request("你能做什么？").route, "direct")

    def test_policy_route(self):
        decision = route_user_request("国际航班提前两天退票扣多少钱？")
        self.assertEqual(decision.route, "knowledge")
        self.assertEqual(decision.domain, "flight")

    def test_live_database_query_is_not_supported(self):
        decision = route_user_request("帮我查一下我的航班几点起飞？")
        self.assertEqual(decision.route, "direct")
        self.assertEqual(decision.domain, "flight")

    def test_action_route(self):
        decision = route_user_request("帮我把航班改到明天。")
        self.assertEqual(decision.route, "direct")
        self.assertEqual(decision.intent, "unsupported_live_business_operation")
        self.assertEqual(decision.domain, "flight")

    def test_knowledge_publish_routes_to_admin(self):
        decision = route_user_request("发布知识库文档 flight_change_policy.md")
        self.assertEqual(decision.route, "admin")
        self.assertEqual(decision.intent, "knowledge_change")

    def test_policy_word_does_not_force_action(self):
        decision = route_user_request("改签规则是什么？")
        self.assertEqual(decision.route, "knowledge")


if __name__ == "__main__":
    unittest.main()

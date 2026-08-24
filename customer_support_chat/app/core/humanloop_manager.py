# humanloop_manager.py
import os
from gohumanloop  import DefaultHumanLoopManager , APIProvider
#from gohumanloop import   APIProvider
from gohumanloop.adapters.langgraph_adapter import HumanloopAdapter
from gohumanloop.providers.terminal_provider import TerminalProvider 
from gohumanloop.utils import get_secret_from_env

# Initialize HumanLoopManager and HumanloopAdapter for GoHumanLoop
# This is done in a separate file to avoid circular imports
# humanloop_manager = DefaultHumanLoopManager(
#     initial_providers=TerminalProvider(name="TerminalProvider")
# )
# humanloop_adapter = HumanloopAdapter(humanloop_manager, default_timeout=60)

# Use the remote approval provider only when it is explicitly configured.
# Local development remains usable through the terminal provider.
if os.environ.get("GOHUMANLOOP_API_KEY"):
    humanloop_manager = DefaultHumanLoopManager(
        APIProvider(
            name="ApiProvider",
            api_base_url=os.environ.get(
                "GOHUMANLOOP_API_URL", "http://127.0.0.1:9800/api"
            ),
            api_key=get_secret_from_env("GOHUMANLOOP_API_KEY"),
            default_platform=os.environ.get("GOHUMANLOOP_PLATFORM", "feishu"),
        )
    )
else:
    humanloop_manager = DefaultHumanLoopManager(
        initial_providers=TerminalProvider(name="TerminalProvider")
    )
# 创建 LangGraphAdapter 实例
humanloop_adapter = HumanloopAdapter(
    manager=humanloop_manager,
    default_timeout=300,  # 默认超时时间为5分钟
)

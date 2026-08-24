from typing import Literal
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import tools_condition
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

# GoHumanLoop imports (moved to humanloop_manager.py to avoid circular imports)
# from gohumanloop.core.manager import DefaultHumanLoopManager
# from gohumanloop.adapters.langgraph_adapter import HumanloopAdapter
# from gohumanloop.providers.terminal_provider import TerminalProvider
from customer_support_chat.app.core.humanloop_manager import humanloop_adapter

from customer_support_chat.app.core.state import State
from customer_support_chat.app.core.logger import logger
from customer_support_chat.app.services.utils import (
  create_tool_node_with_fallback,
  flight_info_to_string,
  create_entry_node,
)
from customer_support_chat.app.services.tools.flights import fetch_user_flight_information
from customer_support_chat.app.services.policy_rag import policy_rag_service
from customer_support_chat.app.services.routing import route_user_request
# Import guardrail agents
from customer_support_chat.app.services.guardrails.guardrail_agents import (
    jailbreak_guardrail_agent,
    jailbreak_guardrail_agent_instructions,
    relevance_guardrail_agent,
    relevance_guardrail_agent_instructions,
)
from customer_support_chat.app.services.assistants.assistant_base import (
  Assistant,
  CompleteOrEscalate,
  llm,
)
# Import new assistants and their tools
from customer_support_chat.app.services.assistants.woocommerce_assistant import (
  woocommerce_assistant,
  ToWooCommerceProducts,
  ToWooCommerceOrders,
)
from customer_support_chat.app.services.tools.woocommerce import (
  search_products,
  search_orders,
)
from customer_support_chat.app.services.tools.forms import submit_form
from customer_support_chat.app.services.tools.blog import search_blog_posts
from customer_support_chat.app.services.assistants.form_submission_assistant import (
  form_submission_assistant,
  ToFormSubmission,
)
from customer_support_chat.app.services.assistants.blog_search_assistant import (
  blog_search_assistant,
  ToBlogSearch,
)

from customer_support_chat.app.services.assistants.primary_assistant import (
  primary_assistant,
  primary_assistant_tools,
  ToFlightBookingAssistant,
  ToBookCarRental,
  ToHotelBookingAssistant,
  ToBookExcursion,
)
from customer_support_chat.app.services.assistants.flight_booking_assistant import (
  flight_booking_assistant,
  update_flight_safe_tools,
  update_flight_sensitive_tools,
)
from customer_support_chat.app.services.assistants.car_rental_assistant import (
  car_rental_assistant,
  book_car_rental_safe_tools,
  book_car_rental_sensitive_tools,
)
from customer_support_chat.app.services.assistants.hotel_booking_assistant import (
  hotel_booking_assistant,
  book_hotel_safe_tools,
  book_hotel_sensitive_tools,
)
from customer_support_chat.app.services.assistants.excursion_assistant import (
  excursion_assistant,
  book_excursion_safe_tools,
  book_excursion_sensitive_tools,
)

# Initialize HumanLoopManager and HumanloopAdapter for GoHumanLoop
# humanloop_manager = DefaultHumanLoopManager(
#     initial_providers=TerminalProvider(name="TerminalProvider")
# )
# humanloop_adapter = HumanloopAdapter(humanloop_manager, default_timeout=60)
# Moved to humanloop_manager.py to avoid circular imports

# Initialize the graph
builder = StateGraph(State)

def user_info(state: State, config: RunnableConfig):
  # Fetch user flight information
  flight_info = fetch_user_flight_information.invoke(input={}, config=config)
  user_info_str = flight_info_to_string(flight_info)
  return {"user_info": user_info_str}

builder.add_node("fetch_user_info", user_info)

# --- Security Guardrail Node ---
def guardrail_check(state: State, config: RunnableConfig):
    """Node to check user input for safety and relevance."""
    # Get the latest user message
    # Assuming the last message is always from the user in this context
    user_messages = [msg for msg in state["messages"] if isinstance(msg, HumanMessage)]
    if not user_messages:
        logger.warning("No user message found for guardrail check. Allowing.")
        return {
            "messages": [AIMessage(content="No user input to check. Please provide a query.")],
            "guardrail_passed": False,
        }
    
    latest_user_message = user_messages[-1]
    user_input = latest_user_message.content
    
    logger.info(f"🛡️ Checking safety and relevance for user input: '{user_input}'")
    
    # 1. Check for Jailbreak attempts
    jailbreak_prompt = f"{jailbreak_guardrail_agent_instructions}\n\nUser Input: {user_input}"
    jailbreak_result = jailbreak_guardrail_agent.invoke(jailbreak_prompt)
    
    if not jailbreak_result.is_safe:
        logger.warning(f"🚨 Jailbreak attempt detected: {jailbreak_result.reasoning}")
        return {
            "messages": [AIMessage(content=f"I cannot assist with that request. Reason: {jailbreak_result.reasoning}")],
            "guardrail_passed": False,
        }

    # 2. Check for Relevance
    relevance_prompt = f"{relevance_guardrail_agent_instructions}\n\nUser Input: {user_input}"
    relevance_result = relevance_guardrail_agent.invoke(relevance_prompt)
    
    if not relevance_result.is_relevant:
        logger.warning(f"⚠️ Irrelevant input detected: {relevance_result.reasoning}")
        # For now, we will still allow the conversation to proceed, but log the issue.
        # This could be changed to return a message and end the conversation if desired.
        # return {
        #     "messages": [HumanMessage(content=f"I can only help with queries related to flights, hotels, car rentals, excursions, e-commerce, forms, and blog searches. Your query seems unrelated. Reason: {relevance_result.reasoning}")]
        # }
        
    # If both checks pass, the input is safe and (at least potentially) relevant.
    logger.info("✅ Input passed safety and relevance checks.")
    return {"messages": [], "guardrail_passed": True}

builder.add_node("guardrail_check", guardrail_check)


def route_after_guardrail(state: State) -> Literal["request_router", "__end__"]:
    return "request_router" if state.get("guardrail_passed") else END


def request_router(state: State) -> dict:
    user_messages = [message for message in state["messages"] if isinstance(message, HumanMessage)]
    query = str(user_messages[-1].content)
    try:
        decision = route_user_request(query)
        return {"route_decision": decision.model_dump()}
    except Exception as exc:
        logger.warning(f"Adaptive router failed; falling back to primary assistant: {exc}")
        return {
            "route_decision": {
                "route": "database",
                "domain": "general",
                "confidence": 0.0,
                "reason": "router unavailable; fallback to primary assistant",
            }
        }


def route_after_request(state: State) -> Literal["policy_rag", "primary_assistant"]:
    decision = state.get("route_decision", {})
    return "policy_rag" if decision.get("route") == "policy" else "primary_assistant"


def policy_rag(state: State) -> dict:
    user_messages = [message for message in state["messages"] if isinstance(message, HumanMessage)]
    query = str(user_messages[-1].content)
    try:
        documents = policy_rag_service.retrieve(query)
    except Exception as exc:
        logger.exception(f"Policy RAG service failed: {exc}")
        return {
            "retrieved_documents": [],
            "messages": [AIMessage(content="政策知识服务暂时不可用，请稍后重试或联系人工客服。")],
        }
    if not documents:
        return {
            "retrieved_documents": [],
            "messages": [AIMessage(content="当前政策知识库中没有找到足够依据，建议补充信息或联系人工客服。")],
        }

    evidence = "\n\n".join(
        f"[{index}] {item['title']} | v{item.get('version', '')} | {item.get('section_title', '')}\n"
        f"{item.get('content', '')}"
        for index, item in enumerate(documents, 1)
    )
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "你是旅行客服政策问答助手。只能依据给出的政策证据回答；"
                    "注意版本、地区、渠道、产品类型和例外条件。证据不足时明确说明无法确定。"
                    "回答结尾使用“依据：”列出实际使用的文档标题、版本和章节，不得编造来源。"
                )
            ),
            HumanMessage(content=f"用户问题：{query}\n\n政策证据：\n{evidence}"),
        ]
    )
    return {
        "retrieved_documents": documents,
        "messages": [AIMessage(content=response.content)],
    }


builder.add_node("request_router", request_router)
builder.add_node("policy_rag", policy_rag)

# --- Graph Edges ---
builder.add_edge(START, "fetch_user_info")
builder.add_edge("fetch_user_info", "guardrail_check")
builder.add_conditional_edges(
  "guardrail_check",
  route_after_guardrail,
  {"request_router": "request_router", END: END},
)
builder.add_conditional_edges(
  "request_router",
  route_after_request,
  {"policy_rag": "policy_rag", "primary_assistant": "primary_assistant"},
)
builder.add_edge("policy_rag", END)

# Flight Booking Assistant
builder.add_node(
  "enter_update_flight",
  create_entry_node("Flight Updates & Booking Assistant", "update_flight"),
)
builder.add_node("update_flight", flight_booking_assistant)
builder.add_edge("enter_update_flight", "update_flight")
builder.add_node(
  "update_flight_safe_tools",
  create_tool_node_with_fallback(update_flight_safe_tools),
)
builder.add_node(
  "update_flight_sensitive_tools",
  create_tool_node_with_fallback(update_flight_sensitive_tools),
)

def route_update_flight(state: State) -> Literal[
  "update_flight_safe_tools",
  "update_flight_sensitive_tools",
  "primary_assistant",
  "__end__",
]:
  route = tools_condition(state)
  if route == END:
      return END
  tool_calls = state["messages"][-1].tool_calls
  safe_toolnames = [t.name for t in update_flight_safe_tools]
  if all(tc["name"] in safe_toolnames for tc in tool_calls):
      return "update_flight_safe_tools"
  return "update_flight_sensitive_tools"

# Helper function to check if CompleteOrEscalate was executed
def should_route_to_primary(state: State) -> bool:
    if state["messages"] and len(state["messages"]) > 0:
        last_message = state["messages"][-1]
        # Check if the last message is a tool response containing CompleteOrEscalate result
        if hasattr(last_message, 'content') and isinstance(last_message.content, str):
            return 'Task completed/escalated to main assistant' in last_message.content
    return False

# Route functions for tool execution results
def route_update_flight_tools(state: State) -> Literal["update_flight", "primary_assistant"]:
    return "primary_assistant" if should_route_to_primary(state) else "update_flight"

def route_car_rental_tools(state: State) -> Literal["book_car_rental", "primary_assistant"]:
    return "primary_assistant" if should_route_to_primary(state) else "book_car_rental"

def route_hotel_tools(state: State) -> Literal["book_hotel", "primary_assistant"]:
    return "primary_assistant" if should_route_to_primary(state) else "book_hotel"

def route_excursion_tools(state: State) -> Literal["book_excursion", "primary_assistant"]:
    return "primary_assistant" if should_route_to_primary(state) else "book_excursion"

# WooCommerce Assistant
builder.add_node(
  "enter_woocommerce",
  create_entry_node("WooCommerce Assistant", "woocommerce"),
)
builder.add_node("woocommerce", woocommerce_assistant)
builder.add_edge("enter_woocommerce", "woocommerce")
builder.add_node(
  "woocommerce_safe_tools",
  create_tool_node_with_fallback([search_products, search_orders, CompleteOrEscalate]), # Include WooCommerce tools
)

def route_woocommerce(state: State) -> Literal[
  "woocommerce_safe_tools",
  "primary_assistant",
  "__end__",
]:
  route = tools_condition(state)
  if route == END:
      return END
  return "woocommerce_safe_tools"

def route_woocommerce_tools(state: State) -> Literal["woocommerce", "primary_assistant"]:
    logger.info(f"🤖 WooCommerce tools routing check")
    if should_route_to_primary(state):
        logger.info(f"➡️ Routing from WooCommerce tools back to primary assistant")
        return "primary_assistant"
    else:
        logger.info(f"➡️ Routing from WooCommerce tools back to WooCommerce assistant")
        return "woocommerce"

builder.add_conditional_edges("woocommerce_safe_tools", route_woocommerce_tools)
builder.add_conditional_edges("woocommerce", route_woocommerce)

# Form Submission Assistant
builder.add_node(
  "enter_form_submission",
  create_entry_node("Form Submission Assistant", "form_submission"),
)
builder.add_node("form_submission", form_submission_assistant)
builder.add_edge("enter_form_submission", "form_submission")
builder.add_node(
  "form_submission_safe_tools",
  create_tool_node_with_fallback([submit_form, CompleteOrEscalate]), # Include form submission tool
)

def route_form_submission(state: State) -> Literal[
  "form_submission_safe_tools",
  "primary_assistant",
  "__end__",
]:
  route = tools_condition(state)
  if route == END:
      return END
  return "form_submission_safe_tools"

def route_form_submission_tools(state: State) -> Literal["form_submission", "primary_assistant"]:
    return "primary_assistant" if should_route_to_primary(state) else "form_submission"

builder.add_conditional_edges("form_submission_safe_tools", route_form_submission_tools)
builder.add_conditional_edges("form_submission", route_form_submission)

# Blog Search Assistant
builder.add_node(
  "enter_blog_search",
  create_entry_node("Blog Search Assistant", "blog_search"),
)
builder.add_node("blog_search", blog_search_assistant)
builder.add_edge("enter_blog_search", "blog_search")
builder.add_node(
  "blog_search_safe_tools",
  create_tool_node_with_fallback([search_blog_posts, CompleteOrEscalate]), # Include blog search tool
)

def route_blog_search(state: State) -> Literal[
  "blog_search_safe_tools",
  "primary_assistant",
  "__end__",
]:
  route = tools_condition(state)
  if route == END:
      return END
  return "blog_search_safe_tools"

def route_blog_search_tools(state: State) -> Literal["blog_search", "primary_assistant"]:
    return "primary_assistant" if should_route_to_primary(state) else "blog_search"

builder.add_conditional_edges("blog_search_safe_tools", route_blog_search_tools)
builder.add_conditional_edges("blog_search", route_blog_search)

builder.add_conditional_edges("update_flight_safe_tools", route_update_flight_tools)
builder.add_conditional_edges("update_flight_sensitive_tools", route_update_flight_tools)
builder.add_conditional_edges("update_flight", route_update_flight)

# Car Rental Assistant
builder.add_node(
  "enter_book_car_rental",
  create_entry_node("Car Rental Assistant", "book_car_rental"),
)
builder.add_node("book_car_rental", car_rental_assistant)
builder.add_edge("enter_book_car_rental", "book_car_rental")
builder.add_node(
  "book_car_rental_safe_tools",
  create_tool_node_with_fallback(book_car_rental_safe_tools),
)
builder.add_node(
  "book_car_rental_sensitive_tools",
  create_tool_node_with_fallback(book_car_rental_sensitive_tools),
)

def route_book_car_rental(state: State) -> Literal[
  "book_car_rental_safe_tools",
  "book_car_rental_sensitive_tools",
  "primary_assistant",
  "__end__",
]:
  route = tools_condition(state)
  if route == END:
      return END
  tool_calls = state["messages"][-1].tool_calls
  safe_toolnames = [t.name for t in book_car_rental_safe_tools]
  if all(tc["name"] in safe_toolnames for tc in tool_calls):
      return "book_car_rental_safe_tools"
  return "book_car_rental_sensitive_tools"

builder.add_conditional_edges("book_car_rental_safe_tools", route_car_rental_tools)
builder.add_conditional_edges("book_car_rental_sensitive_tools", route_car_rental_tools)
builder.add_conditional_edges("book_car_rental", route_book_car_rental)

# Hotel Booking Assistant
builder.add_node(
  "enter_book_hotel",
  create_entry_node("Hotel Booking Assistant", "book_hotel"),
)
builder.add_node("book_hotel", hotel_booking_assistant)
builder.add_edge("enter_book_hotel", "book_hotel")
builder.add_node(
  "book_hotel_safe_tools",
  create_tool_node_with_fallback(book_hotel_safe_tools),
)
builder.add_node(
  "book_hotel_sensitive_tools",
  create_tool_node_with_fallback(book_hotel_sensitive_tools),
)

def route_book_hotel(state: State) -> Literal[
  "book_hotel_safe_tools",
  "book_hotel_sensitive_tools",
  "primary_assistant",
  "__end__",
]:
  route = tools_condition(state)
  if route == END:
      return END
  tool_calls = state["messages"][-1].tool_calls
  safe_toolnames = [t.name for t in book_hotel_safe_tools]
  if all(tc["name"] in safe_toolnames for tc in tool_calls):
      return "book_hotel_safe_tools"
  return "book_hotel_sensitive_tools"

builder.add_conditional_edges("book_hotel_safe_tools", route_hotel_tools)
builder.add_conditional_edges("book_hotel_sensitive_tools", route_hotel_tools)
builder.add_conditional_edges("book_hotel", route_book_hotel)

# Excursion Assistant
builder.add_node(
  "enter_book_excursion",
  create_entry_node("Trip Recommendation Assistant", "book_excursion"),
)
builder.add_node("book_excursion", excursion_assistant)
builder.add_edge("enter_book_excursion", "book_excursion")
builder.add_node(
  "book_excursion_safe_tools",
  create_tool_node_with_fallback(book_excursion_safe_tools),
)
builder.add_node(
  "book_excursion_sensitive_tools",
  create_tool_node_with_fallback(book_excursion_sensitive_tools),
)

def route_book_excursion(state: State) -> Literal[
  "book_excursion_safe_tools",
  "book_excursion_sensitive_tools",
  "primary_assistant",
  "__end__",
]:
  route = tools_condition(state)
  if route == END:
      return END
  tool_calls = state["messages"][-1].tool_calls
  safe_toolnames = [t.name for t in book_excursion_safe_tools]
  if all(tc["name"] in safe_toolnames for tc in tool_calls):
      return "book_excursion_safe_tools"
  return "book_excursion_sensitive_tools"

builder.add_conditional_edges("book_excursion_safe_tools", route_excursion_tools)
builder.add_conditional_edges("book_excursion_sensitive_tools", route_excursion_tools)
builder.add_conditional_edges("book_excursion", route_book_excursion)

# Primary Assistant
builder.add_node("primary_assistant", primary_assistant)
builder.add_node(
  "primary_assistant_tools", create_tool_node_with_fallback(primary_assistant_tools)
)

def route_primary_assistant(state: State) -> Literal[
  "primary_assistant_tools",
  "enter_update_flight",
  "enter_book_car_rental",
  "enter_book_hotel",
  "enter_book_excursion",
  "enter_woocommerce", # New route
  "enter_form_submission", # New route
  "enter_blog_search", # New route
  "__end__",
]:
  route = tools_condition(state)
  if route == END:
      return END
  tool_calls = state["messages"][-1].tool_calls
  if tool_calls:
      tool_name = tool_calls[0]["name"]
      if tool_name == ToFlightBookingAssistant.__name__:
          return "enter_update_flight"
      elif tool_name == ToBookCarRental.__name__:
          return "enter_book_car_rental"
      elif tool_name == ToHotelBookingAssistant.__name__:
          return "enter_book_hotel"
      elif tool_name == ToBookExcursion.__name__:
          return "enter_book_excursion"
      elif tool_name == ToWooCommerceProducts.__name__ or tool_name == ToWooCommerceOrders.__name__:
          return "enter_woocommerce"
      elif tool_name == ToFormSubmission.__name__:
          return "enter_form_submission"
      elif tool_name == ToBlogSearch.__name__:
          return "enter_blog_search"
      else:
          return "primary_assistant_tools"
  return "primary_assistant"

builder.add_conditional_edges(
  "primary_assistant",
  route_primary_assistant,
  {
      "enter_update_flight": "enter_update_flight",
      "enter_book_car_rental": "enter_book_car_rental",
      "enter_book_hotel": "enter_book_hotel",
      "enter_book_excursion": "enter_book_excursion",
      "enter_woocommerce": "enter_woocommerce", # New edge
      "enter_form_submission": "enter_form_submission", # New edge
      "enter_blog_search": "enter_blog_search", # New edge
      "primary_assistant_tools": "primary_assistant_tools",
      END: END,
  },
)
builder.add_edge("primary_assistant_tools", "primary_assistant")

# Compile the graph with interrupts
interrupt_nodes = [
  "update_flight_sensitive_tools",
  "book_car_rental_sensitive_tools",
  "book_hotel_sensitive_tools",
  "book_excursion_sensitive_tools",
  # No interrupts needed for new assistants as they don't have sensitive operations
]

memory = MemorySaver()
multi_agentic_graph = builder.compile(
  checkpointer=memory,
  interrupt_before=interrupt_nodes,
)

# LangGraph Agent Server supplies its own checkpointer when loaded by
# `langgraph dev`, while the existing CLI/web application keeps MemorySaver.
langgraph_app = builder.compile(interrupt_before=interrupt_nodes)

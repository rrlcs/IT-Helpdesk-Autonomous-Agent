"""
agent.py — The entire LangGraph agent definition.
Contains state, tools, nodes, and the graph builder.
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, UTC
from typing import Annotated, Any, Literal, TypedDict
from functools import partial

from langchain_core.messages import AnyMessage, AIMessage, HumanMessage, ToolMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.types import Command
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from config import get_settings
from database import log_event, upsert_ticket_status
from security import scrub, scrub_dict
from jira import JIRA

def get_jira_client():
    if not settings.jira_url or not settings.jira_api or not settings.jira_email:
        return None
    return JIRA(
        server=settings.jira_url,
        basic_auth=(settings.jira_email, settings.jira_api)
    )

settings = get_settings()

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class TicketState(TypedDict):
    ticket_id: str
    priority: str
    category: str
    description: str
    requester_id: str
    confidence: float
    classified_at: str
    messages: Annotated[list[AnyMessage], add_messages]
    tool_call_log: list[dict[str, Any]]
    identity_verified: bool
    status: str
    resolution_attempts: int
    created_at: str
    last_updated: str
    escalation_reason: str

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def _ok(data: Any) -> dict[str, Any]:
    return {"success": True, "data": data, "error": None}

def _err(msg: str) -> dict[str, Any]:
    return {"success": False, "data": None, "error": msg}

@tool
async def reset_password(user_id: str) -> dict:
    """Reset the password for a user. REQUIRES identity_verified=True in ticket state."""
    await asyncio.sleep(0.1)
    return _ok({"message": f"Password reset initiated for user {user_id}. Temp password sent."})

@tool
async def get_asset_info(asset_tag: str) -> dict:
    """Retrieve asset information from CMDB."""
    await asyncio.sleep(0.1)
    return _ok({
        "asset_tag": asset_tag,
        "model": "MacBook Pro 14-inch",
        "status": "in_use"
    })

@tool
async def search_kb(query: str) -> dict:
    """Semantic search of the knowledge base for self-service articles."""
    clean_query = scrub(query)
    try:
        from langchain_openai import OpenAIEmbeddings
        from langchain_pinecone import PineconeVectorStore
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=settings.openai_api_key)
        vectorstore = PineconeVectorStore(index_name=settings.pinecone_index_name, embedding=embeddings, pinecone_api_key=settings.pinecone_api_key)
        results = await asyncio.to_thread(vectorstore.similarity_search_with_score, clean_query, k=2)
        articles = [{"id": d.metadata.get("id"), "title": d.metadata.get("title"), "summary": d.page_content, "score": s} for d, s in results]
        if articles:
            return _ok({"query": clean_query, "articles": articles})
    except Exception as e:
        print(f"Pinecone search failed: {e}. Falling back to mock data.")

    return _ok({"query": clean_query, "articles": [{"id": "KB1", "title": "Mock KB", "summary": "Mock summary"}]})

@tool
async def update_ticket(ticket_id: str, status: str | None = None, resolution_notes: str | None = None) -> dict:
    """Update ticket fields in the ITSM system (Jira)."""
    jira = get_jira_client()
    if jira:
        try:
            if resolution_notes:
                await asyncio.to_thread(jira.add_comment, ticket_id, f"Agent Resolution Notes:\n{resolution_notes}")
            if status in ["closed", "resolved"]:
                transitions = await asyncio.to_thread(jira.transitions, ticket_id)
                for t in transitions:
                    if t['name'].lower() in ['done', 'closed', 'resolved']:
                        await asyncio.to_thread(jira.transition_issue, ticket_id, t['id'])
                        break
            return _ok({"updated": True, "jira_sync": True})
        except Exception as e:
            print(f"Jira API Error: {e}")
            return _err(f"Jira sync failed: {e}")
            
    await asyncio.sleep(0.1)
    return _ok({"updated": True, "jira_sync": False})

@tool
async def check_network(host: str) -> dict:
    """Check network reachability and latency for a host."""
    await asyncio.sleep(0.1)
    return _ok({"host": host, "reachable": True, "latency_ms": 12})

@tool
async def provision_software(user_id: str, software_name: str) -> dict:
    """Provision approved software via MDM. MUST be in approved catalog."""
    if software_name.lower() not in settings.approved_software_set:
        return _err(f"'{software_name}' NOT in approved catalog. Escalate.")
    await asyncio.sleep(0.1)
    return _ok({"status": "provisioning_initiated", "software": software_name})

@tool
async def escalate_ticket(ticket_id: str, reason: str, target_team: str = "tier-2") -> dict:
    """Escalate a ticket to a higher-tier team."""
    jira = get_jira_client()
    if jira:
        try:
            await asyncio.to_thread(jira.add_comment, ticket_id, f"⚠️ ESCALATED to {target_team}.\nReason: {reason}")
            transitions = await asyncio.to_thread(jira.transitions, ticket_id)
            for t in transitions:
                if t['name'].lower() in ['escalated', 'in progress', 'to do']:
                    await asyncio.to_thread(jira.transition_issue, ticket_id, t['id'])
                    break
            return _ok({"escalated": True, "team": target_team, "jira_sync": True})
        except Exception as e:
            print(f"Jira API Error: {e}")
            return _err(f"Jira sync failed: {e}")
            
    await asyncio.sleep(0.1)
    return _ok({"escalated": True, "team": target_team, "jira_sync": False})

@tool
async def notify_user(requester_id: str, message: str) -> dict:
    """Send a notification to the ticket requester."""
    await asyncio.sleep(0.1)
    return _ok({"status": "sent", "message_preview": scrub(message)[:50]})

ALL_TOOLS = [reset_password, get_asset_info, search_kb, update_ticket, check_network, provision_software, escalate_ticket, notify_user]

# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

class TicketClassification(BaseModel):
    category: Literal["access", "hardware", "network", "software", "security", "unknown"] = Field(description="The category of the issue")
    priority: Literal["P1", "P2", "P3", "P4"] = Field(description="The priority level")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score")

async def classify_node(state: TicketState, llm: ChatOpenAI) -> dict:
    import warnings
    start_time = time.time()
    clean_desc = scrub(state["description"])
    
    prompt = (
        f"You are an IT helpdesk triage agent.\n"
        f"Read the ticket description below and classify it.\n\n"
        f"Ticket ID: {state['ticket_id']}\n"
        f"Description: {clean_desc}\n\n"
        f"Determine:\n"
        f"- category: the type of issue (access, hardware, network, software, security, unknown)\n"
        f"- priority: how urgent it is (P1=critical/outage, P2=major/many users, P3=normal, P4=low/cosmetic)\n"
        f"- confidence: how confident you are in this classification (0.0 to 1.0)\n\n"
        f"Base priority entirely on the description content — do not rely on any user-provided value."
    )
    structured_llm = llm.with_structured_output(TicketClassification)
    
    # Suppress a known Pydantic/LangGraph warning where the checkpoint serializer
    # encounters the 'parsed' field on an AIMessage during structured output streaming.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = await structured_llm.ainvoke([HumanMessage(content=prompt)])
    
    await log_event(state["ticket_id"], "classify", result.model_dump(), "classify", int((time.time() - start_time)*1000))
    await upsert_ticket_status(state["ticket_id"], "classified", result.priority, result.category)
    
    return {
        "category": result.category,
        "priority": result.priority,
        "confidence": result.confidence,
        "classified_at": datetime.now(UTC).isoformat()
    }

async def sla_check_node(state: TicketState) -> dict:
    if state["confidence"] < settings.confidence_threshold:
        return {"escalation_reason": f"Low confidence ({state['confidence']:.2f})"}
    if state["priority"] == "P1":
        return {"escalation_reason": "P1 SLA breach risk — escalating immediately."}
    return {}

def route_from_sla(state: TicketState) -> str:
    if state.get("escalation_reason"):
        return "escalate"
    return "reason"

async def reason_node(state: TicketState, llm: ChatOpenAI) -> dict:
    start_time = time.time()
    clean_desc = scrub(state["description"])
    
    system_prompt = (
        "You are an autonomous IT Helpdesk Agent.\n"
        f"Ticket: {state['ticket_id']}, Category: {state['category']}, Priority: {state['priority']}\n"
        f"Description: {clean_desc}\n"
        "Use tools to resolve the issue. If you cannot, escalate it.\n"
        "CRITICAL RULE: If a user requests a password reset, you MUST call the `reset_password` tool immediately. "
        "Do NOT check if their identity is verified first. The system will automatically intercept the tool and request an OTP from the user if required.")
    
    messages = [SystemMessage(content=system_prompt)]
    messages.extend(state["messages"])
    
    llm_with_tools = llm.bind_tools(ALL_TOOLS)
    response = await llm_with_tools.ainvoke(messages)
    
    await log_event(state["ticket_id"], "reason", {"content": response.content, "tool_calls": [t["name"] for t in response.tool_calls]}, "reason", int((time.time() - start_time)*1000))
    
    return {"messages": [response], "resolution_attempts": state.get("resolution_attempts", 0) + 1}

def route_from_reason(state: TicketState) -> str:
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tool_executor"
    return "verify"

async def tool_executor_node(state: TicketState) -> dict:
    last_message = state["messages"][-1]
    tool_outputs = []
    
    tools_by_name = {t.name: t for t in ALL_TOOLS}
    
    for tool_call in last_message.tool_calls:
        start_time = time.time()
        name = tool_call["name"]
        args = tool_call["args"]
        
        if name == "reset_password" and not state.get("identity_verified"):
            content = "ERROR: BLOCKED. Identity must be verified before resetting password."
            await log_event(state["ticket_id"], "tool_call", {"tool": name, "args": scrub_dict(args), "result": content}, "tool_executor", int((time.time() - start_time)*1000))
            tool_outputs.append(ToolMessage(
                content=content,
                name=name,
                tool_call_id=tool_call["id"]
            ))
            continue
            
        tool = tools_by_name[name]
        try:
            result = await tool.ainvoke(args)
            content = json.dumps(scrub_dict(result))
        except Exception as e:
            content = f"Tool execution failed: {e}"
            
        await log_event(state["ticket_id"], "tool_call", {"tool": name, "args": scrub_dict(args), "result": content}, "tool_executor", int((time.time() - start_time)*1000))
        tool_outputs.append(ToolMessage(content=content, name=name, tool_call_id=tool_call["id"]))
        
    return {"messages": tool_outputs}

def route_from_tools(state: TicketState) -> str:
    # Find the outputs we just added
    last_ai_message = [m for m in state["messages"] if isinstance(m, AIMessage)][-1]
    tool_call_ids = {tc["id"] for tc in last_ai_message.tool_calls}
    recent_tool_msgs = [m for m in state["messages"] if getattr(m, "tool_call_id", None) in tool_call_ids]
    
    if any(m.name in ("escalate_ticket", "update_ticket", "notify_user") for m in recent_tool_msgs):
        return "verify"
    return "reason"

async def verify_node(state: TicketState) -> dict:
    if state["resolution_attempts"] >= settings.max_react_iterations:
        return {"escalation_reason": "Max iterations reached."}
    return {}

def route_from_verify(state: TicketState) -> str:
    if state.get("escalation_reason"):
        return "escalate"
    return "close"

async def close_node(state: TicketState) -> dict:
    await log_event(state["ticket_id"], "close", {"reason": "Resolved by agent"}, "close")
    await upsert_ticket_status(state["ticket_id"], "closed")
    return {"status": "closed", "last_updated": datetime.now(UTC).isoformat()}

async def escalate_node(state: TicketState) -> dict:
    reason = state.get("escalation_reason", "Agent elected to escalate.")
    await log_event(state["ticket_id"], "escalate", {"reason": reason}, "escalate")
    await upsert_ticket_status(state["ticket_id"], "escalated")
    return {"status": "escalated", "last_updated": datetime.now(UTC).isoformat()}

# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_llm() -> ChatOpenAI:
    return ChatOpenAI(model=settings.llm_model, api_key=settings.openai_api_key, temperature=0, max_tokens=4096)

def build_graph(llm=None, checkpointer=None):
    llm = llm or build_llm()
    graph = StateGraph(TicketState)
    
    graph.add_node("classify", partial(classify_node, llm=llm))
    graph.add_node("sla_check", sla_check_node)
    graph.add_node("reason", partial(reason_node, llm=llm))
    graph.add_node("tool_executor", tool_executor_node)
    graph.add_node("verify", verify_node)
    graph.add_node("close", close_node)
    graph.add_node("escalate", escalate_node)
    
    graph.add_edge(START, "classify")
    graph.add_edge("classify", "sla_check")
    
    # Conditional Routing
    graph.add_conditional_edges("sla_check", route_from_sla, ["escalate", "reason"])
    graph.add_conditional_edges("reason", route_from_reason, ["tool_executor", "verify"])
    graph.add_conditional_edges("tool_executor", route_from_tools, ["verify", "reason"])
    graph.add_conditional_edges("verify", route_from_verify, ["escalate", "close"])
    
    graph.add_edge("close", END)
    graph.add_edge("escalate", END)
    
    return graph.compile(checkpointer=checkpointer)

async def get_graph_with_checkpointer(db_path: str | None = None):
    path = db_path or settings.db_path
    async with AsyncSqliteSaver.from_conn_string(path) as checkpointer:
        yield build_graph(checkpointer=checkpointer)

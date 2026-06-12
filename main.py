"""
main.py — FastAPI application, REST routes, and WebSocket endpoints.
"""
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, Depends
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from agent import get_graph_with_checkpointer, TicketState
from database import init_db, get_audit_trail
from security import issue_otp, verify_otp, is_identity_verified, scrub
from collections import defaultdict

# ---------------------------------------------------------------------------
# Pub/Sub Broker for WebSockets
# ---------------------------------------------------------------------------
class EventBroker:
    def __init__(self):
        self.queues = defaultdict(list)
        self.history = defaultdict(list)

    def subscribe(self, topic: str):
        q = asyncio.Queue()
        # Feed history first
        for event in self.history[topic]:
            q.put_nowait(event)
        self.queues[topic].append(q)
        return q

    def unsubscribe(self, topic: str, q: asyncio.Queue):
        if q in self.queues[topic]:
            self.queues[topic].remove(q)

    async def publish(self, topic: str, message: dict):
        self.history[topic].append(message)
        for q in self.queues[topic]:
            await q.put(message)

broker = EventBroker()

# ---------------------------------------------------------------------------
# App Setup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    
    # LangSmith observability: LangChain reads these from os.environ, not from
    # our Settings object, so we push them explicitly at startup.
    from config import get_settings
    import os
    s = get_settings()
    if s.langchain_api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = str(s.langchain_tracing_v2).lower()
        os.environ["LANGCHAIN_API_KEY"] = s.langchain_api_key
        os.environ["LANGCHAIN_PROJECT"] = s.langchain_project
        if s.langchain_tracing_v2:
            print(f"✅ LangSmith tracing enabled → project: '{s.langchain_project}'")
        else:
            print("ℹ️  LangSmith key present but LANGCHAIN_TRACING_V2=false. Set it to true to enable tracing.")
    else:
        print("ℹ️  LangSmith not configured (no LANGCHAIN_API_KEY). Running without cloud observability.")
    
    yield

app = FastAPI(title="IT Helpdesk Autonomous Agent", version="1.0.0", lifespan=lifespan)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class TicketRequest(BaseModel):
    description: str
    requester_id: str
    # Priority is intentionally NOT provided by the user.
    # The LLM determines it from the description in classify_node.

class OTPRequest(BaseModel):
    otp: str

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def get_index():
    with open("index.html", "r") as f:
        return f.read()

@app.post("/tickets/{ticket_id}/process", status_code=202)
async def process_ticket(ticket_id: str, request: TicketRequest):
    """
    Trigger the background processing of a ticket.
    Returns immediately with a 202 Accepted.
    """
    state: TicketState = {
        "ticket_id": ticket_id,
        "priority": "unknown",          # LLM will determine this in classify_node
        "category": "unknown",
        "description": request.description,
        "requester_id": request.requester_id,
        "confidence": 0.0,
        "classified_at": "",
        "messages": [],
        "tool_call_log": [],
        "identity_verified": False,
        "status": "open",
        "resolution_attempts": 0,
        "created_at": "",
        "last_updated": "",
        "escalation_reason": "",
    }

    asyncio.create_task(_run_agent(ticket_id, state))

    return {
        "ticket_id": ticket_id,
        "status": "processing",
        "ws_url": f"/ws/tickets/{ticket_id}",
        "audit_url": f"/tickets/{ticket_id}/audit"
    }

async def _run_agent(ticket_id: str, state: TicketState):
    """Run the LangGraph agent in the background and publish events."""
    try:
        async for graph in get_graph_with_checkpointer():
            async for event in graph.astream_events(state, config={"configurable": {"thread_id": ticket_id}}, version="v2"):
                await broker.publish(ticket_id, event)
            await broker.publish(ticket_id, {"event": "EOF", "name": "EOF"})
    except Exception as e:
        print(f"Error processing ticket {ticket_id}: {e}")

@app.post("/tickets/{ticket_id}/verify-identity")
async def verify_identity(ticket_id: str, request: OTPRequest):
    """Verify an OTP. If valid, update the ticket state to identity_verified=True."""
    if not verify_otp(ticket_id, request.otp):
        raise HTTPException(status_code=401, detail="Invalid or expired OTP")
        
    asyncio.create_task(_run_agent_retry(ticket_id))
    return {"status": "Identity verified. Agent resuming process."}

async def _run_agent_retry(ticket_id: str):
    """Resume the agent after identity verification."""
    try:
        async for graph in get_graph_with_checkpointer():
            config = {"configurable": {"thread_id": ticket_id}}
            current_state = await graph.aget_state(config)
            if current_state.values:
                await graph.aupdate_state(config, {"identity_verified": True})
                from langchain_core.messages import HumanMessage
                
                # We use astream_events so we can publish to websocket!
                retry_input = {"messages": [HumanMessage(content="System: User identity has been verified successfully. Please proceed with the password reset.")]}
                async for event in graph.astream_events(retry_input, config=config, version="v2"):
                    await broker.publish(ticket_id, event)
                await broker.publish(ticket_id, {"event": "EOF", "name": "EOF"})
    except Exception as e:
        print(f"Error retrying ticket {ticket_id}: {e}")

@app.get("/tickets/{ticket_id}/audit")
async def get_audit(ticket_id: str):
    """Retrieve the full audit trail for a ticket."""
    events = await get_audit_trail(ticket_id)
    return {"ticket_id": ticket_id, "events": events, "count": len(events)}

# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------

@app.websocket("/ws/tickets/{ticket_id}")
async def websocket_endpoint(websocket: WebSocket, ticket_id: str):
    """Stream LangGraph events as they happen using the EventBroker."""
    await websocket.accept()
    q = broker.subscribe(ticket_id)
    
    try:
        while True:
            event = await q.get()
            if event.get("event") == "EOF":
                break
                
            # Simplify event data for client
            event_type = event["event"]
            name = event["name"]
            
            safe_data = {"status": "started" if "start" in event_type else "completed"}
            if "tool" in event_type:
                safe_data = {"tool": name, "status": safe_data["status"]}
            elif "model" in event_type:
                safe_data = {"model": "gpt-4o", "status": safe_data["status"]}
            elif "chain" in event_type:
                safe_data = {"node": name, "status": safe_data["status"]}
                
                # Check if the tool_executor node outputted a BLOCKED message
                if name == "tool_executor_node" and event_type == "on_chain_end":
                    outputs = event.get("data", {}).get("output", {})
                    if isinstance(outputs, dict) and "messages" in outputs:
                        for msg in outputs["messages"]:
                            if "BLOCKED. Identity must be verified" in str(getattr(msg, "content", "")):
                                safe_data["require_otp"] = True

            await websocket.send_json({
                "event": event_type,
                "name": name,
                "data": safe_data
            })
    except WebSocketDisconnect:
        pass
    except Exception as e:
        await websocket.send_json({"error": str(e)})
    finally:
        broker.unsubscribe(ticket_id, q)


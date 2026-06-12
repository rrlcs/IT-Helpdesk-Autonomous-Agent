# IT Helpdesk Autonomous Agent

An AI-powered helpdesk agent that autonomously triages, resolves, and tracks Tier-1 IT support tickets.
Built with **LangGraph** (state machine), **FastAPI** (REST + WebSocket), and **OpenAI GPT-4o**.

---

## What It Does

When a support ticket arrives (e.g., "My VPN keeps dropping" or "I forgot my password"), the agent:

1. **Classifies** the ticket — determines category (network, access, hardware…) and priority (P1–P4)
2. **Checks SLA safety** — if confidence is low or ticket is P1 critical, immediately escalates to a human
3. **Reasons and acts** — uses tools to resolve the issue (search knowledge base, reset password, provision software, check network…)
4. **Enforces guardrails** — sensitive actions like password reset require identity verification (OTP) first
5. **Syncs to Jira** — adds comments and transitions tickets in your real Jira workspace
6. **Logs everything** — every decision, tool call, and timing is written to a local SQLite audit trail
7. **Streams in real time** — all events are streamed over WebSocket so a UI or CLI client can watch the agent think

---

## Architecture

```
POST /tickets/{id}/process
        │
        ▼
  LangGraph StateGraph
  ┌─────────────────────────────────────────────────────┐
  │  START → classify → sla_check ──(low confidence)──► escalate → END
  │                         │
  │                      (normal)
  │                         ▼
  │                      reason ──(needs tools)──► tool_executor
  │                         ▲                           │
  │                         └─────────(loop)────────────┘
  │                         │
  │                      (done)
  │                         ▼
  │                       verify ──(max attempts)──► escalate → END
  │                         │
  │                      (success)
  │                         ▼
  │                       close → END
  └─────────────────────────────────────────────────────┘
        │
        ▼
  SQLite Checkpointer (state survives restarts)

WebSocket /ws/tickets/{id}  →  streams astream_events() in real time
```

### Files

```
statusneo_1/
├── agent.py        # LangGraph graph: state, tools, nodes, routing
├── main.py         # FastAPI: REST routes + WebSocket + event broker
├── database.py     # SQLite: audit log and ticket status tables
├── config.py       # All settings from .env (pydantic-settings)
├── security.py     # PII scrubbing + OTP identity verification
├── index.html      # Single-page UI (served at GET /)
├── tests/
│   └── test_agent.py  # Pytest suite using FakeChatModel (no LLM calls)
├── seed_pinecone.py    # One-time script to upload KB articles to Pinecone
├── visualize.py        # Generates graph.png diagram
└── ws_client.py        # CLI WebSocket client to watch a ticket stream
```

---

## Setup

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- An OpenAI API key

### Install

```bash
# Install dependencies
uv sync

# Install spaCy NLP model (used for PII scrubbing)
uv run python -m spacy download en_core_web_sm
```

### Configure

```bash
cp .env.example .env
```

Then edit `.env` with your keys:

```env
# Required
OPENAI_API_KEY=sk-...

# Optional: Jira integration (if you want real ITSM sync)
JIRA_URL=https://your-domain.atlassian.net
JIRA_EMAIL=you@company.com
JIRA_API=your-jira-api-token

# Optional: Pinecone vector DB (for real KB search; falls back to mock)
PINECONE_API_KEY=...
PINECONE_INDEX_NAME=helpdesk-kb
```

### Start the Server

```bash
uv run uvicorn main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser for the UI.

---

## Testing via CLI

All examples assume the server is running at `localhost:8000`.

### 1. Standard ticket (network issue)

```bash
curl -X POST http://localhost:8000/tickets/TKT-001/process \
  -H 'Content-Type: application/json' \
  -d '{
    "description": "My VPN keeps dropping every 5 minutes.",
    "requester_id": "USR-456",
    
  }'
```

The agent will classify it as a network issue, search the knowledge base for VPN articles, notify the user, and close the ticket.

### 2. Watch the agent stream in real time (separate terminal)

```bash
uv run python ws_client.py TKT-001
```

### 3. Password reset with identity verification

**Step 1** — Submit the ticket:
```bash
curl -X POST http://localhost:8000/tickets/TKT-PASS/process \
  -H 'Content-Type: application/json' \
  -d '{
    "description": "I forgot my password, please reset it.",
    "requester_id": "USR-123",
    
  }'
```

The agent calls `reset_password` → **BLOCKED** (identity not verified). It then escalates and stops.

**Step 2** — Submit the OTP (use `123456` in this demo environment):
```bash
curl -X POST http://localhost:8000/tickets/TKT-PASS/verify-identity \
  -H 'Content-Type: application/json' \
  -d '{"otp": "123456"}'
```

The agent resumes, calls `reset_password` again → **SUCCESS**.

### 4. Software provisioning (approved vs. unapproved)

```bash
# This will succeed — Zoom is in the approved catalog
curl -X POST http://localhost:8000/tickets/TKT-SW1/process \
  -H 'Content-Type: application/json' \
  -d '{"description": "Please install Zoom on my machine.", "requester_id": "USR-789", "priority": "P3"}'

# This will escalate — Napster is not in the approved catalog
curl -X POST http://localhost:8000/tickets/TKT-SW2/process \
  -H 'Content-Type: application/json' \
  -d '{"description": "Please install Napster on my machine.", "requester_id": "USR-789", "priority": "P3"}'
```

### 5. View the audit trail

```bash
curl http://localhost:8000/tickets/TKT-001/audit | python3 -m json.tool
```

### 6. P1 critical ticket (immediate escalation)

```bash
curl -X POST http://localhost:8000/tickets/TKT-P1/process \
  -H 'Content-Type: application/json' \
  -d '{
    "description": "Production database is completely down. All services offline.",
    "requester_id": "USR-OPS",
    "priority": "P1"
  }'
```

The agent detects P1, skips resolution entirely, and immediately escalates.

---

## Running the Tests

```bash
uv run python -m pytest tests/ -v
```

Tests use `FakeChatModel` — no real LLM calls or API keys required. Covers:

- SLA routing logic (low confidence → escalate)
- Password reset guardrail (blocked without identity verification)
- Software catalog enforcement (approved vs. unapproved)
- PII scrubbing (email, IP, phone)
- Graph compilation

---

## Key Guardrails

| Guardrail | How It Works |
|-----------|--------------|
| **Password reset** | `tool_executor` checks `identity_verified` flag before calling `reset_password`. If False, returns BLOCKED message. |
| **Software catalog** | `provision_software` checks the tool arg against `approved_software` from config. |
| **PII scrubbing** | `security.scrub()` strips emails, IPs, phone numbers before they reach the LLM or audit log. |
| **Low confidence** | `sla_check` reads the LLM's confidence score. Below 0.75 → straight to escalate. |
| **P1 SLA** | P1 tickets bypass the resolution loop entirely and escalate immediately. |
| **Max iterations** | After 10 reason→tool loops, the `verify` node forces escalation. |

---

## Identity Verification (OTP) Flow

In production, this would use Okta Push or SMS via Twilio. In this demo:

1. The agent calls `reset_password` — the `tool_executor` node **blocks** it
2. The blocked message goes back to the LLM → LLM escalates and stops
3. You call `POST /tickets/{id}/verify-identity` with OTP `123456`
4. The backend sets `identity_verified = True` in the LangGraph checkpoint and re-runs the agent
5. This time `reset_password` succeeds

The OTP backdoor (`123456`) is for demo purposes only — in prod, `issue_otp()` generates a real random 6-digit code stored in memory with a 5-minute TTL.

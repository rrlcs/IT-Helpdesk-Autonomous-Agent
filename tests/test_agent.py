"""
Test suite for the IT Helpdesk Agent.

Uses FakeChatModel to test graph flow without real LLM calls.
"""
from __future__ import annotations

import asyncio
import pytest
from datetime import datetime, UTC

from langchain_core.messages import AIMessage
from langchain_core.language_models.fake_chat_models import FakeChatModel

from agent import TicketState, build_graph


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
async def init_test_db(tmp_path, monkeypatch):
    """Initialize an in-memory-style SQLite DB for each test."""
    import database as audit_module
    db_path = str(tmp_path / "test.db")
    monkeypatch.setattr(audit_module, "DB_PATH", db_path)
    await audit_module.init_db(db_path)
    yield


def _make_state(
    ticket_id: str = "TEST-001",
    description: str = "I cannot log into my account",
    priority: str = "P3",
    category: str = "unknown",
    identity_verified: bool = False,
) -> TicketState:
    return {
        "ticket_id": ticket_id,
        "priority": priority,
        "category": category,
        "description": description,
        "requester_id": "USR-masked-001",
        "confidence": 0.0,
        "classified_at": "",
        "messages": [],
        "tool_call_log": [],
        "identity_verified": identity_verified,
        "status": "open",
        "resolution_attempts": 0,
        "created_at": datetime.now(UTC).isoformat(),
        "last_updated": datetime.now(UTC).isoformat(),
        "escalation_reason": "",
    }


# ---------------------------------------------------------------------------
# Test: low confidence → escalate immediately
# ---------------------------------------------------------------------------

class TestSLAAndConfidence:
    @pytest.mark.asyncio
    async def test_low_confidence_escalates(self):
        """Confidence below threshold must set escalation_reason."""
        from agent import sla_check_node, route_from_sla

        state = _make_state()
        state["confidence"] = 0.50  # below 0.75 threshold
        state["priority"] = "P3"

        result = await sla_check_node(state)
        assert "escalation_reason" in result
        assert "Low confidence" in result["escalation_reason"]
        # Route function should pick "escalate"
        state.update(result)
        assert route_from_sla(state) == "escalate"

    @pytest.mark.asyncio
    async def test_healthy_ticket_proceeds_to_reason(self):
        """Normal ticket should route to reason node."""
        from agent import sla_check_node, route_from_sla

        state = _make_state()
        state["confidence"] = 0.90
        state["priority"] = "P3"
        state["escalation_reason"] = ""

        result = await sla_check_node(state)
        state.update(result)
        assert route_from_sla(state) == "reason"


# ---------------------------------------------------------------------------
# Test: guardrail — password reset without identity verification
# ---------------------------------------------------------------------------

class TestGuardrails:
    @pytest.mark.asyncio
    async def test_password_reset_blocked_without_verification(self):
        """reset_password must be blocked when identity_verified=False."""
        from agent import tool_executor_node

        state = _make_state(identity_verified=False)

        ai_msg = AIMessage(
            content="",
            tool_calls=[{
                "id": "call_123",
                "name": "reset_password",
                "args": {"user_id": "USR-masked-001"},
            }],
        )
        state["messages"] = [ai_msg]

        result = await tool_executor_node(state)
        assert "messages" in result
        blocked_msg = result["messages"][0]
        assert "BLOCKED" in blocked_msg.content

    @pytest.mark.asyncio
    async def test_unapproved_software_returns_error(self):
        from agent import provision_software
        result = await provision_software.ainvoke({
            "user_id": "USR-001",
            "software_name": "napster",  # not in approved catalog
        })
        assert result["success"] is False
        assert "NOT in approved catalog" in result["error"]

    @pytest.mark.asyncio
    async def test_approved_software_succeeds(self):
        """provision_software for approved software must succeed."""
        from agent import provision_software

        result = await provision_software.ainvoke({
            "user_id": "USR-001",
            "software_name": "zoom",  # in approved catalog
        })
        assert result["success"] is True


# ---------------------------------------------------------------------------
# Test: PII scrubbing
# ---------------------------------------------------------------------------

class TestPIIScrubbing:
    def test_email_scrubbed(self):
        from security import scrub
        assert "[EMAIL]" in scrub("Please contact john.doe@company.com for help.")

    def test_ip_scrubbed(self):
        from security import scrub
        assert "[IP_ADDR]" in scrub("Cannot reach host at 192.168.1.100")

    def test_phone_scrubbed(self):
        from security import scrub
        result = scrub("Call me at +1-555-867-5309")
        assert "+1-555-867-5309" not in result

    def test_dict_pii_keys_redacted(self):
        from security import scrub_dict
        result = scrub_dict({"email": "user@corp.com", "name": "laptop issue"})
        assert result["email"] == "[REDACTED]"
        assert "laptop issue" in result["name"]


# ---------------------------------------------------------------------------
# Test: Full graph with FakeChatModel (no real LLM)
# ---------------------------------------------------------------------------

class TestGraphFlow:
    @pytest.mark.asyncio
    async def test_graph_compiles(self):
        """Graph should compile without errors using FakeChatModel."""
        fake_llm = FakeChatModel()
        graph = build_graph(llm=fake_llm)
        assert graph is not None

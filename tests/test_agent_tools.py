"""The two-step confirm guard and the recipient grounding check in the agent's tools. No LLM involved."""
from types import SimpleNamespace

import pytest

import agent
import db
import memory

STAFF = "staff-1"


@pytest.fixture(autouse=True)
def fresh_state(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()
    memory.init_memory()
    use_conversation(STAFF)
    say("Notify Gulf Coast Polymers about TILX 284512 and TILX 284530")


def use_conversation(staff, conversation_id=None):
    """Make the tools act in a conversation, as chat() does for a request."""
    cid = conversation_id or memory.start_conversation(staff)
    agent.CURRENT = agent.Context(staff, cid, memory.next_turn(cid), SimpleNamespace(messages=[]))
    return cid


def next_turn():
    """The staff member sends another message."""
    agent.CURRENT.turn = memory.next_turn(agent.CURRENT.conversation_id)
    agent.CURRENT.looked_up = set()


def say(text, role="user"):
    agent.CURRENT.agent.messages.append({"role": role, "content": [{"text": text}]})


def nothing_pending():
    with db.connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM pending_actions").fetchone()[0] == 0


def sent_count():
    with db.connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM notices").fetchone()[0]


def test_prepare_sends_nothing():
    n = agent.prepare_customer_notice("TILX 284512, TILX 284530")
    assert n["to"] == "logistics@gulfcoastpolymers.example" and "NOT SENT" in n["status"]
    assert sent_count() == 0


def test_send_in_same_turn_is_refused():
    n = agent.prepare_customer_notice("TILX 284512")
    assert "not confirmed yet" in agent.send_customer_notice(n["notice_id"])["error"]
    assert sent_count() == 0


def test_send_in_next_turn_sends_once():
    n = agent.prepare_customer_notice("TILX 284512 and TILX 284530")
    next_turn()
    sent = agent.send_customer_notice(n["notice_id"].lower())
    assert sent["status"] == "sent" and sent["notice_id"].startswith("NT-")
    assert "Nothing is waiting" in agent.send_customer_notice(n["notice_id"])["error"]
    assert sent_count() == 1


def test_invented_recipient_is_refused():
    r = agent.prepare_customer_notice("TILX 284512", send_to="customer@example.com")
    assert "never gave that email" in r["error"]


def test_recipient_the_user_typed_is_accepted():
    say("Send it to ops.team@gulfcoastpolymers.example instead")
    r = agent.prepare_customer_notice("TILX 284512", send_to="ops.team@gulfcoastpolymers.example")
    assert r["to"] == "ops.team@gulfcoastpolymers.example"


def test_case_needs_confirmation_in_later_turn():
    c = agent.prepare_case("GATX 118205", "Car bad-ordered at Argentine Yard; customer plant needs it.")
    assert c["priority"] == "high" and "customer_id" not in c
    assert "not confirmed yet" in agent.open_case(c["case_id"])["error"]
    next_turn()
    opened = agent.open_case(c["case_id"])
    assert opened["status"] == "open" and opened["case_id"].startswith("CS-")


def test_errors_come_back_as_messages():
    assert "No shipment" in agent.find_shipment("ABCX 1")["error"]
    assert "No customer" in agent.list_customer_cars("Acme")["error"]
    assert "Nothing is waiting" in agent.open_case("C99")["error"]


def test_drafts_are_shown_word_for_word_by_code_not_by_the_model():
    n = agent.prepare_customer_notice("TILX 284512")
    assert "Do not repeat it" in n["body"]
    shown = agent.CURRENT.drafts[-1]
    assert shown.startswith("Draft notice, not sent yet\nTo: logistics@gulfcoastpolymers.example")
    assert "Hello Maria Lopez" in shown and shown.endswith("Railroad Customer Support")
    agent.prepare_case("GATX 118205", "Car bad-ordered at Argentine Yard; customer plant needs it.")
    assert "Priority: high" in agent.CURRENT.drafts[-1]


def test_chat_puts_the_exact_draft_under_the_reply(monkeypatch):
    from test_memory import ScriptedModel

    class DraftingModel(ScriptedModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            if messages[-1]["content"][0].get("text"):  # the user's message: call the tool
                yield {"messageStart": {"role": "assistant"}}
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t1", "name": "prepare_customer_notice"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"cars": "TILX 284512"}'}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
            else:
                async for e in super().stream(messages):
                    yield e

    monkeypatch.setattr(agent, "MODEL", DraftingModel("I drafted a notice to Gulf Coast Polymers. Shall I send it?"))
    r = agent.chat(STAFF, None, "Notify the customer about TILX 284512")
    assert r["result"].startswith("I drafted a notice") and "Draft notice, not sent yet" in r["result"]
    opened = agent.invoke({"action": "open", "staff_id": STAFF, "conversation_id": r["conversation_id"]})
    assert "Hello Maria Lopez" in opened["messages"][1]["text"]  # kept for when the conversation is reopened


def test_model_is_reminded_once_to_use_the_tool(monkeypatch):
    from test_memory import ScriptedModel

    class ForgetfulModel(ScriptedModel):
        """Writes its own notice first; calls the tool only after the reminder."""
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            self.seen.append(list(messages))
            last = messages[-1]["content"][0].get("text", "")
            if last.startswith("(Reminder"):
                yield {"messageStart": {"role": "assistant"}}
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "t1", "name": "prepare_customer_notice"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": '{"cars": "TILX 284512"}'}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
                return
            text = "Drafted it. Shall I send it?" if not last else "Dear customer, your car is late."
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockDelta": {"delta": {"text": text}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}

    monkeypatch.setattr(agent, "MODEL", ForgetfulModel())
    r = agent.chat(STAFF, None, "Notify the customer about TILX 284512")
    assert any(t.startswith("REMINDER") for t in r["trace"])
    assert "Draft notice, not sent yet" in r["result"] and "Dear customer" not in r["result"]
    reminder = [m for m in agent.MODEL.seen[-1] if m["role"] == "user" and "Reminder" in m["content"][0].get("text", "")]
    assert 'cars="TILX 284512"' in reminder[0]["content"][0]["text"]


def test_no_reminder_when_the_tool_was_used_or_not_needed():
    called = ["TOOL call -> prepare_customer_notice({'cars': 'TILX 284512'})"]
    assert agent.missing_tool("Notify the customer about TILX 284512", called) is None
    assert agent.missing_tool("Where is TILX 284512?", []) is None
    assert agent.missing_tool("Open a case for GATX 118205", [])[0] == "prepare_case"
    assert agent.missing_tool("Please remember me, Dana Whitfield", [])[0] == "remember_my_details"


def test_customer_car_lines_are_shown_by_code():
    r = agent.list_customer_cars("Gulf Coast Polymers")
    assert "Do not list them" in r["shown_to_user"]
    shown = agent.CURRENT.drafts[-1]
    assert shown.startswith("Gulf Coast Polymers: 4 of 4 cars in transit are late\n- GATX 118205")
    assert all(f"- {line}" in shown for line in r["cars"])

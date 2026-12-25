"""Short-term memory: per-staff conversations, restarts, expiry, history, deletion and retention. No LLM needed."""
from datetime import datetime, timedelta, timezone

import pytest
from strands import Agent
from strands.models import Model
from strands.session.repository_session_manager import RepositorySessionManager

import agent
import db
import memory
from test_agent_tools import STAFF, fresh_state, next_turn, nothing_pending, say, use_conversation  # noqa: F401


class ScriptedModel(Model):
    """Stands in for the LLM: answers every message with fixed text, so chat() runs end to end offline."""

    def __init__(self, reply="Happy to help."):
        self.reply, self.seen = reply, []

    def update_config(self, **kwargs):
        pass

    def get_config(self):
        return {}

    async def structured_output(self, *args, **kwargs):
        raise NotImplementedError

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.seen.append(list(messages))
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockDelta": {"delta": {"text": self.reply}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


@pytest.fixture
def scripted(monkeypatch):
    model = ScriptedModel()
    monkeypatch.setattr(agent, "MODEL", model)
    return model


def notice():
    return agent.prepare_customer_notice("TILX 284512")


def sent_count():
    with db.connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM notices").fetchone()[0]


# ---------- Storage of what the model sees ----------

def test_session_repository_restores_messages_into_a_new_agent():
    repo, cid = memory.SQLiteSessionRepository(), "conv-1"
    first = Agent(model=ScriptedModel(), agent_id="a", session_manager=RepositorySessionManager(
        session_id=cid, session_repository=repo))
    for m in [{"role": "user", "content": [{"text": "hi"}]}, {"role": "assistant", "content": [{"text": "hello"}]}]:
        first.messages.append(m)
        first._session_manager.append_message(m, first)
    restored = Agent(model=ScriptedModel(), agent_id="a", session_manager=RepositorySessionManager(
        session_id=cid, session_repository=repo))
    assert [m["content"][0]["text"] for m in restored.messages] == ["hi", "hello"]


# ---------- Private conversations ----------

def test_draft_cannot_be_sent_from_another_staff_members_conversation():
    n = notice()
    use_conversation("staff-2")
    next_turn()
    assert "Nothing is waiting" in agent.send_customer_notice(n["notice_id"])["error"]
    assert sent_count() == 0


def test_draft_cannot_be_sent_from_a_new_conversation_of_the_same_staff_member():
    n = notice()
    use_conversation(STAFF)
    next_turn()
    assert "Nothing is waiting" in agent.send_customer_notice(n["notice_id"])["error"]


def test_draft_ids_are_numbered_per_conversation():
    assert notice()["notice_id"] == "N1"
    assert agent.prepare_case("GATX 118205", "Car bad-ordered; customer plant needs it.")["case_id"] == "C2"


def test_chat_keeps_conversations_apart(scripted):
    a = agent.chat("staff-a", None, "Where is TILX 284512?")
    b = agent.chat("staff-b", None, "Where is GATX 118205?")
    agent.chat("staff-b", b["conversation_id"], "and why is it late?")
    texts = [c["content"][0]["text"] for c in scripted.seen[-1] if c["role"] == "user"]
    assert texts == ["Where is GATX 118205?", "and why is it late?"]
    assert a["conversation_id"] != b["conversation_id"]


def test_chat_refuses_someone_elses_conversation(scripted):
    a = agent.chat("staff-a", None, "hello")
    assert agent.chat("staff-b", a["conversation_id"], "hi")["error"] == "Conversation not found."


# ---------- Survives restarts ----------

def test_chat_history_survives_a_restart(scripted):
    first = agent.chat(STAFF, None, "Where is TILX 284512?")
    # A restart: nothing is kept in memory except the database. chat() builds a new agent from storage.
    agent.chat(STAFF, first["conversation_id"], "Why is it late?")
    texts = [c["content"][0]["text"] for c in scripted.seen[-1]]
    assert texts == ["Where is TILX 284512?", "Happy to help.", "Why is it late?"]


def test_pending_draft_survives_a_restart():
    n = notice()
    use_conversation(STAFF, agent.CURRENT.conversation_id)  # new process, same conversation, next message
    assert agent.send_customer_notice(n["notice_id"])["status"] == "sent"
    assert sent_count() == 1 and nothing_pending()


def test_pending_draft_survives_a_reload_of_the_sample_data():
    n = notice()
    db.init_db(reset=True)  # what every agent start does
    memory.init_memory()
    next_turn()
    assert agent.send_customer_notice(n["notice_id"])["status"] == "sent"


def test_expired_draft_is_refused(monkeypatch):
    monkeypatch.setattr(memory, "DRAFT_MINUTES", -1)
    n = notice()
    next_turn()
    assert "expired" in agent.send_customer_notice(n["notice_id"])["error"]
    assert sent_count() == 0 and nothing_pending()


# ---------- List and reopen ----------

def test_list_is_newest_first_and_hides_empty_conversations(scripted):
    old = agent.chat(STAFF, None, "first question")
    new = agent.chat(STAFF, None, "second question")
    memory.start_conversation(STAFF)  # opened, nothing sent
    listed = agent.invoke({"action": "list", "staff_id": STAFF})["conversations"]
    assert [c["id"] for c in listed] == [new["conversation_id"], old["conversation_id"]]
    assert listed[0]["title"] == "second question"
    assert agent.invoke({"action": "list", "staff_id": "staff-2"})["conversations"] == []


def test_open_returns_messages_with_traces(scripted):
    c = agent.chat(STAFF, None, "hello")
    opened = agent.invoke({"action": "open", "staff_id": STAFF, "conversation_id": c["conversation_id"]})
    assert [(m["role"], m["text"]) for m in opened["messages"]] == [("user", "hello"), ("assistant", "Happy to help.")]
    assert opened["messages"][1]["trace"] and opened["title"] == "hello"


def test_open_refuses_someone_elses_conversation(scripted):
    c = agent.chat(STAFF, None, "hello")
    found = agent.invoke({"action": "open", "staff_id": "staff-2", "conversation_id": c["conversation_id"]})
    assert found == {"error": "Conversation not found."}


def test_long_titles_are_cut_at_a_word():
    title = memory.make_title("Which of the Gulf Coast Polymers cars headed to Houston are delayed by the flooding?")
    assert len(title) <= memory.TITLE_LENGTH + 3 and title.endswith("...") and " " in title


# ---------- Delete, and retention ----------

def test_delete_removes_everything_but_keeps_sent_notices(scripted):
    cid = agent.CURRENT.conversation_id
    n = notice()
    next_turn()
    agent.send_customer_notice(n["notice_id"])
    notice()  # a second draft, still waiting
    memory.add_message(cid, "user", "Notify the customer")
    assert agent.invoke({"action": "delete", "staff_id": "staff-2", "conversation_id": cid})["error"]
    assert agent.invoke({"action": "delete", "staff_id": STAFF, "conversation_id": cid}) == {"deleted": True}
    assert memory.get_conversation(STAFF, cid) is None and memory.get_messages(cid) == [] and nothing_pending()
    assert sent_count() == 1


def test_conversations_older_than_retention_are_deleted(scripted):
    c = agent.chat(STAFF, None, "hello")
    old = (datetime.now(timezone.utc) - timedelta(days=memory.RETENTION_DAYS + 1)).isoformat()
    with db.connect() as conn:
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (old, c["conversation_id"]))
    assert agent.invoke({"action": "list", "staff_id": STAFF})["conversations"] == []
    assert memory.get_messages(c["conversation_id"]) == []


def test_reset_and_unknown_actions():
    assert agent.invoke({"reset": True})["result"] == "New conversation started."
    assert "Unknown action" in agent.invoke({"action": "nope"})["error"]


def test_empty_model_answer_gets_a_fallback_and_is_not_kept_in_the_history(scripted):
    scripted.reply = ""
    r = agent.chat(STAFF, None, "Yes, send it")
    assert r["result"] == agent.FALLBACK_REPLY and any("EMPTY" in t for t in r["trace"])
    scripted.reply = "Sent."
    agent.chat(STAFF, r["conversation_id"], "Yes, send the notice")
    history = [(m["role"], m["content"][0].get("text")) for m in scripted.seen[-1]]
    assert history == [("user", "Yes, send it"), ("assistant", agent.FALLBACK_REPLY),
                       ("user", "Yes, send the notice")]


def test_local_model_does_not_see_narration_next_to_earlier_tool_calls(scripted):
    r = agent.chat(STAFF, None, "hello")
    mixed = {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "find_shipment", "input": {}}},
                                              {"text": "Let me look that up."}]}
    result = {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "status": "success", "content": [{"text": "{}"}]}}]}
    for i, m in enumerate([mixed, result], start=2):
        memory.SQLiteSessionRepository().create_message(
            r["conversation_id"], agent.AGENT_ID, memory.SessionMessage.from_message(m, i))
    agent.chat(STAFF, r["conversation_id"], "and now?")
    seen = scripted.seen[-1][2]
    assert seen["role"] == "assistant" and all("text" not in c for c in seen["content"])


def test_model_failure_is_reported_and_the_conversation_continues(scripted):
    working = scripted.stream

    async def broken(*args, **kwargs):
        raise ConnectionError("server closed the connection")
        yield  # pragma: no cover

    scripted.stream = broken
    r = agent.chat(STAFF, None, "Where is TILX 284512 now?")
    assert r["result"] == agent.FAILED_REPLY and any("MODEL FAILED" in t for t in r["trace"])
    scripted.stream = working
    agent.chat(STAFF, r["conversation_id"], "Where is TILX 284512 now?")
    history = [(m["role"], m["content"][0].get("text")) for m in scripted.seen[-1]]
    assert history[-3:] == [("user", "Where is TILX 284512 now?"), ("assistant", agent.FAILED_REPLY),
                            ("user", "Where is TILX 284512 now?")]

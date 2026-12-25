"""Railroad shipment exception agent on AgentCore.

Answers "Where is my car, why is it late, and when will it arrive?", and can notify the customer and open a
case, each only after the user confirms. Each staff member has private conversations that survive a restart
(short-term memory), and can let the agent remember their name and email for signing notices; their usual
customer is worked out from their own lookups (long-term memory). See memory.py.

LLM_PROVIDER=ollama (default) -> local model via Ollama, no AWS needed
LLM_PROVIDER=bedrock          -> Amazon Bedrock, needs AWS credentials
"""
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from bedrock_agentcore.runtime import BedrockAgentCoreApp
from strands import Agent, tool
from strands.hooks import (
    AfterModelCallEvent, AfterToolCallEvent, BeforeModelCallEvent, BeforeToolCallEvent, HookProvider,
)
from strands.session.repository_session_manager import RepositorySessionManager

import db
import memory

app = BedrockAgentCoreApp()
# Reload the sample data at every start so planned times and alerts are relative to now.
# Conversations and long-term memory are kept: they live in their own tables.
db.init_db(reset=os.getenv("RAIL_RESET_DATA", "1") == "1")
memory.init_memory()


@dataclass
class Context:
    """The conversation the agent is answering right now. Tools read it; set by chat() for each request."""
    staff_id: str
    conversation_id: str
    turn: int          # increases with every staff message in this conversation
    agent: Any         # the Strands agent (anything with .messages)
    looked_up: set = field(default_factory=set)  # customers already counted in this message
    drafts: list = field(default_factory=list)   # exact text from code (drafts, car lists), shown under the reply


CURRENT: Context | None = None
_LOCK = threading.Lock()  # one chat request at a time, because tools read CURRENT


def _safe(fn, *args):
    try:
        return fn(*args)
    except db.RailError as e:
        return {"error": str(e)}


def _note_lookup(customer: str) -> None:
    """Count a lookup of one of this customer's cars, at most once per message. The usual customer comes from these."""
    if customer not in CURRENT.looked_up:
        CURRENT.looked_up.add(customer)
        memory.record_lookup(CURRENT.staff_id, customer)


def _lookup(fn, car_or_waybill: str) -> dict:
    result = _safe(fn, car_or_waybill)
    if "error" not in result:
        _note_lookup(db.customer_of(car_or_waybill))
    return result


# ---------- Read-only tools ----------

@tool
def find_shipment(car_or_waybill: str) -> dict:
    """Find a shipment by car number or waybill: customer, commodity, origin, destination, status,
    where the car was last seen, and which train it is on.

    Args:
        car_or_waybill: A car number such as "TILX 284512" or a waybill number such as "WB-770101".
    """
    return _lookup(db.find_shipment, car_or_waybill)


@tool
def get_car_events(car_or_waybill: str) -> dict:
    """Movement history of a car: every arrival, departure, hold and set-out, oldest first.

    Args:
        car_or_waybill: A car number such as "TILX 284512" or a waybill number.
    """
    return _lookup(db.car_events, car_or_waybill)


@tool
def estimate_eta(car_or_waybill: str) -> dict:
    """Planned and revised arrival time of a car, how late it is, and every reason for the delay
    (train delays, service alerts on its route, car holds). Use this for any question about when or why.

    Args:
        car_or_waybill: A car number such as "TILX 284512" or a waybill number.
    """
    return _lookup(db.estimate_eta, car_or_waybill)


@tool
def get_service_alerts(subdivision: str = "") -> list | dict:
    """Current service alerts (flooding, maintenance, outages) on the network.

    Args:
        subdivision: Optional subdivision name, e.g. "Red Rock Sub". Leave empty for all alerts.
    """
    return db.service_alerts(subdivision) or {"result": "No active service alerts match."}


_USUAL = re.compile(r"\b(usual|my customer|my account)\b", re.I)


@tool
def list_customer_cars(customer: str) -> dict:
    """All cars of a customer that are not delivered yet, each with planned and revised arrival and delay.
    Use this to find which of a customer's cars are affected by a delay.

    Args:
        customer: The customer name, e.g. "Gulf Coast Polymers", or "my usual customer" if the user says so.
    """
    if _USUAL.search(customer):
        usual = memory.habits(CURRENT.staff_id)
        if not usual:
            return {"error": "There is no usual customer for this user yet. Ask which customer they mean."}
        customer = usual["usual_customer"]
    result = _safe(db.customer_cars, customer)
    if "error" in result:
        return result
    _note_lookup(result["customer"])
    # The car lines are shown to the user by code, under the reply: small models garble times when they copy them.
    block = f"{result['customer']}: {result['cars_late']} of {result['cars_in_transit']} cars in transit are late"
    CURRENT.drafts.append(block + "".join(f"\n- {line}" for line in result["cars"]))
    return {**result, "shown_to_user": "The system shows these car lines to the user below your reply. "
                                       "Do not list them; say how many are late and offer to help."}


# ---------- Actions: two steps, the second only in a later user message ----------
# The first step returns exactly what will happen; the second only works in a LATER user message.
# So the user always sees the notice or case and confirms before anything is sent or opened.
# This rule is enforced here in code, not just in the prompt. Drafts are stored per conversation
# (memory.pending_actions), so they survive a restart, and expire after DRAFT_MINUTES.

def _pending_from_earlier_turn(key: str) -> tuple[dict | None, str | None]:
    waiting = memory.get_pending(CURRENT.conversation_id, key)
    if not waiting:
        return None, "Nothing is waiting for confirmation under that id. Start again from the first step."
    if waiting["expired"]:
        memory.remove_pending(CURRENT.conversation_id, key)
        return None, (f"That draft expired after {memory.DRAFT_MINUTES} minutes without confirmation. "
                      "Prepare it again and show the user the new draft.")
    if waiting["turn"] == CURRENT.turn:
        return None, ("The user has not confirmed yet. Show them the draft and ask them to confirm. "
                      "Confirmation is only accepted in their next message.")
    return waiting["details"], None


def _user_text() -> str:
    """Everything the user typed, lowercased. Tool results and the agent's words are excluded."""
    return " ".join(c["text"] for m in CURRENT.agent.messages if m["role"] == "user"
                    for c in m["content"] if "text" in c).lower()


def check_grounded_recipient(send_to: str) -> None:
    """A different recipient than the customer's contact on file must be one the user typed.
    Small models invent addresses such as customer@example.com."""
    if send_to.strip() and send_to.strip().lower() not in _user_text():
        raise db.RailError(
            "The user never gave that email address. Leave send_to empty to use the customer's contact on file, "
            "or ask the user for the address. Never make up an address.")


def _split_cars(cars: str) -> list[str]:
    return [c.strip() for c in re.split(r"[,;\n]| and ", cars) if c.strip()]


@tool
def prepare_customer_notice(cars: str, send_to: str = "") -> dict:
    """Step 1 of notifying a customer: write a delay notice for one or more of their cars. Nothing is sent yet.
    The notice text, times and reasons are written by the system from the data.
    Show the draft to the user and ask them to confirm. Then call send_customer_notice in the next turn.

    Args:
        cars: Car numbers, comma separated, e.g. "TILX 284512, TILX 284530". All must belong to one customer.
        send_to: Leave empty to use the customer's contact on file. Only set it if the user typed an address.
    """
    try:
        check_grounded_recipient(send_to)
        notice = db.build_notice(_split_cars(cars), send_to, signed_by=memory.get_profile(CURRENT.staff_id))
    except db.RailError as e:
        return {"error": str(e)}
    _note_lookup(notice["customer"])
    notice_id = f"N{memory.next_draft_number(CURRENT.conversation_id)}"
    memory.add_pending(CURRENT.conversation_id, notice_id, CURRENT.turn, notice)
    # The exact text is shown to the user by the system, under the reply, so the model cannot reword it.
    CURRENT.drafts.append(f"Draft notice, not sent yet\nTo: {notice['to']}\nSubject: {notice['subject']}\n\n"
                          f"{notice['body']}")
    return {"notice_id": notice_id, "to": notice["to"], "subject": notice["subject"],
            "body": "Shown to the user in full by the system, below your reply. Do not repeat it.",
            "status": "NOT SENT YET - ask the user to confirm"}


@tool
def send_customer_notice(notice_id: str) -> dict:
    """Step 2: send a notice prepared by prepare_customer_notice. Only call this after the user said yes.

    Args:
        notice_id: The notice_id returned by prepare_customer_notice, e.g. "N1".
    """
    key = notice_id.strip().upper()
    notice, problem = _pending_from_earlier_turn(key)
    if problem:
        return {"error": problem}
    memory.remove_pending(CURRENT.conversation_id, key)
    return db.save_notice(notice)


@tool
def prepare_case(car_or_waybill: str, issue: str) -> dict:
    """Step 1 of opening a customer service case for a car. Nothing is opened yet.
    Priority is set by the system from the delay. Show the case to the user and ask them to confirm.
    Then call open_case in the next turn.

    Args:
        car_or_waybill: The car number or waybill the case is about.
        issue: One or two sentences describing the problem, using only facts from the tools.
    """
    try:
        case = db.build_case(car_or_waybill, issue)
    except db.RailError as e:
        return {"error": str(e)}
    _note_lookup(case["customer"])
    case_id = f"C{memory.next_draft_number(CURRENT.conversation_id)}"
    memory.add_pending(CURRENT.conversation_id, case_id, CURRENT.turn, case)
    CURRENT.drafts.append(f"Draft case, not opened yet\nCar: {case['car']} ({case['waybill']}), {case['customer']}\n"
                          f"Delay: {case['delay']}\nPriority: {case['priority']}\nIssue: {case['issue']}")
    return {"case_id": case_id, **{k: v for k, v in case.items() if k != "customer_id"},
            "status": "NOT OPENED YET - ask the user to confirm"}


@tool
def open_case(case_id: str) -> dict:
    """Step 2: open a case prepared by prepare_case. Only call this after the user said yes.

    Args:
        case_id: The case_id returned by prepare_case, e.g. "C2".
    """
    key = case_id.strip().upper()
    case, problem = _pending_from_earlier_turn(key)
    if problem:
        return {"error": problem}
    try:
        opened = db.save_case(case)
    except db.RailError as e:
        return {"error": str(e)}
    memory.remove_pending(CURRENT.conversation_id, key)
    return opened


# ---------- Long-term memory tools: saved only when the user asks; erasing takes two steps ----------

@tool
def remember_my_details(name: str, email: str) -> dict:
    """Remember the user's own name and email for future conversations, to sign their customer notices.
    Only call this when the user asks you to remember them; their request is their permission.

    Args:
        name: The user's full name, exactly as they typed it.
        email: The user's email address, exactly as they typed it.
    """
    # Saved only from what the user typed, so the model cannot remember an invented or misheard detail.
    user = _user_text()
    if "@" not in email or email.strip().lower() not in user or not name.strip() \
            or not all(w in user for w in name.lower().split()):
        return {"error": "Only details the user typed can be remembered. Ask the user for their name and email."}
    saved = memory.save_profile(CURRENT.staff_id, name, email)
    return {**saved, "used_for": "signing your customer notices", "status": "remembered",
            "note": "Tell the user they can say 'forget me' at any time."}


@tool
def what_do_you_remember() -> dict:
    """Show exactly what is remembered about the user: saved name and email, and their usual customer."""
    profile, usual = memory.get_profile(CURRENT.staff_id), memory.habits(CURRENT.staff_id)
    if not profile and not usual:
        return {"result": "Nothing is remembered about this user."}
    return {"saved_details": profile or "none",
            "usual_customer": usual or f"not enough lookups yet (needs {memory.USUAL_AFTER} of one customer)"}


@tool
def request_forget_me() -> dict:
    """Step 1 of erasing everything remembered about the user. Nothing is erased yet. Ask them to confirm."""
    remembered = what_do_you_remember()
    if "result" in remembered:
        return remembered
    memory.add_pending(CURRENT.conversation_id, "forget", CURRENT.turn, {})
    return {"will_erase": remembered, "note": "Notices sent and cases opened are kept.",
            "status": "NOT ERASED YET - ask the user to confirm"}


@tool
def confirm_forget_me() -> dict:
    """Step 2 of erasing everything remembered about the user. Only call this after the user agreed."""
    _, problem = _pending_from_earlier_turn("forget")
    if problem:
        return {"error": problem}
    memory.remove_pending(CURRENT.conversation_id, "forget")
    memory.forget_staff(CURRENT.staff_id)
    return {"status": "erased", "note": "Saved details and usual customer are erased. Notices and cases are kept."}


TOOLS = [find_shipment, get_car_events, estimate_eta, get_service_alerts, list_customer_cars,
         prepare_customer_notice, send_customer_notice, prepare_case, open_case,
         remember_my_details, what_do_you_remember, request_forget_me, confirm_forget_me]


def system_prompt(staff_id: str = "") -> str:
    now = datetime.now()
    remembered = memory.about_staff(staff_id) if staff_id else ""
    return f"""You are the shipment exceptions assistant for a freight railroad's customer support team.
You help support staff find where a customer's railcar is, explain why it is late, give the revised arrival
time, find other affected cars, notify the customer and open a case.

It is now {db.fmt_dt(now)}, {now.year}. All dates in tool results are in {now.year} unless they say otherwise;
never write a year yourself.

{db.catalog()}

What you remember about this staff member (saved with their permission, or from their own lookups):
{remembered or "- Nothing yet."}

Rules:
- Use the tools for all shipment, train, alert and arrival information. Never invent car numbers, trains,
  times, delays, reasons, email addresses or case numbers.
- For "where" questions call find_shipment. For "when" or "why" questions call estimate_eta.
  For "what else is affected" call list_customer_cars. For alerts call get_service_alerts.
- After list_customer_cars, do not list the cars: the system shows them. Say how many are late.
- Show car lines, locations, times, delays and reasons exactly as the tools return them. Copy them; never
  reword, combine or calculate them yourself.
- Notifying a customer: when the user asks, call prepare_customer_notice right away (it sends nothing).
  Tell the user the recipient and subject, and ask "Shall I send it?". The system shows the full text.
  Only after the user says yes, call send_customer_notice.
- Opening a case: when the user asks, call prepare_case right away (it opens nothing). Show the case and
  priority, and ask "Shall I open it?".
  Only after the user says yes, call open_case and give the case id.
- To confirm, the user only needs to say yes. Never ask the user for a notice id or case id.
- If the user says "my usual customer" or "my customer", call list_customer_cars with "my usual customer".
- If the user asks you to remember their name and email, call remember_my_details. Never say you remembered
  anything unless that tool returned "remembered". Notices are then signed with their name.
- If the user asks what you remember, call what_do_you_remember. To forget them, call request_forget_me,
  show what will be erased and ask them to confirm; after they say yes, call confirm_forget_me.
- If a tool returns an error, explain it plainly and say what you need.
- For questions unrelated to rail shipments, say briefly that you can only help with shipment questions.
- Keep answers short and clear. Use a short list or table when showing several cars."""


def build_model():
    if os.getenv("LLM_PROVIDER", "ollama") == "bedrock":
        from strands.models import BedrockModel
        return BedrockModel(model_id=os.getenv("BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"))
    from strands.models.ollama import OllamaModel
    return OllamaModel(
        host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        model_id=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"),
        temperature=0.1,                 # steadier tool use
        options={"num_ctx": 16384},      # Ollama defaults to 4096 tokens, which drops the system prompt mid-chat
    )


# ---------- Tracing: records each step of the agent loop ----------

class Tracer(HookProvider):
    """Records each step of the agent loop: model calls and tool calls."""

    def __init__(self):
        self.steps = []

    def log(self, line):
        self.steps.append(line)
        print("[trace]", line, flush=True)

    def register_hooks(self, registry, **kwargs):
        registry.add_callback(BeforeModelCallEvent, lambda e: self.log("LLM call ->"))
        registry.add_callback(AfterModelCallEvent, self.after_model)
        registry.add_callback(BeforeToolCallEvent, self.before_tool)
        registry.add_callback(AfterToolCallEvent, self.after_tool)

    def after_model(self, e):
        if e.stop_response:
            text = " ".join(c["text"] for c in e.stop_response.message["content"] if "text" in c)
            self.log(f"LLM done  <- stop_reason={e.stop_response.stop_reason} text={text[:80]!r}")
        else:
            self.log(f"LLM error <- {e.exception}")

    def before_tool(self, e):
        found = "" if e.selected_tool else "  (UNKNOWN TOOL)"
        self.log(f"TOOL call -> {e.tool_use['name']}({e.tool_use['input']}){found}")

    def after_tool(self, e):
        out = " ".join(c.get("text", "") for c in e.result.get("content", []))
        self.log(f"TOOL done <- {e.tool_use['name']} status={e.result.get('status')} result={out[:160]!r}")


MODEL = build_model()
FALLBACK_REPLY = "Sorry, I didn't catch that. Could you say it again in a few more words?"
FAILED_REPLY = "Sorry, the connection to the language model failed partway through. Please send that again."
SESSIONS = memory.SQLiteSessionRepository()
AGENT_ID = "exceptions"


# Requests that must go through a tool. A small model sometimes answers them in its own words instead
# (for example writing its own version of a notice), so it is reminded once to use the tool.
MUST_USE_TOOL = [
    (re.compile(r"\bnotify\b", re.I), "prepare_customer_notice",
     "draft the notice; do not write any notice text yourself"),
    (re.compile(r"\bopen (a )?case\b", re.I), "prepare_case", "draft the case"),
    (re.compile(r"\bremember (me|my)\b", re.I), "remember_my_details", "save the details the user typed"),
]


_CAR_IN_TEXT = re.compile(r"\b[A-Z]{2,4} ?\d{3,6}\b")


def missing_tool(prompt: str, steps: list[str]) -> tuple[str, str] | None:
    """(tool, what it does) if the user asked for something that needs a tool the model did not call."""
    for pattern, tool_name, purpose in MUST_USE_TOOL:
        if pattern.search(prompt) and not any(s.startswith(f"TOOL call -> {tool_name}(") for s in steps):
            return tool_name, purpose
    return None


def hide_narration_next_to_tool_calls(messages: list) -> None:
    """For local models: drop the text from earlier assistant messages that also call a tool.
    qwen2.5 through Ollama answers with nothing when the history holds such mixed messages (found in the
    Parks project's memory demos). Only the model's view of earlier turns changes; storage and the chat do not."""
    for m in messages:
        if m["role"] == "assistant" and any("toolUse" in c for c in m["content"]):
            m["content"] = [c for c in m["content"] if "text" not in c]


def chat(staff_id: str, conversation_id: str | None, prompt: str) -> dict:
    """Answer one message in a staff member's conversation. The conversation is loaded from and saved to storage."""
    global CURRENT
    if conversation_id and not memory.get_conversation(staff_id, conversation_id):
        return {"error": "Conversation not found."}
    conversation_id = conversation_id or memory.start_conversation(staff_id)
    with _LOCK:
        tracer = Tracer()
        agent = Agent(
            model=MODEL, tools=TOOLS, hooks=[tracer], agent_id=AGENT_ID,
            system_prompt=system_prompt(staff_id),  # rebuilt each time: the current time and what is remembered
            session_manager=RepositorySessionManager(session_id=conversation_id, session_repository=SESSIONS),
        )
        if os.getenv("LLM_PROVIDER", "ollama") == "ollama":
            hide_narration_next_to_tool_calls(agent.messages)
        CURRENT = Context(staff_id, conversation_id, memory.next_turn(conversation_id), agent)
        memory.add_message(conversation_id, "user", prompt)
        try:
            try:
                answer = str(agent(prompt)).strip()
                missing = missing_tool(prompt, tracer.steps)
                if missing:
                    tracer.log(f"REMINDER: the model answered without calling {missing[0]}; it was reminded once")
                    cars = _CAR_IN_TEXT.findall(prompt)
                    arg = {"prepare_customer_notice": "cars", "prepare_case": "car_or_waybill"}.get(missing[0])
                    with_cars = f' with {arg}="{", ".join(cars)}"' if arg and cars else ""
                    answer = str(agent(f"(Reminder from the system: you must call the tool {missing[0]} now"
                                       f"{with_cars} to {missing[1]}.)")).strip()
            except Exception as e:  # e.g. the local model server dropped the connection mid-answer
                tracer.log(f"MODEL FAILED: {type(e).__name__} {e}; the user was asked to send the message again")
                answer = FAILED_REPLY
                # Close the turn with this reply so the stored history stays valid for the next message.
                reply = {"role": "assistant", "content": [{"text": answer}]}
                agent.messages.append(reply)
                agent._session_manager.append_message(reply, agent)
            if answer in ("", "[blank text]"):  # small local models sometimes return nothing
                tracer.log("EMPTY answer from the model; a fallback reply was shown")
                answer = FALLBACK_REPLY
                # Store the fallback instead of the empty answer, or the model copies the empty answer next time.
                memory.replace_last_reply(conversation_id, AGENT_ID, answer)
            if CURRENT.drafts:  # the exact draft text, from code, under the model's reply
                answer += "\n\n" + "\n\n".join(CURRENT.drafts)
        finally:
            CURRENT = None
        memory.add_message(conversation_id, "assistant", answer, tracer.steps)
    title = memory.get_conversation(staff_id, conversation_id)["title"]
    return {"conversation_id": conversation_id, "title": title, "result": answer, "trace": tracer.steps}


@app.entrypoint
def invoke(payload):
    """POST /invocations. Actions: chat (default), list, open, delete, memory, forget. See README."""
    staff = str(payload.get("staff_id") or "guest")
    conversation_id = payload.get("conversation_id")
    action = payload.get("action", "chat")
    if payload.get("reset"):  # older clients: a new conversation simply starts without a conversation_id
        return {"result": "New conversation started.", "trace": []}
    if action == "chat":
        return chat(staff, conversation_id, payload.get("prompt") or "Hello")
    if action == "list":
        return {"conversations": memory.list_conversations(staff)}
    if action == "open":
        found = memory.get_conversation(staff, conversation_id or "")
        if not found:
            return {"error": "Conversation not found."}
        return {"conversation_id": found["id"], "title": found["title"], "messages": memory.get_messages(found["id"])}
    if action == "delete":
        if not memory.delete_conversation(staff, conversation_id or ""):
            return {"error": "Conversation not found."}
        return {"deleted": True}
    if action == "memory":
        return {"profile": memory.get_profile(staff), "habits": memory.habits(staff)}
    if action == "forget":
        memory.forget_staff(staff)
        return {"forgotten": True}
    return {"error": f"Unknown action: {action}"}


if __name__ == "__main__":
    app.run()  # serves POST /invocations and GET /ping on :8080

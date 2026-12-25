"""Long-term memory: details remembered only when the user asks, the usual customer from real lookups, and forgetting.
No LLM needed."""
import agent
import db
import memory
from test_agent_tools import STAFF, fresh_state, next_turn, say, use_conversation  # noqa: F401

NAME, EMAIL = "Dana Whitfield", "dana.whitfield@railco.example"


def remember_me():
    say(f"I'm {NAME}, {EMAIL}. Remember me so you can sign my notices.")
    saved = agent.remember_my_details(NAME, EMAIL)
    next_turn()
    return saved


# ---------- Remember my details, with permission ----------

def test_details_are_saved_when_the_user_asks():
    assert memory.get_profile(STAFF) is None
    saved = remember_me()
    assert saved["status"] == "remembered" and memory.get_profile(STAFF)["name"] == NAME


def test_details_the_user_never_typed_are_not_remembered():
    assert "Only details the user typed" in agent.remember_my_details(NAME, EMAIL)["error"]
    say(f"I'm {NAME}")
    assert "Only details the user typed" in agent.remember_my_details(NAME, "someone@railco.example")["error"]


def test_notices_are_signed_with_the_remembered_name_in_a_new_conversation():
    agent.prepare_customer_notice("TILX 284512")
    unsigned = agent.CURRENT.drafts[-1]
    assert unsigned.endswith("Railroad Customer Support")
    remember_me()
    use_conversation(STAFF)
    agent.prepare_customer_notice("TILX 284512")
    signed = agent.CURRENT.drafts[-1]
    assert signed.endswith(f"{NAME}\nRailroad Customer Support\n{EMAIL}")


def test_other_staff_members_notices_are_not_signed_with_my_name():
    remember_me()
    use_conversation("staff-2")
    agent.prepare_customer_notice("TILX 284512")
    assert NAME not in agent.CURRENT.drafts[-1]


def test_prompt_shows_what_is_remembered():
    assert "Nothing yet" in agent.system_prompt(STAFF)
    remember_me()
    prompt = agent.system_prompt(STAFF)
    assert f"Name: {NAME}" in prompt and EMAIL not in prompt  # the model mistook it for a recipient


# ---------- The usual customer, from the staff member's own lookups ----------

def test_usual_customer_needs_two_lookups():
    agent.find_shipment("TILX 284512")
    assert memory.habits(STAFF) is None
    next_turn()
    agent.list_customer_cars("Gulf Coast Polymers")
    assert memory.habits(STAFF) == {"usual_customer": "Gulf Coast Polymers", "lookups": 2}


def test_several_tools_in_one_message_count_once():
    agent.find_shipment("TILX 284512")
    agent.estimate_eta("TILX 284512")
    agent.get_car_events("TILX 284530")
    assert memory.habits(STAFF) is None


def test_failed_lookups_and_other_staff_do_not_count():
    agent.find_shipment("ABCX 1")
    use_conversation("staff-2")
    agent.find_shipment("TILX 284512")
    next_turn()
    agent.find_shipment("TILX 284512")
    assert memory.habits(STAFF) is None and memory.habits("staff-2")["lookups"] == 2


def test_ties_go_to_the_most_recent_customer():
    for car in ["TILX 284512", "PGCX 472310", "TILX 284530", "PGCX 472311"]:
        agent.find_shipment(car)
        next_turn()
    assert memory.habits(STAFF)["usual_customer"] == "Prairie Grain Cooperative"


def test_my_usual_customer_resolves_in_code():
    assert "no usual customer" in agent.list_customer_cars("my usual customer")["error"]
    for _ in range(2):
        agent.find_shipment("TILX 284512")
        next_turn()
    use_conversation(STAFF)
    assert agent.list_customer_cars("my usual customer")["customer"] == "Gulf Coast Polymers"


# ---------- What do you remember, and forget me ----------

def test_what_do_you_remember():
    assert agent.what_do_you_remember() == {"result": "Nothing is remembered about this user."}
    remember_me()
    shown = agent.what_do_you_remember()
    assert shown["saved_details"]["email"] == EMAIL and "not enough lookups" in shown["usual_customer"]


def test_forget_me_takes_two_steps_and_keeps_sent_notices():
    remember_me()
    for _ in range(2):
        agent.find_shipment("TILX 284512")
        next_turn()
    n = agent.prepare_customer_notice("TILX 284512")
    next_turn()
    agent.send_customer_notice(n["notice_id"])
    asked = agent.request_forget_me()
    assert "NOT ERASED" in asked["status"] and memory.get_profile(STAFF)
    assert "not confirmed yet" in agent.confirm_forget_me()["error"]
    next_turn()
    assert agent.confirm_forget_me()["status"] == "erased"
    assert memory.get_profile(STAFF) is None and memory.habits(STAFF) is None
    with db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM notices").fetchone()[0] == 1


def test_forget_me_with_nothing_remembered():
    assert agent.request_forget_me() == {"result": "Nothing is remembered about this user."}


def test_memory_and_forget_actions_are_per_staff_member():
    remember_me()
    assert agent.invoke({"action": "memory", "staff_id": STAFF})["profile"]["name"] == NAME
    assert agent.invoke({"action": "memory", "staff_id": "staff-2"}) == {"profile": None, "habits": None}
    agent.invoke({"action": "forget", "staff_id": "staff-2"})
    assert memory.get_profile(STAFF)
    assert agent.invoke({"action": "forget", "staff_id": STAFF}) == {"forgotten": True}
    assert memory.get_profile(STAFF) is None


def test_deleting_a_conversation_keeps_remembered_details():
    remember_me()
    memory.add_message(agent.CURRENT.conversation_id, "user", "hello")
    memory.delete_conversation(STAFF, agent.CURRENT.conversation_id)
    assert memory.get_profile(STAFF)["name"] == NAME


def test_remembered_details_survive_a_reload_of_the_sample_data():
    remember_me()
    db.init_db(reset=True)
    memory.init_memory()
    assert memory.get_profile(STAFF)["email"] == EMAIL

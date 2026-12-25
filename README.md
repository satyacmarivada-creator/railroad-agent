# Railroad Shipment Exceptions Agent (AgentCore prototype)

An AI assistant for freight railroad customer support that answers the question customers ask most when something goes
wrong: **"Where is my railcar, why is it late, and when will it actually arrive?"** It can then find the
customer's other affected cars, draft a delay notice, and open a case, each only after the user confirms.
It has **short-term memory** (each staff member's conversations, kept across restarts) and **long-term memory**
(their name for signing notices, saved only with permission, and their usual customer), as in the Parks project.

Built on **Amazon Bedrock AgentCore** with the same stack as the Parks & Recreation prototype: Strands Agents,
SQLite, and a local LLM through Ollama. The same code deploys to AWS AgentCore Runtime; only the model setting
changes.

**All data is fictional sample data** (customers, cars, trains, alerts). No real railroad systems are connected.

**[One-page summary](ONE_PAGER.md)** · **[Watch the demo videos](https://satyacmarivada-creator.github.io/railroad-agent-ui/)**

![Session 2: affected cars and a customer notice](docs/demo-2-affected-cars-and-notice.jpg)

## The demo

| Ask | What the agent does |
|---|---|
| "Where is car TILX 284512?" | `find_shipment`: held at Arkansas City, KS on train M-KCKHOU, now expected 18 hours late |
| "Why is it late, and when will it get to Houston?" | `estimate_eta`: 4 h crew rest at Emporia + 14 h flooding on the Red Rock Sub, with the revised arrival time |
| "Which other Gulf Coast Polymers cars are affected?" | `list_customer_cars`: four cars late, including GATX 118205, which was bad-ordered at Argentine Yard and rebooked on the next train |
| "Notify the customer about TILX 284512 and TILX 284530" | `prepare_customer_notice`: a draft written by code from the data, to the contact on file. Nothing is sent |
| "Yes, send it" | `send_customer_notice`: only accepted in a later message than the draft |
| "Open a case for GATX 118205" → "Yes" | `prepare_case` then `open_case`; priority is set by code from the delay (24 h or more is high) |

The UI ([railroad-agent-ui](https://github.com/satyacmarivada-creator/railroad-agent-ui)) shows the trace of every model and tool call under each answer.

## Architecture

```mermaid
flowchart LR
    U[Support agent] --> UI["Chat UI<br/>React + Vite<br/>:5173"]
    UI -- "POST /invocations" --> APP
    subgraph AG["Agent (this repo) :8080"]
        APP["AgentCore app<br/>bedrock-agentcore SDK"] --> LOOP["Agent loop<br/>Strands Agents"]
        LOOP <--> TOOLS["Shipment tools<br/>+ guardrails"]
        TOOLS <--> DB[("SQLite<br/>customers, cars, trains,<br/>alerts, notices, cases")]
        LOOP <--> MEM[("SQLite memory<br/>conversations, drafts,<br/>profiles, lookups")]
        LOOP -. hooks .-> TR["Tracer"]
    end
    LOOP <--> LLM{{"LLM"}}
    LLM --- OL["Ollama, local<br/>qwen2.5:3b"]
    LLM --- BR["Amazon Bedrock<br/>Claude"]
```

| Layer | Used here | Notes |
|---|---|---|
| Hosting contract | `bedrock-agentcore` (`BedrockAgentCoreApp`) | `POST /invocations`, `GET /ping` on :8080, locally and in AWS |
| Agent loop and tools | `strands-agents` | Same as Parks |
| Data | SQLite (`db.py`) | Stand-in for car location, train and service alert systems |
| LLM | Ollama locally, or Bedrock | `LLM_PROVIDER=ollama` (default) or `bedrock` |
| Tracing | Strands hooks (`Tracer` in `agent.py`) | Returned with each answer as `trace` |
| Memory | SQLite (`memory.py`), Strands session manager | Stand-in for AgentCore Memory; see [Memory](#memory) |

## Tools the agent can use

| Tool | What it does |
|---|---|
| `find_shipment` | Car or waybill lookup: customer, commodity, route, last seen, train, planned and expected arrival |
| `get_car_events` | The car's movement history (arrivals, departures, holds, set-outs) |
| `estimate_eta` | Planned vs revised arrival and every reason for the difference |
| `get_service_alerts` | Active flooding, maintenance and outage alerts by subdivision |
| `list_customer_cars` | A customer's cars in transit, each with its revised arrival and delay |
| `prepare_customer_notice` | Step 1: drafts a delay notice from the data. Sends nothing |
| `send_customer_notice` | Step 2: sends it. Only accepted in a later user message |
| `prepare_case` | Step 1: drafts a case; priority set by code. Opens nothing |
| `open_case` | Step 2: opens it. Only accepted in a later user message |
| `remember_my_details` | Remembers the user's name and email (to sign their notices), when they ask; only details they typed |
| `what_do_you_remember` | Shows exactly what is remembered about the user |
| `request_forget_me` / `confirm_forget_me` | Erases everything remembered about the user, in two steps |

### How arrival times are worked out (`db._eta`)

Revised arrival = the train's scheduled arrival + the train's own delay (e.g. crew rest) + the expected delay of
every active service alert on the part of the route still ahead. An alert counts for a train that is already
moving, or for one that leaves before the alert is expected to clear. A car that was set out and rebooked is
timed on its new train. The model only displays these results; it never calculates times.

### Sample network

- **Red Rock Sub flooding** near Perry, OK: track out of service, about 14 hours per train, clears in 12 hours.
- **Emporia Sub maintenance**: single-track operation, about 2 hours per train, clears in 20 hours.
- **Gulf Coast Polymers**: four cars in transit, all late for different reasons, and one delivered.
- **Prairie Grain Cooperative**: two wheat cars on another route, on time.
- **Desert Sun Builders Supply**: one lumber car, slightly late from the Emporia maintenance.

The sample data is reloaded every time the agent starts, relative to the current time, so the demo always
looks current. Notices and cases created in a session are cleared on restart. Set `RAIL_RESET_DATA=0` to keep
them.

## Guardrails

Same principle as Parks: **the model proposes; code decides.**

| Risk | Guardrail |
|---|---|
| Model sends a notice or opens a case without asking | Two-step tools. Step 2 is refused unless it comes in a **later** user message than step 1 |
| Model invents a recipient email | A recipient other than the customer's contact on file must appear in what the user typed |
| Model gets times, delays or reasons wrong | Arrival times, delays and reasons are calculated and formatted in code; notices are written by code from the data |
| Model picks a case priority | Priority is a rule in code (24 h or more late is high, 8 h or more medium) |
| Notice mixes customers, or includes a delivered car | Refused in `db.build_notice` |
| Duplicate cases | One open case per car, checked when drafting and again when opening |
| Small model rewords car lines wrongly | Tools return ready-made lines, and the prompt tells the model to copy them |
| Model rewords a draft or a car list | The exact notice, case or customer car list is shown by code under the model's reply |
| Model answers "notify", "open a case" or "remember me" in its own words without the tool | Code notices the missing tool call and reminds the model once (shown in the trace as REMINDER) |
| Model mistakes the staff member's own email for a recipient | Their email is not in the prompt; notices are signed in code |
| Local model connection drops mid-answer | The user is asked to send the message again, and the conversation stays valid |

## Memory

Built the same way as the Parks project's specs 001 and 002, adapted to support staff. No language model writes
memory: it is stored by code, and the model only reads it. Demo videos:
[short-term memory](https://satyacmarivada-creator.github.io/railroad-agent-ui/demo-5-short-term-memory.webm) ·
[long-term memory](https://satyacmarivada-creator.github.io/railroad-agent-ui/demo-6-long-term-memory.webm)

| | Short-term memory | Long-term memory |
|---|---|---|
| What | Each staff member's conversations: what the model saw, what the user saw (with traces), and drafts waiting for confirmation | The staff member's name and email, used to sign their customer notices; their usual customer |
| How it is written | Every message, by `chat()`, through a Strands session manager backed by SQLite | Name and email: only when the user asks, and only details they typed (checked in code). Usual customer: calculated in code from their own lookups (2 or more of one customer) |
| Survives a restart | Yes: a conversation and an unsent draft continue after the agent restarts | Yes, in every new conversation |
| Privacy | Conversations are private to the staff member; drafts can only be confirmed in the conversation that made them | "Forget me" (a sidebar button, or by asking) erases it; notices and cases are kept |
| Expiry | Conversations idle for 30 days are deleted; unconfirmed drafts expire after 30 minutes | Kept until the user asks to forget |

A staff member is identified by a random id kept in the browser (no sign-in yet). On AWS, the SQLite session
store would be replaced by AgentCore Memory and the id by AgentCore Identity.

`POST /invocations` takes `staff_id`, and `action`:

| `action` | Payload | Returns |
|---|---|---|
| `chat` (default) | `prompt`, `conversation_id` (omit to start a new one) | `result`, `trace`, `conversation_id`, `title` |
| `list` | | The staff member's conversations, newest first |
| `open` | `conversation_id` | Its messages with traces |
| `delete` | `conversation_id` | Deletes it; notices and cases are kept |
| `memory` | | `profile` and `habits` (usual customer) |
| `forget` | | Erases the profile and lookups |

These rules have 67 automated tests (`tests/`), which run without an LLM.

## Run locally (no AWS needed)

Requires Python 3.10+ and [Ollama](https://ollama.com).

```bash
ollama pull qwen2.5:3b

python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python agent.py          # agent on http://localhost:8080
```

Then talk to it in one of these ways:
- **Browser:** run [railroad-agent-ui](https://github.com/satyacmarivada-creator/railroad-agent-ui) and open http://localhost:5173
- **Terminal:** `python3 chat.py`
- **curl:**
  ```bash
  curl -X POST localhost:8080/invocations -H 'Content-Type: application/json' \
       -d '{"staff_id":"me","prompt":"Where is car TILX 284512?"}'
  ```

Run the tests:
```bash
pip install pytest && python -m pytest -q tests
```

Settings (environment variables):

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` or `bedrock` |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Any model pulled into Ollama |
| `OLLAMA_HOST` | `http://localhost:11434` | Where Ollama runs |
| `BEDROCK_MODEL_ID` | Claude Sonnet 4.5 (US) | Used when `LLM_PROVIDER=bedrock` |
| `RAIL_DB` | `data/rail.db` | SQLite database file |
| `RAIL_RESET_DATA` | `1` | Reload the sample data on every start (conversations and memory are kept) |
| `RETENTION_DAYS` | `30` | Conversations idle this long are deleted |
| `DRAFT_MINUTES` | `30` | Unconfirmed notices and cases expire after this long |

The installed Strands version warns that `RepositorySessionManager` (used for the session store, as in Parks)
is deprecated in favor of `SnapshotSessionManager`; it still works.

## Use Amazon Bedrock instead (needs AWS credentials and Bedrock model access)

```bash
LLM_PROVIDER=bedrock AWS_REGION=us-east-1 python agent.py
```

## Deploy to AgentCore Runtime

```bash
agentcore configure -e agent.py      # writes .bedrock_agentcore.yaml
agentcore launch                     # builds in AWS CodeBuild and deploys
agentcore invoke '{"prompt":"Where is car TILX 284512?"}'
```

A deployed agent cannot reach a local Ollama or keep a local SQLite file, so use Bedrock and a real data
source there.

## Roadmap

1. **A stronger model** (Claude on Bedrock) for multi-step questions and smoother conversations.
2. **Real data through AgentCore Gateway**: car location messages, train status and service alerts from the
   existing systems, read-only, in place of SQLite.
3. **Proactive alerts**: when a new service alert is posted, find every affected customer and draft notices for
   staff to approve in bulk.
4. **Email and case system integration** for `send_customer_notice` and `open_case`.
5. **Sign-in and AgentCore Memory** (AgentCore Identity in place of the browser id, AgentCore Memory in place of
   the SQLite session store), with roles for support staff and supervisors.
6. **Evaluations**: scripted conversations run on every change, scoring correct answers and refused actions.

## Files

- `agent.py`: the agent (AgentCore app, tools and guardrails, system prompt, model switch, tracer)
- `db.py`: SQLite schema, sample network data, ETA calculation, notice and case rules
- `memory.py`: conversations, session store, drafts waiting for confirmation, profiles and the usual customer
- `tests/`: rule and guardrail tests (no LLM needed)
- `chat.py`: terminal chat client that prints the trace

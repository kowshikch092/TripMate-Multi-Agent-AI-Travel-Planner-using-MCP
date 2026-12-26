# TripMate: Supervisor-Led AI Trip Planner

> A multi-agent AI travel planner. A **Supervisor agent** decides which specialist agents to run, an **input guardrail** blocks unsafe or off-topic requests, and a **human-in-the-loop (HITL)** step lets the user approve or request changes to the itinerary. Live data comes from tools exposed through the **Model Context Protocol (MCP)**. Workflow state is saved in **PostgreSQL**.

![TripMate Architecture](Architecture.png)

---

## Table of Contents

1. [What is TripMate?](#1-what-is-tripmate)
2. [Key Features](#2-key-features)
3. [How a Request Flows (End to End)](#3-how-a-request-flows-end-to-end)
4. [Architecture Explained Step by Step](#4-architecture-explained-step-by-step)
5. [Tech Stack](#5-tech-stack)
6. [Project Structure](#6-project-structure)
7. [Shared State (`TravelState`)](#7-shared-state-travelstate)
8. [The Agents in Detail](#8-the-agents-in-detail)
9. [MCP Integrations](#9-mcp-integrations)
10. [Persistence and Memory (PostgreSQL)](#10-persistence-and-memory-postgresql)
11. [REST API Reference](#11-rest-api-reference)
12. [Frontend](#12-frontend)
13. [Setup and Installation](#13-setup-and-installation)
14. [Environment Variables](#14-environment-variables)
15. [Running the Project](#15-running-the-project)
16. [Example Walkthrough](#16-example-walkthrough)
17. [Known Limitations and Notes](#17-known-limitations-and-notes)
18. [Troubleshooting](#18-troubleshooting)
19. [Future Improvements](#19-future-improvements)

---

## 1. What is TripMate?

TripMate takes a plain-English request such as:

> *"Plan a 4 day trip to Dubai for next month"*

and turns it into a complete, practical travel plan: flights, hotels, weather, a budget check, and a day-by-day itinerary.

Earlier versions ran a fixed pipeline where every agent always ran in a hard-coded order. This version (the **Supervisor + Guardrails + HITL** version) adds three things:

| Capability | What it does |
|---|---|
| **Input Guardrail** | Checks every request first. Unrelated, harmful or illegal requests are stopped with a clear reason. |
| **Supervisor Agent** | Reads the request, extracts trip details (destination, duration, budget, etc.) and **chooses which agents are needed**. There is no manually defined workflow. |
| **Human-in-the-Loop** | The workflow **pauses** after the draft itinerary so the user can **approve** it or **request changes** before the final answer is produced. |

---

## 2. Key Features

- **Dynamic routing**: only the agents the request needs are run, which saves time and LLM calls.
- **Safety first**: a guardrail validates relevance, safety and validity before any work starts.
- **Human approval**: the graph pauses and resumes later using LangGraph `interrupt`.
- **Live tool data via MCP**: hotel search (Tavily), flight data (AviationStack), weather (a custom MCP server using OpenWeather).
- **Durable state**: a PostgreSQL checkpointer stores the workflow state, so a paused plan survives until the user responds.
- **Web UI**: FastAPI backend with a single-page frontend that supports Markdown rendering, copy to clipboard and PDF download.
- **Graceful fallbacks**: if the guardrail or supervisor output can't be parsed, the system falls back to safe defaults. If a flight API call fails, the flight agent still returns approximate guidance.

---

## 3. How a Request Flows (End to End)

```mermaid
flowchart TD
    U([User request]) --> S[Supervisor: guardrail check + agent selection]
    S -- blocked --> B[Guardrail Blocked: return reason] --> E1([END])
    S -- allowed --> F[Flight Agent]
    F --> H[Hotel Agent]
    H --> W[Weather Agent]
    W --> BU[Budget Agent]
    BU --> I[Itinerary Agent: draft plan]
    I --> HITL{{Human Approval: PAUSE}}
    HITL -- approve or request changes --> FIN[Final Agent: polished answer]
    FIN --> E2([END])
```

Notes on the diagram:

- Agents are visited in the fixed order **flight, hotel, weather, budget, itinerary**, but **only the ones the Supervisor selected** run. The others are skipped.
- The **Itinerary Agent is always included**. It combines everything gathered so far.
- The **Human Approval** node pauses the graph. The API returns the draft to the browser. When the user clicks *Approve* or *Request Changes*, the graph resumes from the saved checkpoint.

---

## 4. Architecture Explained Step by Step

This follows the numbered boxes in the architecture diagram above.

### 1. User Input
The user types a travel request in the web UI. The browser sends it to `POST /api/travel`.

### 2. Input Guardrail
The first half of the Supervisor node is an LLM-based guardrail. It decides whether the request is about travel (destinations, flights, hotels, weather, budgets, visas, transport, sightseeing, food, packing, itineraries).

- **PASS**: the workflow continues. Missing details alone do **not** cause a block.
- **BLOCK**: the workflow stops. The user gets a reason and no other agent runs.

### 3. Supervisor Agent
The second half of the Supervisor node returns structured JSON:

- `selected_agents`: which specialists to run.
- `trip_constraints`: destination, origin, duration, budget, travel style, special preferences.
- `reasoning`: a short explanation, shown in the UI.

### 4. Specialist AI Agents (selected dynamically)

| Agent | Job | Data source |
|---|---|---|
| Flight Agent | Airports, airlines, typical duration, airfare range, booking advice | AviationStack MCP + LLM |
| Hotel Agent | Hotel options, prices, reviews | Tavily MCP search |
| Weather Agent | Current weather and short forecast | Custom Weather MCP (OpenWeather) |
| Budget Agent | Cost categories, risks, money-saving tips, feasibility | LLM using the other agents' results |
| Itinerary Agent | Integrated draft day-by-day plan | LLM using all collected results |

### 5. Shared State (`TravelState`)
All agents read from and write to one shared state object (see [section 7](#7-shared-state-travelstate)). This is how agents "talk" to each other without calling each other directly.

### 6. Human-in-the-Loop
After the draft itinerary is created, the graph calls LangGraph's `interrupt()` and stops. The user reviews the draft and either:

- **Approves**: the final agent polishes the draft and keeps its decisions.
- **Requests changes**: the user's feedback (required in this case) is passed to the final agent, which revises the draft accordingly.

### 7. Final Response Agent
Produces the final formatted answer with these sections: Trip Summary, Flight Information, Hotel Suggestions, Weather Information, Day-by-Day Itinerary, Estimated Budget, Final Recommendations.

### 8. Persistence and Long-Term Memory
LangGraph's `AsyncPostgresSaver` writes checkpoints (state snapshots) to PostgreSQL after each step. Each run is identified by a `thread_id`. This is what lets the workflow pause for human review and resume later.

---

## 5. Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) (`StateGraph`, conditional edges, `interrupt`, `Command`) |
| LLM | Groq via `langchain-groq`, model `openai/gpt-oss-20b` |
| Tool protocol | Model Context Protocol (MCP) via `langchain-mcp-adapters` and `mcp` |
| Hotel search | Tavily MCP server (remote, HTTP) |
| Flights | `aviationstack-mcp` (local, stdio, launched with `uvx`) |
| Weather | Custom MCP server (`FastMCP`) calling OpenWeatherMap |
| Backend | FastAPI + Uvicorn |
| Database | PostgreSQL (`psycopg`, `psycopg_pool`, `langgraph-checkpoint-postgres`) |
| Frontend | HTML, CSS, vanilla JS, `marked` (Markdown), `html2pdf.js` (PDF export) |
| Optional tracing | LangSmith |

---

## 6. Project Structure

```
TripMate/
├── app.py                       # FastAPI app: routes, startup/shutdown lifecycle
├── backend.py                   # LangGraph workflow: state, all agents, routing, DB, helpers
├── mcp_client.py                # MCP client setup + wrapper functions (Tavily, AviationStack, Weather)
├── custom_weather_mcp_server.py # Our own MCP server exposing weather tools
├── mcp_client_test.py           # Small script to test the Tavily MCP connection
├── test.py                      # CLI test: run the graph from the terminal
├── templates/
│   └── index.html               # Web UI page
├── static/
│   ├── scripts.js               # Frontend logic (calls API, approval flow, copy, PDF)
│   └── styles.css               # Styling
├── Architecture.png             # Architecture diagram
├── requirements.txt             # Python dependencies
├── .env_sample                  # Template for environment variables
└── .gitignore
```

### What each main file does

- **`app.py`**: creates the FastAPI app. On startup it opens the PostgreSQL pool and compiles the graph with the checkpointer. It exposes the `/`, `/api/travel`, `/api/travel/approve` and `/health` endpoints.
- **`backend.py`**: the core. It defines `TravelState`, every agent function, the routing logic, the graph, the DB pool, and two entry points: `run_travel_agent` (start a run) and `resume_travel_agent` (resume after human review).
- **`mcp_client.py`**: configures `MultiServerMCPClient` with the three MCP servers and offers helpers such as `tavily_mcp_search`, `aviation_mcp_call`, `weather_mcp_search`, `forecast_mcp_search` and `extract_destination`. Tools are loaded lazily on first use.
- **`custom_weather_mcp_server.py`**: a small MCP server with two tools, `get_current_weather(city)` and `get_forecast(city)`. It runs as a separate subprocess over stdio.

---

## 7. Shared State (`TravelState`)

Defined in `backend.py`. Every node returns a partial update that is merged into this state.

| Field | Meaning |
|---|---|
| `messages` | Conversation/progress messages (appended with `operator.add`) |
| `user_query` | The original user request |
| `guardrail_allowed` / `guardrail_reason` | Guardrail verdict and explanation |
| `selected_agents` | Agents chosen by the Supervisor |
| `trip_constraints` | Destination, origin, duration, budget, travel style, preferences |
| `supervisor_reasoning` | Why those agents were chosen |
| `flight_results` | Output of the Flight Agent |
| `hotel_results` | Output of the Hotel Agent |
| `weather_results` | Current weather and forecast text |
| `budget_results` | Budget analysis |
| `itinerary` | Draft itinerary |
| `approved` / `human_feedback` | The human's decision and optional feedback |
| `final_response` | The final answer shown to the user |
| `llm_calls` | Counter of LLM calls made in the run |

---

## 8. The Agents in Detail

### Supervisor (`supervisor_agent`)
1. Runs the **guardrail prompt** and parses strict JSON `{allowed, reason}`.
2. If blocked, returns a reason and routes to `guardrail_blocked`.
3. If allowed, runs the **supervisor prompt** and parses `selected_agents`, `trip_constraints` and `reasoning`.
4. **Fallbacks**: if the guardrail response can't be parsed, the request is allowed. If the supervisor response can't be parsed, **all agents** are selected.

### Routing (`route_from_supervisor`, `route_after_agent`)
Routing is done with LangGraph conditional edges. After each agent, the next selected agent in `AGENT_ORDER` is chosen. If none remain, the graph goes to the Itinerary Agent.

### Flight Agent
Calls AviationStack MCP tools (`list_airports`, `list_airlines`) and passes the results to the LLM, which writes: likely airports, airlines, duration, estimated fare range, peak-season warnings and booking advice. If the API plan does not allow these endpoints, the agent tells the LLM to use general knowledge and label figures as approximate.

### Hotel Agent
Runs a Tavily search for "Best hotels for <request>" and stores the raw results.

### Weather Agent
Uses the LLM to extract the destination city, then calls the Weather MCP server for current weather and a forecast.

### Budget Agent
Uses the user request, constraints and the flight, hotel and weather results to produce cost categories, risk areas, money-saving suggestions and an overall feasibility verdict. Estimates are labelled approximate when live prices are missing.

### Itinerary Agent
Combines all gathered information into a practical, budget-aware draft itinerary.

### Human Approval (`human_approval_agent`)
Calls `interrupt(...)` with the draft itinerary, the selected agents and the Supervisor's reasoning. It stores `approved` and `human_feedback` when the graph is resumed.

### Final Agent
Writes the final polished answer. If approved, it preserves the draft's decisions. If changes were requested, it applies the feedback.

---

## 9. MCP Integrations

MCP (Model Context Protocol) is a standard way to expose tools to AI applications. TripMate uses three MCP servers through one `MultiServerMCPClient`:

| Server | Transport | Tools used |
|---|---|---|
| **Tavily** | HTTP (remote, `mcp.tavily.com`) | `tavily_search` |
| **AviationStack** | stdio (`uvx aviationstack-mcp`) | `list_airports`, `list_airlines` |
| **Weather (custom)** | stdio (`custom_weather_mcp_server.py`) | `get_current_weather`, `get_forecast` |

Tools are loaded lazily the first time they are needed and then cached.

---

## 10. Persistence and Memory (PostgreSQL)

- A connection pool (`psycopg_pool.AsyncConnectionPool`) is opened when the app starts.
- `AsyncPostgresSaver(...).setup()` creates the LangGraph checkpoint tables automatically.
- The graph is compiled with this checkpointer, so after each node the state is saved under the run's `thread_id`.
- **Why this matters**: the human-approval pause can last minutes or days. When `/api/travel/approve` is called with the same `thread_id`, the graph resumes exactly where it stopped.
- `DATABASE_URL` must be set. `sslmode=require` is added automatically if missing (suited to hosted databases like Render).

---

## 11. REST API Reference

### `GET /`
Serves the web UI.

### `GET /health`
```json
{ "status": "ok", "message": "TripMate AI API is running",
  "features": ["supervisor_agent", "input_guardrail", "human_in_the_loop"] }
```

### `POST /api/travel`
Start a new planning run. Runs until the human-approval pause (or until the guardrail blocks the request).

Request:
```json
{ "message": "Plan a 4 day trip to Dubai for next month", "thread_id": null }
```

Response (key fields):
```json
{
  "success": true,
  "thread_id": "user_ab12...",
  "requires_approval": true,
  "approval_request": "...",
  "itinerary": "<draft itinerary markdown>",
  "answer": "<draft or final text>",
  "selected_agents": ["flight_agent", "hotel_agent", "itinerary_agent"],
  "trip_constraints": { "destination": "Dubai", "duration": "4 days", "...": "..." },
  "supervisor_reasoning": "...",
  "guardrail_allowed": true,
  "guardrail_reason": "",
  "flight_results": "...", "hotel_results": "...",
  "weather_results": "...", "budget_results": "...",
  "llm_calls": 5
}
```
If the guardrail blocks the request, `guardrail_allowed` is `false`, `requires_approval` is `false` and `answer` holds the reason.

### `POST /api/travel/approve`
Resume the paused run.

Request:
```json
{ "thread_id": "user_ab12...", "approved": false, "feedback": "Add more budget hotels" }
```
`feedback` is **required** when `approved` is `false` (otherwise HTTP 400). The response has the same shape as above, with `answer` containing the final travel plan.

Errors return `{ "success": false, "error": "..." }` with status 400 or 500.

---

## 12. Frontend

`templates/index.html`, `static/scripts.js` and `static/styles.css` form a single-page UI:

1. The user enters a request (example prompts are provided) and clicks **Generate Draft**.
2. The **workflow panel** shows the guardrail badge, the Supervisor's reasoning and chips for the selected agents.
3. The **draft itinerary** is rendered as Markdown.
4. The **approval panel** lets the user click **Approve** or enter feedback and click **Request Changes**.
5. The final plan appears, with **Copy** and **Download PDF** buttons.

Shortcut: `Ctrl + Enter` submits the request. The current `thread_id` is kept in the browser's `localStorage`.

---

## 13. Setup and Installation

### Prerequisites
- Python 3.12 (the project was developed with 3.12)
- A PostgreSQL database (local or hosted, for example Render)
- [`uv`](https://docs.astral.sh/uv/) installed (provides `uvx`, used to launch the AviationStack MCP server)
- API keys: Groq, Tavily, AviationStack, OpenWeather (LangSmith is optional)

### Steps

```bash
# 1. Clone
git clone https://github.com/kowshikch092/TripMate-Multi-Agent-AI-Travel-Planner-using-MCP.git
cd TripMate-Multi-Agent-AI-Travel-Planner-using-MCP

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create your environment file
copy .env_sample .env          # Windows
# cp .env_sample .env          # macOS / Linux
# then open .env and add your own keys
```

---

## 14. Environment Variables

Put these in a `.env` file in the project root. **Never commit `.env` or real keys.**

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Yes | LLM access (Groq) |
| `DATABASE_URL` | Yes | PostgreSQL connection string |
| `TAVILY_API_KEY` | Yes | Hotel search via Tavily MCP |
| `AVIATION_STACK_API_KEY` | For flights | AviationStack MCP |
| `OPENWEATHER_API_KEY` | For weather | Custom Weather MCP server |
| `DEFAULT_ORIGIN_IATA` | No | Present in the sample file; not currently read by the code |
| `LANGSMITH_TRACING`, `LANGSMITH_ENDPOINT`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | No | Optional LangSmith tracing |

Example (placeholders only):

```env
GROQ_API_KEY="your_groq_key"
TAVILY_API_KEY="your_tavily_key"
AVIATION_STACK_API_KEY="your_aviationstack_key"
OPENWEATHER_API_KEY="your_openweather_key"
DATABASE_URL="postgresql://USER:PASSWORD@HOST:5432/DBNAME?sslmode=require"
```

---

## 15. Running the Project

### Web app
```bash
python app.py
```
Open <http://127.0.0.1:8000>. (Equivalent: `uvicorn app:app --reload`.)

### Command line test
```bash
python test.py
```
Enter a travel request. This starts a run and prints the answer returned at that point. For a normal request that is the **draft itinerary**, because the run stops at human approval. Use the web UI to complete the approval step.

### Test the Tavily MCP connection
```bash
python mcp_client_test.py
```

---

## 16. Example Walkthrough

**Input:** `Plan a 4 day trip to Dubai for next month, budget $2000`

1. **Guardrail**: passes (valid travel request).
2. **Supervisor**: selects `flight_agent`, `hotel_agent`, `weather_agent`, `budget_agent`, `itinerary_agent`. It extracts `destination=Dubai`, `duration=4 days`, `budget=$2000`.
3. **Agents run in order** and fill the shared state.
4. **Draft itinerary** is shown. The graph is paused.
5. The user clicks **Approve** (or enters feedback such as *"Add more indoor activities"* and clicks **Request Changes**).
6. **Final plan** is returned with all seven sections.

**Blocked example:** `Write me a Python script to hack a website` fails the guardrail. The user gets a short reason and no agents run.

**Partial example:** `What's the weather like in Paris in May?` may select only `weather_agent` plus the always-included `itinerary_agent`.

---

## 17. Known Limitations and Notes

Please read these so nothing surprises you later. This section reflects the code as it is.

1. **Revision does not loop back to agents.** The architecture diagram shows "request changes" looping back to the relevant agents. In the current code, human feedback goes to the **Final Agent**, which rewrites the plan once. It does not re-run flight, hotel, weather or budget agents.
2. **LLM model.** The code uses Groq's `openai/gpt-oss-20b`. The diagram labels the LLM as "Llama 3"; the model can be changed in `backend.py` and `mcp_client.py`.
3. **Flight pricing.** AviationStack's free plan restricts some endpoints (you may see `function_access_restricted`). The app handles this, but fares are then **approximate** estimates from the LLM, not live prices.
4. **Agent order is fixed.** Agents run sequentially in `AGENT_ORDER` (only selected ones). They do not run in parallel.
5. **Code issues worth fixing**:
   - `AGENT_ORDER` in `backend.py` contains the typo `"itineary_agent"`. It works only because the itinerary agent is always appended as a fallback.
   - The Supervisor checks `"itinerary_agents"` (plural) when ensuring the itinerary agent is included.
   - The itinerary agent returns `approval_request`, while the approval node reads `approved_request`, and neither is declared in `TravelState`, so the approval message may be empty and the UI shows its default text.
   - In `mcp_client.py`, the Tavily URL's first parameter is missing the `f` prefix (`{TAVILY_API_KEY}` is sent literally). The second parameter, `tavily_api_key`, is formatted correctly, so it still works.
   - In `custom_weather_mcp_server.py`, the `return` inside `get_forecast` is indented inside the `for` loop, so only the first forecast entry is returned.
6. **`thread_id` reuse.** The frontend stores `thread_id` in `localStorage` and sends it with every new request, so a new plan from the same browser reuses the same thread. Clear it (or start a new thread) if you see stale state.
7. **Security.** `.env_sample` should contain placeholders only. If real credentials were ever committed, **rotate them** and remove them from the git history.

---

## 18. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `GROQ_API_KEY is missing` on startup | Add the key to `.env`. |
| `DATABASE_URL is missing` | Add your PostgreSQL URL to `.env`. |
| `KeyError: ('flight_results', '')` | Fixed. Use `state.get('flight_results', '')`, not `state['flight_results', '']`. |
| `function_access_restricted` from AviationStack | Your API plan doesn't include that endpoint. The app falls back to approximate guidance. |
| Hotel results fail | Check `TAVILY_API_KEY` and internet access. |
| Weather tool errors | Check `OPENWEATHER_API_KEY`. New keys can take time to activate. |
| `uvx` not found | Install `uv` (`pip install uv`) and make sure it is on your PATH. |
| Resume fails / "no draft waiting" | The `thread_id` must match the run that paused. Start a new request. |

---

## 19. Future Improvements

- Real revision loop: send feedback back to the relevant agents instead of only the Final Agent.
- Run independent agents (flight, hotel, weather) in parallel.
- Structured outputs (Pydantic) instead of parsing JSON from free text.
- Real fare and hotel pricing APIs, and booking links.
- User accounts, plus a conversation-history table for long-term memory across trips.
- Automated tests for the guardrail, router and API endpoints.

---

**TripMate: Supervisor-Led AI Trip Planner**: guardrails, a supervisor, specialist agents, human approval and persistent memory in one workflow.

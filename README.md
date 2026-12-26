# ✈️ TripMate — Multi-Agent AI Travel Planner using MCP

TripMate turns one plain-English sentence ("Plan a 7-day Japan trip from Bangladesh under 2 lakhs") into a complete, ready-to-read travel plan: flight options, hotel suggestions, live weather, and a day-by-day itinerary with a budget estimate.

It is built as a **team of specialised AI agents** (LangGraph) that each talk to a real-world data source through the **Model Context Protocol (MCP)**, share one state object, and persist their progress in **PostgreSQL**. A **FastAPI** backend serves a small web UI where the user types the request and downloads the final plan as a PDF.

---

## 📑 Table of Contents

1. [Problem Statement](#-problem-statement)
2. [Solution Overview](#-solution-overview)
3. [Architecture](#-architecture)
4. [How a Request Flows](#-how-a-request-flows-end-to-end)
5. [Tech Stack](#-tech-stack)
6. [Project Structure](#-project-structure)
7. [File-by-File Guide](#-file-by-file-guide)
8. [Setup and Installation](#-setup-and-installation)
9. [Environment Variables](#-environment-variables)
10. [Running the App](#-running-the-app)
11. [API Reference](#-api-reference)
12. [Design Decisions](#-design-decisions)
13. [Known Limitations and Roadmap](#-known-limitations-and-roadmap)
14. [Troubleshooting](#-troubleshooting)

---

## 🎯 Problem Statement

Planning a trip today means juggling **four or five disconnected tools at once**: an airline search site for routes, a booking portal for hotels, a weather app to decide what to pack, a blog or video for things to do, and a spreadsheet to check it all fits the budget. Each tool answers one question in isolation, and **the traveller is the only integration layer** — copying details between tabs, noticing that the cheap flight lands the same day a storm hits, or that the "affordable" hotel breaks the budget once the flight is added.

General-purpose chatbots do not fix this. They answer from frozen training data, so flight routes, hotel availability and forecasts are often **outdated or invented**, and a single prompt gives no guarantee that every part of the trip (transport, stay, climate, schedule, cost) was actually considered.

**TripMate addresses this gap:** *how can one natural-language request produce a trip plan that is grounded in live data from several independent sources, where every part of the plan is aware of the others, and where the conversation survives restarts?*

The project answers that by:

- splitting the job across **specialised agents**, each responsible for one slice of the trip;
- giving each agent a **standardised tool connection (MCP)** to live data instead of relying on the model's memory;
- passing everything through a **shared state** so the itinerary agent sees the flights, hotels and weather before it writes a single day of the plan;
- storing that state in **PostgreSQL** so a session (thread) can be resumed later.

---

## 💡 Solution Overview

| Need | Handled by | Data source |
|------|-----------|-------------|
| Routes, airports, airlines | **Flight Agent** | AviationStack MCP |
| Hotel options and pricing info | **Hotel Agent** | Tavily MCP (web search) |
| Current weather and forecast | **Weather Agent** | Custom Weather MCP (OpenWeather API) |
| Day-by-day plan with budget | **Itinerary Agent** | LLM (Groq) using all collected data |
| Clean, formatted answer | **Final Agent** | LLM (Groq) |
| Memory across requests | **PostgreSQL checkpointer** | Render-hosted Postgres |

---

## 🏗️ Architecture

![TripMate Architecture](Architecture.png)

The system has three layers:

1. **User input** — a travel request typed into the web UI.
2. **AI agents** — five LangGraph nodes run in a fixed sequence. The first three fetch live data through MCP tools; the last two use the LLM to reason over that data.
3. **Persistence and state** — a shared state object carries context between agents, and a PostgreSQL checkpointer saves it.

```
User ─► Flight ─► Hotel ─► Weather ─► Itinerary ─► Final ─► Answer
          │         │         │           │           │
     AviationStack  Tavily   Custom      Groq        Groq
        (MCP)       (MCP)  Weather(MCP)  LLM         LLM
          └─────────┴─────────┴───────────┴───────────┘
                  Shared State  +  PostgreSQL checkpoints
```

---

## 🔄 How a Request Flows End to End

1. The browser sends `POST /api/travel` with the message and an optional `thread_id` (stored in `localStorage` so the same browser keeps the same thread).
2. `app.py` calls `run_travel_agent()` in `backend.py`, which builds the initial state and calls `travel_graph.ainvoke(...)` with the `thread_id` as the checkpoint key.
3. LangGraph runs the nodes in order:
   - **`flight_agent`** → calls the AviationStack MCP tools `list_airports` and `list_airlines`, then asks the LLM to turn that raw data plus the user query into flight guidance. Errors are caught and written into `flight_results` instead of crashing the run.
   - **`hotel_agent`** → runs a Tavily search ("Best hotels for …") through the Tavily MCP.
   - **`weather_agent`** → asks the LLM to extract the destination city from the query (`extract_destination`), then calls the weather MCP's `get_current_weather` and `get_forecast`.
   - **`itinerary_agent`** → LLM prompt containing the query, flights, hotels and weather; produces a practical, budget-aware itinerary.
   - **`final_agent`** → LLM formats everything into the final sections: Trip Summary, Flights, Hotels, Weather, Day-by-Day Itinerary, Estimated Budget, Final Recommendations.
4. After each node, the `AsyncPostgresSaver` checkpointer stores the state in PostgreSQL.
5. The API returns the final answer plus the intermediate results; the UI renders the Markdown and offers **Copy** and **Download PDF**.

### Shared state (`TravelState`)

| Field | Purpose |
|-------|---------|
| `messages` | Conversation messages (appended with `operator.add`) |
| `user_query` | The original request |
| `flight_results` | Output of the Flight Agent |
| `hotel_results` | Output of the Hotel Agent |
| `weather_results` | Output of the Weather Agent |
| `itinerary` | Output of the Itinerary Agent |
| `llm_calls` | Counter of LLM/agent calls made |

---

## 🧰 Tech Stack

| Area | Technology |
|------|-----------|
| Agent orchestration | LangGraph, LangChain |
| LLM | Groq (`openai/gpt-oss-20b`) via `langchain-groq` |
| Tool protocol | Model Context Protocol (`mcp`, `langchain-mcp-adapters`) |
| Flight data | AviationStack MCP server (run with `uvx aviationstack-mcp`) |
| Hotel / web search | Tavily MCP (remote HTTP server) |
| Weather | Custom FastMCP server over the OpenWeather API |
| Persistence | PostgreSQL + `langgraph-checkpoint-postgres`, `psycopg` |
| Backend | FastAPI, Uvicorn, Jinja2 |
| Frontend | HTML, CSS, vanilla JS, `marked` (Markdown), `html2pdf.js` (PDF export) |
| Observability (optional) | LangSmith tracing |

---

## 📁 Project Structure

```
TripMate-Multi-Agent-AI-Travel-Planner-using-MCP/
├── app.py                         # FastAPI server and routes
├── backend.py                     # LangGraph agents, state, Postgres checkpointer
├── mcp_client.py                  # MCP client: Tavily, AviationStack, Weather connections
├── custom_weather_mcp_server.py   # Custom MCP server (OpenWeather) run over stdio
├── mcp_client_test.py             # Small script to list Tavily MCP tools
├── test.py                        # Command-line test harness for the agent (see limitations)
├── requirements.txt               # Pinned Python dependencies
├── .env_sample                    # Template for environment variables
├── Architecture.png               # Architecture diagram
├── templates/
│   └── index.html                 # Web UI page
└── static/
    ├── styles.css                 # UI styling
    └── scripts.js                 # UI logic: send request, render Markdown, copy, PDF
```

---

## 📚 File-by-File Guide

### `app.py` — web layer
Creates the FastAPI app, mounts `/static`, renders `templates/index.html`, and exposes the API. A **lifespan handler** opens the PostgreSQL-backed graph on startup (`initialize_travel_graph`) and closes it on shutdown (`close_travel_graph`). Routes: `/`, `POST /api/travel`, `/health`, `/favicon.ico`.

### `backend.py` — the brain
- Loads `.env`, builds the Groq `ChatGroq` model.
- Defines `TravelState` and the five agent functions.
- Builds the `StateGraph`: `START → flight → hotel → weather → itinerary → final → END`.
- `initialize_travel_graph()` connects to Postgres, runs `checkpointer.setup()` (creates the checkpoint tables), and compiles the graph with the checkpointer.
- `run_travel_agent()` is the single entry point used by the API.

### `mcp_client.py` — tool connections
Configures one `MultiServerMCPClient` with three servers:

| Server | Transport | How it runs |
|--------|-----------|-------------|
| `tavily` | HTTP | Remote `mcp.tavily.com` |
| `aviationstack` | stdio | Local process: `uvx aviationstack-mcp` |
| `weather` | stdio | Local process: `custom_weather_mcp_server.py` using the same Python interpreter |

Tools are loaded lazily on first use and cached in module globals. Exposes `tavily_mcp_search`, `aviation_mcp_call`, `weather_mcp_search`, `forecast_mcp_search`, and `extract_destination` (an LLM call that returns just the destination city).

### `custom_weather_mcp_server.py` — custom MCP server
A FastMCP server exposing two tools, `get_current_weather(city)` and `get_forecast(city)`, backed by OpenWeather. It is a good minimal example of writing your own MCP server.

### `templates/index.html`, `static/styles.css`, `static/scripts.js` — frontend
A single page with a prompt box, quick-prompt buttons (Japan, Dubai, Thailand, Global Flights), a result panel, and a loader. `scripts.js` posts to `/api/travel`, remembers the `thread_id` in `localStorage`, renders the answer with `marked`, and exports PDF with `html2pdf.js`.

### `mcp_client_test.py` / `test.py` — helpers
`mcp_client_test.py` lists the tools exposed by the Tavily MCP. `test.py` was a command-line harness for the agent (needs updating, see limitations).

---

## ⚙️ Setup and Installation

### Prerequisites
- Python 3.12
- A PostgreSQL database (the project was built against Render's hosted Postgres)
- [`uv`](https://docs.astral.sh/uv/) installed, because the AviationStack MCP server is launched with `uvx`
- API keys for Groq, Tavily, AviationStack and OpenWeather (see below)

### Steps

```bash
# 1. Clone
git clone https://github.com/kowshikch092/TripMate-Multi-Agent-AI-Travel-Planner-using-MCP.git
cd TripMate-Multi-Agent-AI-Travel-Planner-using-MCP

# 2. Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env_sample .env        # Windows: copy .env_sample .env
# then edit .env and fill in your own keys
```

---

## 🔐 Environment Variables

Create a `.env` file in the project root (never commit it — it is already in `.gitignore`).

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | ✅ | Groq API key for the LLM |
| `TAVILY_API_KEY` | ✅ | Tavily key for hotel / web search |
| `AVIATION_STACK_API_KEY` | ✅ | AviationStack key for flight data |
| `OPENWEATHER_API_KEY` | ✅ | OpenWeather key for the weather MCP server (**not in `.env_sample` — add it**) |
| `DATABASE_URL` | ✅ | PostgreSQL connection string; `sslmode=require` is appended automatically if missing |
| `DEFAULT_ORIGIN_IATA` | optional | Default departure airport code (e.g. `DAC`) |
| `LANGSMITH_TRACING`, `LANGSMITH_ENDPOINT`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | optional | LangSmith tracing |

Example (use your own values):

```env
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
AVIATION_STACK_API_KEY=your_aviationstack_key
OPENWEATHER_API_KEY=your_openweather_key
DATABASE_URL=postgresql://USER:PASSWORD@HOST:5432/DBNAME?sslmode=require
DEFAULT_ORIGIN_IATA=DAC
```

---

## ▶️ Running the App

```bash
python app.py
```

Open **http://127.0.0.1:8000**, type a request such as:

> *Plan a complete 7 days Japan trip from Bangladesh including flights, hotels and sightseeing under 2 lakhs.*

> ⚠️ Run it with the **virtual environment's** Python. Running with a different interpreter causes `ModuleNotFoundError: No module named 'mcp'`.

---

## 🔌 API Reference

### `GET /`
Serves the web UI.

### `POST /api/travel`
Request:
```json
{ "message": "Plan a 5 days Dubai trip from Dhaka", "thread_id": "optional-existing-thread" }
```
Success response:
```json
{
  "success": true,
  "thread_id": "user_ab12...",
  "answer": "# Trip Summary ... (Markdown)",
  "flight_results": "...",
  "hotel_results": "...",
  "itinerary": "...",
  "llm_calls": 4
}
```
Errors return `{ "success": false, "error": "..." }` with HTTP 400 (empty message) or 500.

### `GET /health`
Returns `{"status": "ok", "message": "AI Travel Planner API is running"}`.

---

## 🧠 Design Decisions

- **Multi-agent instead of one big prompt** — each agent has one job and one data source, which makes failures local and easy to debug.
- **MCP for every external tool** — tools are swappable without touching agent logic (e.g. replace the weather server by changing one entry in `mcp_client.py`).
- **Graceful degradation** — the Flight Agent catches errors and records them in state so the rest of the plan can still be generated.
- **Shared state** — later agents (Itinerary, Final) see everything earlier agents found.
- **Postgres checkpointing** — a `thread_id` identifies a session; state is stored outside the process so it survives restarts.
- **Lazy tool loading** — MCP servers are only started when first needed.

---

## 🚧 Known Limitations and Roadmap

Honest notes for future you (and contributors):

- **Sequential pipeline** — Flight, Hotel and Weather agents are independent and could run in parallel to cut latency.
- **Flight data is generic** — the Flight Agent lists airports and airlines; it does not yet search specific routes, dates or fares, so prices are not guaranteed.
- **`get_forecast` bug** — in `custom_weather_mcp_server.py` the `return` statement sits inside the `for` loop, so only the first forecast entry is returned. Un-indent it to return all five.
- **Tavily URL** — the URL in `mcp_client.py` mixes a literal `{TAVILY_API_KEY}` with a second query parameter; it should be a single f-string like the one in `mcp_client_test.py`.
- **`test.py` is outdated** — it imports `initialize_database_pool` / `close_database_pool`, which no longer exist in `backend.py`.
- **`/api/travel` response** omits `weather_results`, so the UI cannot show it separately.
- **No human approval step** — an earlier version supported approve/revise of the draft plan; the current version does not.
- **Ideas** — real booking links, currency conversion, user preferences stored long-term, streaming responses, Docker image, automated tests.

---

## 🩺 Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| `ModuleNotFoundError: No module named 'mcp'` | Wrong Python interpreter. Activate the venv or run `.\venv\Scripts\python.exe app.py`, and `pip install -r requirements.txt` |
| `'coroutine' object is not subscriptable` | An async function was called without `await` |
| `GROQ_API_KEY is missing` / `DATABASE_URL is missing` | `.env` not created or not filled in |
| `Travel graph is not initialized` | The app was not started through `app.py` (the lifespan hook opens the database connection) |
| `/static/... 404` | Template links must match the filenames `styles.css` and `scripts.js` |
| AviationStack tools not found | Install `uv` so `uvx aviationstack-mcp` can run; check `AVIATION_STACK_API_KEY` |
| `Could not resolve host: github.com` when pushing | Temporary network/DNS issue; retry |

---

## 👤 Author

**Kowshik** — [github.com/kowshikch092](https://github.com/kowshikch092)

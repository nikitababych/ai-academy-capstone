# AI Academy Capstone — Hotel Search RAG Agent

An AI-Agentic system that helps users find the perfect hotel using natural language queries, powered by RAG (Retrieval-Augmented Generation) with LangChain, ChromaDB, and a local Ollama LLM.

## Architecture

```
User Query → LangGraph ReAct Agent → Tool Selection → Vector DB / Structured Data → Self-Reflection → Response
```

### Components

| Component | Implementation |
|---|---|
| **Data Preparation** | 12 fake hotels with rich metadata (rooms, boards, amenities, descriptions) stored as JSON, chunked into Documents per hotel + per room |
| **Vector Store** | ChromaDB with HuggingFace `all-MiniLM-L6-v2` embeddings, with relevance-based filtering |
| **Agent** | LangGraph prebuilt ReAct agent (`create_react_agent`) with conversation memory |
| **Tools** | `search_hotels` (semantic), `get_hotel_details`, `compare_hotels`, `filter_hotels` |
| **Self-Reflection** | Agent re-evaluates tool results and decides whether to call more tools or answer |
| **Evaluation** | 5 test cases checking retrieval relevance against expected hotels |
| **LLM** | Ollama (default: `qwen2.5:7b`, configurable via `OLLAMA_MODEL` env var) |

## Setup

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Ensure Ollama is running with a model
ollama pull qwen2.5:7b
```

## Usage

```bash
# Full pipeline: ingest → evaluate → chat
python hotel_agent.py

# Individual commands
python hotel_agent.py ingest   # Only ingest data into vector DB
python hotel_agent.py eval     # Ingest + run evaluation
python hotel_agent.py chat     # Chat only (requires prior ingest)
```

### Example Queries

- "Find me a cheap all-inclusive beach hotel in Europe"
- "I want a romantic honeymoon hotel with amazing sunset views"
- "Compare the Maldives hotel with the Santorini one"
- "What rooms does Alpine Lodge have?"
- "Family hotel with kids club under 200 euros per night"
- "Tell me about hotels in Spain"

## Evaluation

The evaluation harness tests 10 queries against expected hotel matches:

| Query | Expected Hotels |
|---|---|
| Cheap beach holiday, all inclusive | Algarve Sun Beach, Costa del Sol |
| Romantic honeymoon with views | Santorini Breeze, Maldives Coral |
| Family hotel with kids club < €200 | Costa del Sol, Azure Shores, Tenerife |
| Luxury overwater villa with diving | Maldives Coral |
| Ski hotel in Alps with spa | Alpine Lodge |
| Traditional riad with cooking classes | Riad Amber Palace |
| Fjords in Norway with northern lights | Nordic Fjord Hotel |
| City break in Prague with castle views | Prague Castle View |
| 5-star in Croatia near old town | Dubrovnik Pearl |
| Lakeside Italy with fine dining | Lake Como Grand Villa |

## Project Structure

```
├── hotel_agent.py       # Main application (agent, tools, ingestion, evaluation)
├── data/
│   └── hotels.json      # Fake hotel dataset (12 hotels)
├── requirements.txt
├── README.md
└── chroma_hotel_db/     # Generated vector store (gitignored)
```

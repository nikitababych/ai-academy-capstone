"""
AI Academy Capstone — Hotel Search RAG Agent

An agentic AI system that:
1. Ingests hotel data into a ChromaDB vector store
2. Provides tool-based search, detail lookup, comparison, and recommendations
3. Uses LangGraph ReAct agent with self-reflection
4. Includes a simple evaluation harness
"""

import json, os, sys

# Force UTF-8 output on Windows
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

# ── Config ──────────────────────────────────────────────────────────────────

DATA_FILE = os.path.join(os.path.dirname(__file__) or ".", "data", "hotels.json")
CHROMA_DIR = os.path.join(os.path.dirname(__file__) or ".", "chroma_hotel_db")
COLLECTION = "hotels"
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# ── 1. Data Preparation & Ingestion ────────────────────────────────────────

def load_hotels() -> list[dict]:
    with open(DATA_FILE) as f:
        return json.load(f)


def hotel_to_documents(hotel: dict) -> list[Document]:
    """Convert one hotel dict into multiple Documents for richer retrieval."""
    meta = {
        "hotel_id": hotel["id"],
        "name": hotel["name"],
        "location": hotel["location"],
        "stars": hotel["stars"],
        "rating": hotel["rating"],
        "price": hotel["price_per_night_eur"],
    }

    # Main description document
    boards_str = ", ".join(hotel["boards"])
    amenities_str = ", ".join(hotel["amenities"])
    highlights_str = ", ".join(hotel["highlights"])
    main_text = (
        f"{hotel['name']} — {hotel['stars']}-star hotel in {hotel['location']}. "
        f"Rating: {hotel['rating']}/10. Price: €{hotel['price_per_night_eur']}/night. "
        f"Board options: {boards_str}. "
        f"{hotel['description']} "
        f"Highlights: {highlights_str}. "
        f"Amenities: {amenities_str}. "
        f"Distance to airport: {hotel['distance_to_airport_km']} km, "
        f"to city center: {hotel['distance_to_city_center_km']} km."
    )
    docs = [Document(page_content=main_text, metadata={**meta, "chunk": "overview"})]

    # One document per room type
    for room in hotel["rooms"]:
        room_text = (
            f"Room at {hotel['name']} ({hotel['location']}): {room['type']}. "
            f"{room['description']} Max guests: {room['max_guests']}."
        )
        docs.append(Document(page_content=room_text, metadata={**meta, "chunk": f"room:{room['type']}"}))

    return docs


def ingest() -> Chroma:
    """Build the vector store from hotel JSON data."""
    hotels = load_hotels()
    all_docs = []
    for h in hotels:
        all_docs.extend(hotel_to_documents(h))

    print(f"Ingesting {len(all_docs)} documents from {len(hotels)} hotels...")

    # Wipe old vector store completely
    import shutil
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    vs = Chroma.from_documents(all_docs, embeddings, persist_directory=CHROMA_DIR, collection_name=COLLECTION)
    print("Ingestion complete.")
    return vs


def get_vector_store() -> Chroma:
    return Chroma(persist_directory=CHROMA_DIR, collection_name=COLLECTION, embedding_function=embeddings)


# ── 2. Tools ────────────────────────────────────────────────────────────────

_hotels_cache: list[dict] | None = None

def _get_hotels() -> list[dict]:
    global _hotels_cache
    if _hotels_cache is None:
        _hotels_cache = load_hotels()
    return _hotels_cache


@tool
def search_hotels(query: str) -> str:
    """Search hotels by natural language query. Use this to find hotels matching a description, location, budget, amenity, board type, or any preference."""
    vs = get_vector_store()
    results = vs.similarity_search_with_score(query, k=10)
    if not results:
        return "No hotels found matching your query."

    # Deduplicate by hotel id, keep best score
    seen = {}
    for doc, score in results:
        hid = doc.metadata["hotel_id"]
        if hid not in seen or score < seen[hid][1]:
            seen[hid] = (doc, score)

    # Keep only the top 5 most relevant, drop anything too far off
    ranked = sorted(seen.values(), key=lambda x: x[1])[:5]
    # Filter out results significantly worse than the best match
    best_score = ranked[0][1]
    filtered = [(doc, score) for doc, score in ranked if score < best_score + 0.08]
    if not filtered:
        return "No hotels found matching your query."

    lines = []
    for doc, score in sorted(filtered, key=lambda x: x[1]):
        m = doc.metadata
        lines.append(
            f"• {m['name']} ({m['location']}) — {m['stars']}★, rating {m['rating']}/10, "
            f"€{m['price']}/night"
        )
    return "SUCCESS: Found " + str(len(filtered)) + " hotel(s) in our database. Present ALL of them to the user:\n" + "\n".join(lines)


@tool
def get_hotel_details(hotel_name: str) -> str:
    """Get full details for a specific hotel by name (or partial name). Use this when the user wants to know everything about a particular hotel."""
    hotels = _get_hotels()
    name_lower = hotel_name.lower()
    match = next((h for h in hotels if name_lower in h["name"].lower()), None)
    if not match:
        return f"Hotel '{hotel_name}' not found. Try search_hotels to find available hotels."

    rooms = "\n".join(
        f"  - {r['type']}: {r['description']} (max {r['max_guests']} guests)"
        for r in match["rooms"]
    )
    return (
        f"Hotel: {match['name']}\n"
        f"Location: {match['location']}\n"
        f"Stars: {match['stars']}★  |  Rating: {match['rating']}/10\n"
        f"Price: €{match['price_per_night_eur']}/night\n"
        f"Boards: {', '.join(match['boards'])}\n"
        f"Description: {match['description']}\n"
        f"Highlights: {', '.join(match['highlights'])}\n"
        f"Amenities: {', '.join(match['amenities'])}\n"
        f"Rooms:\n{rooms}\n"
        f"Airport: {match['distance_to_airport_km']} km  |  City center: {match['distance_to_city_center_km']} km"
    )


@tool
def compare_hotels(hotel_names: str) -> str:
    """Compare two or more hotels side by side. Provide comma-separated hotel names (or partial names)."""
    hotels = _get_hotels()
    names = [n.strip() for n in hotel_names.split(",")]
    matched = []
    for name in names:
        nl = name.lower()
        m = next((h for h in hotels if nl in h["name"].lower()), None)
        if m:
            matched.append(m)

    if len(matched) < 2:
        return "Could not find enough hotels to compare. Please provide at least two valid hotel names separated by commas."

    header = f"{'':30} | " + " | ".join(f"{h['name'][:20]:20}" for h in matched)
    rows = [
        ("Location", [h["location"] for h in matched]),
        ("Stars", [f"{h['stars']}★" for h in matched]),
        ("Rating", [f"{h['rating']}/10" for h in matched]),
        ("Price/night", [f"€{h['price_per_night_eur']}" for h in matched]),
        ("Boards", [", ".join(h["boards"]) for h in matched]),
        ("Highlights", [", ".join(h["highlights"][:2]) for h in matched]),
    ]
    lines = [header]
    for label, vals in rows:
        lines.append(f"{label:30} | " + " | ".join(f"{v:20}" for v in vals))
    return "\n".join(lines)


@tool
def filter_hotels(max_price: int = 999, min_stars: int = 1, min_rating: float = 0.0, board: str = "") -> str:
    """Filter hotels by price, stars, rating, or board type. All parameters are optional."""
    hotels = _get_hotels()
    results = [
        h for h in hotels
        if h["price_per_night_eur"] <= max_price
        and h["stars"] >= min_stars
        and h["rating"] >= min_rating
        and (not board or any(board.lower() in b.lower() for b in h["boards"]))
    ]
    if not results:
        return "No hotels match those filters."
    results.sort(key=lambda h: h["rating"], reverse=True)
    lines = [
        f"• {h['name']} ({h['location']}) — {h['stars']}★, {h['rating']}/10, €{h['price_per_night_eur']}/night, boards: {', '.join(h['boards'])}"
        for h in results
    ]
    return f"Found {len(results)} hotel(s):\n" + "\n".join(lines)


# ── 3. Agent with Self-Reflection ──────────────────────────────────────────

SYSTEM_PROMPT = """You are a hotel search assistant. You MUST ONLY use information returned by your tools. NEVER use your own knowledge about hotels, locations, or travel.

Rules:
- ALWAYS call a tool before answering any hotel-related question.
- ONLY mention hotels, prices, ratings, and details that appear in tool results.
- Do NOT invent, assume, or supplement with information not in the tool output.
- When a tool returns results starting with "SUCCESS", those ARE matching hotels. Present them directly. NEVER say "no results" or "couldn't find" when the tool returned SUCCESS.
- After receiving tool results, summarize them clearly with hotel names, prices, ratings, and key features.
- If results seem incomplete, call another tool to gather more info.
- If the user's request is ambiguous, ask a clarifying question.
- Only say "no matching hotels" if the tool literally returns "No hotels found".
"""

tools = [search_hotels, get_hotel_details, compare_hotels, filter_hotels]


def build_agent(model_name: str = OLLAMA_MODEL):
    llm = ChatOllama(model=model_name, temperature=0)
    return create_react_agent(llm, tools, prompt=SYSTEM_PROMPT)


# ── 4. Evaluation ──────────────────────────────────────────────────────────

EVAL_CASES = [
    {
        "query": "I want a cheap beach holiday in Europe with all inclusive",
        "expected_hotels": ["Algarve Sun Beach", "Costa del Sol"],
        "expected_keywords": ["all inclusive", "beach"],
    },
    {
        "query": "Romantic hotel for a honeymoon with amazing views",
        "expected_hotels": ["Santorini Breeze", "Maldives Coral"],
        "expected_keywords": ["romantic", "views", "honeymoon"],
    },
    {
        "query": "Family hotel with kids club and water slides under 200 euros",
        "expected_hotels": ["Costa del Sol", "Azure Shores", "Tenerife"],
        "expected_keywords": ["family", "kids"],
    },
    {
        "query": "Luxury overwater villa with diving",
        "expected_hotels": ["Maldives Coral"],
        "expected_keywords": ["overwater", "diving"],
    },
    {
        "query": "Ski hotel in the Alps with spa",
        "expected_hotels": ["Alpine Lodge"],
        "expected_keywords": ["ski", "spa", "Alps"],
    },
    {
        "query": "Traditional riad in Morocco with cooking classes",
        "expected_hotels": ["Riad Amber Palace"],
        "expected_keywords": ["riad", "cooking", "Marrakech"],
    },
    {
        "query": "Hotel near fjords in Norway with northern lights",
        "expected_hotels": ["Nordic Fjord Hotel"],
        "expected_keywords": ["fjord", "northern lights"],
    },
    {
        "query": "City break hotel in Prague with castle views",
        "expected_hotels": ["Prague Castle View"],
        "expected_keywords": ["Prague", "castle"],
    },
    {
        "query": "5-star hotel in Croatia near old town",
        "expected_hotels": ["Dubrovnik Pearl"],
        "expected_keywords": ["Dubrovnik", "old town"],
    },
    {
        "query": "Lakeside hotel in Italy with fine dining",
        "expected_hotels": ["Lake Como Grand Villa"],
        "expected_keywords": ["lake", "Italy", "dining"],
    },
]


def evaluate():
    """Run evaluation: check that search_hotels returns relevant results for known queries."""
    print("\n=== Evaluation ===\n")
    total, passed = 0, 0

    for case in EVAL_CASES:
        total += 1
        result = search_hotels.invoke({"query": case["query"]})
        result_lower = result.lower()

        # Check if at least one expected hotel appears
        hotel_hit = any(h.lower() in result_lower for h in case["expected_hotels"])
        # Check if keywords from the query domain appear in results
        keyword_hit = any(k.lower() in result_lower for k in case["expected_keywords"])

        ok = hotel_hit  # primary criterion
        if ok:
            passed += 1

        status = "PASS" if ok else "FAIL"
        print(f"{status} | Query: \"{case['query']}\"")
        print(f"       Expected hotels: {case['expected_hotels']}")
        print(f"       Hotel found: {hotel_hit} | Keyword found: {keyword_hit}")
        print(f"       Result preview: {result[:150]}...")
        print()

    pct = (passed / total * 100) if total else 0
    print(f"Score: {passed}/{total} ({pct:.0f}%)\n")


# ── 5. Interactive Chat ────────────────────────────────────────────────────

def chat():
    agent = build_agent()
    print("\nHotel Search Agent ready. Type 'quit' to exit.\n")
    history = []

    while True:
        question = input("You: ").strip()
        if not question or question.lower() in ("quit", "exit"):
            break

        history.append(HumanMessage(content=question))
        result = agent.invoke({"messages": history})
        history = result["messages"]
        # Print the last AI message
        for msg in reversed(history):
            if msg.type == "ai" and msg.content:
                print(f"\nAssistant: {msg.content}\n")
                break


# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"

    if cmd == "ingest":
        ingest()
    elif cmd == "chat":
        chat()
    elif cmd == "eval":
        ingest()
        evaluate()
    else:  # "all" — ingest + eval + chat
        ingest()
        evaluate()
        chat()

# Multi-Agent Research Assistant

[![CI](https://github.com/Suyash19-tech/Research-Assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Suyash19-tech/Research-Assistant/actions/workflows/ci.yml)

A production-quality Multi-Agent Research Assistant using LangGraph, LangChain, Llama-3 (Groq) / Gemini API, ChromaDB, and FastAPI.

## Overview
This system uses a multi-agent architecture (Planner, Researcher, Reviewer) to answer complex research questions. It plans the research, gathers/retrieves relevant information via RAG and web search (Tavily), reviews findings, and produces a high-quality final answer.

## Project Structure
- `app/api`: FastAPI routes and endpoints.
- `app/agents`: Definitions of individual AI agents (Planner, Researcher, Reviewer).
- `app/graph`: LangGraph workflow definitions combining the agents.
- `app/rag`: Retrieval-Augmented Generation logic (ChromaDB).
- `app/memory`: Session management and contextual query rewriting.
- `app/services`: Business logic and external service integrations.
- `frontend/`: Streamlit UI for user interaction.

## Setup

1. **Clone the repository**
   ```bash
   git clone <repo_url>
   cd "Research Assistant"
   ```

2. **Create a virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   pip install -r frontend/requirements.txt
   ```

4. **Environment Variables**
   Create a `.env` file in the root directory. You can copy the template:
   ```bash
   cp .env.example .env
   ```
   Add your API keys to the `.env` file (e.g. `GROQ_API_KEY`, `TAVILY_API_KEY`).

## Running the Application

### 1. Start the Backend API
Run the FastAPI server from the root directory:
```bash
source venv/bin/activate
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
The API documentation will be available at `http://localhost:8000/docs`.

### 2. Start the Frontend UI (Step 9)
In a new terminal window, activate the environment and run Streamlit:
```bash
source venv/bin/activate
streamlit run frontend/app.py
```
The UI will open in your browser at `http://localhost:8501`.

## Core Features

### Multi-Agent Workflow
The core application runs a multi-agent workflow using LangGraph. This workflow is **adaptive**, meaning it loops to refine research based on critique:
1. **Planner**: Converts the user's research query into 3-5 focused search tasks.
2. **Researcher**: Executes real-time web searches via the Tavily API, and semantic document retrieval via ChromaDB. 
3. **Reviewer**: Evaluates the findings against the retrieved sources. If the research is insufficient, the Reviewer provides specific feedback and triggers another targeted search loop.
4. **Final Answer**: Synthesizes the final output, providing inline citations backed by real source metadata (`[S1]` for Web, `[D1]` for Documents).

### Conversation Memory
The API supports conversation memory via an optional `session_id`. Follow-up queries are automatically rewritten by an LLM contextualizer before being passed to the Planner, preserving strict prompt bounds.

### Document Ingestion (RAG)
The system supports uploading documents (`.txt`, `.md`, `.pdf`, `.docx`) to be indexed and semantically retrieved later. Embeddings run locally using the `sentence-transformers/all-MiniLM-L6-v2` model. Vectors are persisted locally in `data/chroma`.

## Testing

```bash
# Run unit tests
pytest tests/ -v
```

## Job-Matching Mode

`POST /api/v1/jobs/match` turns a free-text message ("I want LLM agents work, remote, never gambling") into a structured profile that persists per `session_id`, then:
1. semantic search over job postings (MiniLM embeddings + ChromaDB),
2. hard-filters anything carrying a tag the person said they'd never take,
3. LLM-reranks the shortlist and writes a one-sentence reason per match (invented job IDs are discarded).

Two data sources (`JOBS_SOURCE`): `sample` (24 hand-written postings used by the tests and eval) and `live` (real postings from the public Remotive and Arbeitnow feeds, refreshed with `python -m app.jobs.ingest`; never-take tags are detected by keyword rules). The Streamlit page `frontend/pages/1_Job_Matcher.py` shows matches with reasons and collects 👍/👎, logged to `data/feedback.jsonl`; `GET /api/v1/jobs/feedback/summary` reports the helpful rate by rank from real ratings.
Note: the public feeds skew to Europe/US roles; matching does not yet weight location.

Eval (`python -m tests.evaluation.job_eval`, 6 hand-labelled profiles) vs plain semantic search: precision@3 0.56 → 0.72, recall@5 0.89 → 0.94, never-take violations 67% → 0%.

## Docker

```bash
docker compose up --build   # API on :8000, Streamlit UI on :8501 (needs .env)
```

## Evaluation

Full results and limitations: [`evals/RESULTS.md`](evals/RESULTS.md). Scripts:

| Script | What it measures |
|---|---|
| `python -m evals.persona_eval --n 76` | Person → job matching on synthetic personas over real postings: BM25 vs embeddings vs constraint filter vs LLM rerank (recall@5, MRR, never-take violations) |
| `python -m evals.shortlist_eval --llm 20` | Role → candidate shortlisting on a public labelled resume/JD dataset (NDCG@5, AUC) |
| `python -m evals.faithfulness --judge 76` | LLM-judge check that match reasons only state supported facts; `--agreement` calibrates it against your own labels |
| `python -m evals.load.load_test` / `k6 run evals/load/k6_match.js` | Backend throughput and latency with the LLM stubbed (`LLM_PROVIDER=stub`) |

Headline findings: keyword search is negation-blind (for 42% of personas BM25's top 5 included a job they said they'd never take; 0% after constraint extraction); embeddings beat BM25 for shortlisting (NDCG@5 0.65 → 0.77); the LLM rerank's ranking gain was not statistically significant at ~2.6K tokens per role; 64% of match reasons were fully supported, which is the next thing to fix.

# memory-in-llms

A small, notebook-based project exploring **Long-Term Memory (LTM)** and **Short-Term Memory (STM)** patterns for LLM applications—implemented with **LangGraph** and **LangChain**.

It covers:
- STM with LangGraph checkpointing + thread IDs
- LTM using LangGraph stores (in-memory and Postgres persistence)
- A “merge” workflow: **write memories** then **read memories** to personalize responses
- Self-RAG-style routing (direct vs retrieval vs web fallback) using business/policy documents in `docs/`

---

## Repo layout

- `1_stm.ipynb` – Basic STM via `StateGraph(MessagesState)`
- `2_stm_persistence.ipynb` – Persistence using checkpointing (thread_id)
- `3_stm_trimming.ipynb` – Trimming strategies (reduce context length)
- `4_stm_deletion.ipynb` – Deletion strategies
- `5_stm_summarization.ipynb` – Summarization-based STM
- `6_ltm_basics.ipynb` – Basic LTM store usage (`InMemoryStore` + retrieval/search)
- `7_ltm_implementation.ipynb` – LTM read-only personalization + writing memories (with/without duplication)
- `8_ltm_postgres.ipynb` – Persistent LTM using `PostgresStore`
- `self_rag_step1.ipynb` … `self_rag_step7.ipynb` – Self-RAG style pipelines and routing
- `self_rag_web.ipynb` – Adds a web-search fallback loop
- `ShortTermMemory.ipynb` – End-to-end STM example with checkpointing concepts
- `docker-compose.yml` – Local Postgres for persistent LTM
- `docs/` – Example business documents used for RAG

---

## Requirements / environment

These notebooks use (directly inside notebook cells):
- `langgraph`
- `langchain`
- `langchain-openai`
- `langchain-community`
- `langchain-text-splitters`
- `langchain-core`
- `faiss-cpu` (via LangChain FAISS wrapper)
- `pydantic`
- `python-dotenv`

You will also need an OpenAI API key for the LLM/embeddings calls (load via `.env` using `python-dotenv`).

---

## Postgres-backed LTM (persistent)

`docker-compose.yml` starts Postgres for `8_ltm_postgres.ipynb`.

### 1) Start Postgres

```bash
docker compose up -d
```

### 2) Run `8_ltm_postgres.ipynb`

That notebook uses a `PostgresStore` connection string of the form:

- `postgresql://postgres:postgres@localhost:5442/postgres?sslmode=disable`

The notebook also demonstrates calling `store.setup()` once before use.

---

## How to run the notebooks

Open any `*.ipynb` in VS Code/Jupyter and run cells top-to-bottom.

When using memory personalization examples, pass a stable identifier in the graph config, e.g.:

```python
config = {"configurable": {"user_id": "u1"}}
```

---

## Notes on the memory workflows

### STM (Short-Term Memory)
- Implemented as the conversation state inside a `StateGraph`.
- Persistence can be achieved via checkpointing keyed by `thread_id`.
- Trimming/summarization/deletion examples show ways to keep context bounded.

### LTM (Long-Term Memory)
- Implemented with LangGraph stores:
  - `InMemoryStore` for ephemeral demos
  - `PostgresStore` for persistence
- Memories are stored as **atomic user facts** and later retrieved via store search.
- `7_ltm_implementation.ipynb` includes a pattern to avoid duplicates by asking the model to mark whether an extracted memory is new.

---

## License

See `LICENSE`.


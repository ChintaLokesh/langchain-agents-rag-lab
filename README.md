# LangChain Agents & RAG Lab

**Repository:** https://github.com/ChintaLokesh/langchain-agents-rag-lab

## Aim of This Project

The aim of this project is to learn and demonstrate how **ReAct AI Agents** and **Retrieval-Augmented Generation (RAG)** work step by step:

1. **ReAct Agents from Scratch (`create_agent_from_scratch/`)** — building single-turn and multi-turn ReAct loops directly with the `google-genai` SDK (`gemini-3.6-flash`) and `TavilySearch`, progressing from SDK-managed chat memory to manual conversation history.
2. **RAG (`RAG/`)** — implementing both keyword-based document search (**TF-IDF + cosine similarity**) and vector-based RAG (**Pinecone + Gemini + LCEL**).

---

## ReAct Agents from Scratch (`create_agent_from_scratch/`)

Custom ReAct (Thought → Action → Observation → Final Answer) agents built directly with the `google-genai` SDK (`gemini-3.6-flash`), `stop_sequences=['Observation:']`, regex response parsing (`parse_response`), and `TavilySearch` for real-time lookup.

### Flow Diagrams

**ReAct Loop (shared across all 3 scripts):**

```mermaid
flowchart TD
    Q["User Question"] --> LLM["Gemini (gemini-3.6-flash)"]
    LLM --> Parse["parse_response()"]
    Parse -->|"Final Answer"| Out["Return final_answer"]
    Parse -->|"error"| Err["Return parse error"]
    Parse -->|"Action + Action Input"| Check{"Tool in TOOLS?"}
    Check -->|"Yes"| Tool["Run TavilySearch tool"]
    Check -->|"No"| Missing["Tool not available msg"]
    Tool --> Obs["Observation"]
    Missing --> Obs
    Obs -->|"Next iteration (up to MAX_ITERATIONS = 10)"| LLM
```

**Memory Progression (v1 vs v2):**

```mermaid
flowchart LR
    subgraph V1["agent_with_memory_version1.py (SDK-managed)"]
        U1["User Question"] --> C1["chat.send_message()"]
        C1 --> S1["Chat object stores full history internally"]
    end

    subgraph V2["agent_with_memory_version2.py (Manual history)"]
        U2["User Question"] --> H2["history (Q & Final Answer only)"]
        H2 -->|"list(history) copy"| T2["turn_messages (includes Thought/Action/Observation)"]
        T2 --> G2["models.generate_content()"]
        G2 -->|"Final Answer saved back"| H2
    end
```

### Files

1. **`create_agent_from_scratch/agent.py`** — **Single-turn ReAct agent**
   - Creates a chat session inside `run_agent(question)` using `client_obj.chats.create(...)`.
   - Defines the `get_temperature` tool (backed by `TavilySearch`) and runs a loop up to `MAX_ITERATIONS = 10`.
   - Executes a single built-in query (`"what is the climate in chennai now"`) and prints the final answer.

2. **`create_agent_from_scratch/agent_with_memory_version1.py`** — **Multi-turn agent (SDK-managed memory)**
   - Extracts chat creation into `create_chat()` and passes the `chat` object into `run_agent(question, chat)` so the `google-genai` `Chat` object maintains conversation history automatically across turns.
   - Uses the `get_temperature` tool (`TavilySearch`).
   - Runs an interactive CLI loop (`You: `); enter `exit` to quit.

3. **`create_agent_from_scratch/agent_with_memory_version2.py`** — **Multi-turn agent (manual history)**
   - Manages conversation memory explicitly as a Python `history` list of `types.Content` objects via `add_message(history, role, text)` and calls `client_obj.models.generate_content(...)`.
   - Uses a per-turn copy (`turn_messages = list(history)`) for intermediate `Thought`/`Action`/`Observation` steps so only the user question and final answer are persisted in `history`.
   - Uses the `get_real_time_answer_to_user_input` tool (`TavilySearch`).
   - Runs an interactive CLI loop (`You: `); enter `exit`, `quit`, or `q` to quit.

---

## RAG (`RAG/`)

### 1. TF-IDF Document Search (`RAG/tf_idf_search.py`)

A Python implementation of keyword-based document search using **TF-IDF (Term Frequency–Inverse Document Frequency)** and **cosine similarity** with `scikit-learn`.

- **Document Loading** — Imports `get_document_info()` from `utilities/utils.py`, which recursively reads all Markdown (`.md`) files from `docs/`.
- **Vectorization** — Converts loaded documents into a TF-IDF matrix using `TfidfVectorizer`.
- **Similarity Search** — Transforms incoming queries into TF-IDF vectors, computes `cosine_similarity` against the document matrix, and returns the top 3 matching documents with similarity scores.
- **Example Queries Included:** `remote work policy`, `health insurance`, `pet policy`.

**Document corpus (`docs/`):**
- `docs/customer-faqs/general-faqa.md`
- `docs/employee-handbook/benifits-overview.md`
- `docs/employee-handbook/pet-policy.md`
- `docs/employee-handbook/remote-work-policy.md`

### 2. Pinecone Vector RAG (`RAG/ingestion.py` & `RAG/main.py`)

- **`RAG/ingestion.py`** — Loads `RAG/mediumblog.txt` using `UnstructuredLoader`, splits it into chunks (`CharacterTextSplitter`, `chunk_size=1000`), generates embeddings with `GoogleGenerativeAIEmbeddings(model="text-embedding-004")`, and stores them in Pinecone (`INDEX_NAME`).
- **`RAG/main.py`** — Queries the Pinecone index (`k=3`) and compares three approaches using `ChatGoogleGenerativeAI(model="gemini-2.5-flash")`:
  0. Raw LLM invocation (no RAG)
  1. Manual retrieval chain (without LCEL)
  2. LCEL retrieval chain (`RunnablePassthrough` + `|` pipe operator + `StrOutputParser`)

---

## Setup & Run

Follow these steps from a fresh machine to run the `create_agent_from_scratch/` and `RAG/` scripts.

### Step 1: Check prerequisites

- **Python 3.14+** (matching `requires-python = ">=3.14"` in `pyproject.toml`)
- **Git**
- **`uv`** *(recommended)* — or standard `venv` + `pip`

### Step 2: Clone the repository

    git clone https://github.com/ChintaLokesh/langchain-agents-rag-lab.git
    cd langchain-agents-rag-lab

### Step 3: Create a virtual environment & install dependencies

**Option A — Using `uv` (recommended):**

    uv sync

*(Make sure `google-genai` and `langchain-tavily` are listed in `pyproject.toml` when running `create_agent_from_scratch/`.)*

**Option B — Using `venv` + `pip`:**

Create and activate the virtual environment:

- **Windows (PowerShell):**

      python -m venv .venv
      .\.venv\Scripts\Activate.ps1

- **macOS / Linux:**

      python3 -m venv .venv
      source .venv/bin/activate

Install the required packages:

    pip install python-dotenv google-genai langchain-tavily scikit-learn langchain-core langchain-google-genai langchain-pinecone langchain-text-splitters langchain-unstructured

### Step 4: Create your `.env` file

Create a `.env` file in the **project root** (`langchain-agents-rag-lab/.env`) with the keys needed for the scripts you run:

```env
GEMINI_API_KEY=your_gemini_api_key
GOOGLE_API_KEY=your_gemini_api_key
TAVILY_API_KEY=your_tavily_api_key
PINECONE_API_KEY=your_pinecone_api_key
INDEX_NAME=your_pinecone_index_name
```

| Variable | Used By |
| --- | --- |
| `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `create_agent_from_scratch/*.py`, `RAG/ingestion.py`, `RAG/main.py` |
| `TAVILY_API_KEY` | `create_agent_from_scratch/*.py` |
| `PINECONE_API_KEY`, `INDEX_NAME` | `RAG/ingestion.py`, `RAG/main.py` |

*(No API keys are needed for `RAG/tf_idf_search.py`. Never commit `.env` — it is already listed in `.gitignore`.)*

### Step 5: Verify the setup (no API keys required)

    python RAG/tf_idf_search.py

### Step 6: Run the scripts

#### `create_agent_from_scratch/`

| File | Description | Command |
| --- | --- | --- |
| `create_agent_from_scratch/agent.py` | Single-turn ReAct agent (`chats.create` + `TavilySearch`) | `python create_agent_from_scratch/agent.py` |
| `create_agent_from_scratch/agent_with_memory_version1.py` | Multi-turn ReAct agent with SDK-managed `Chat` memory (type `exit` to quit) | `python create_agent_from_scratch/agent_with_memory_version1.py` |
| `create_agent_from_scratch/agent_with_memory_version2.py` | Multi-turn ReAct agent with manual `history` list + `turn_messages` copy (type `exit`, `quit`, or `q` to quit) | `python create_agent_from_scratch/agent_with_memory_version2.py` |

#### `RAG/`

*(For Pinecone RAG, create a Pinecone index for `text-embedding-004` embeddings, set `INDEX_NAME` in `.env`, and run `ingestion.py` from inside `RAG/` once before running `main.py`.)*

| File | Description | Command |
| --- | --- | --- |
| `RAG/tf_idf_search.py` | Keyword-based TF-IDF + cosine similarity search over `docs/` | `python RAG/tf_idf_search.py` |
| `RAG/ingestion.py` | Ingests `RAG/mediumblog.txt` into Pinecone (run from `RAG/` due to relative path) | `cd RAG && python ingestion.py` |
| `RAG/main.py` | Compares raw LLM call, manual retrieval chain, and LCEL retrieval chain | `python RAG/main.py` |

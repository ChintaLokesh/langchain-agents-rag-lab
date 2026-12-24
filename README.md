# LangChain Agents & RAG Lab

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

### Prerequisites & Run

Ensure your `.env` file provides your Gemini API key (e.g., `GEMINI_API_KEY` or `GOOGLE_API_KEY`) and `TAVILY_API_KEY`, and that `google-genai`, `langchain-tavily`, and `python-dotenv` are installed.

    python create_agent_from_scratch/agent.py
    python create_agent_from_scratch/agent_with_memory_version1.py
    python create_agent_from_scratch/agent_with_memory_version2.py

---

## TF-IDF Document Search
                                                                                                                                                                                                                             
A Python implementation of keyword-based document search using **TF-IDF (Term Frequency–Inverse Document Frequency)** and **cosine similarity** with `scikit-learn`.                                                         
                                                                                                                                                                                                                             
**Repository:** https://github.com/ChintaLokesh/langchain-agents-rag-lab                                                                                                                                                     
                                                                                                                                                                                                                             
## How It Works                                                                                                                                                                                                              
                                                                                                                                                                                                                             
1. **Document Loading (`utilities/utils.py`)** — Recursively reads all Markdown (`.md`) files from the `docs/` directory.                                                                                                    
2. **Vectorization (`RAG/tf_idf_search.py`)** — Converts loaded documents into a TF-IDF matrix using `TfidfVectorizer`.                                                                                                      
3. **Similarity Search** — Transforms incoming queries into TF-IDF vectors, computes `cosine_similarity` against the document matrix, and returns the top 3 matching documents with similarity scores.                       
                                                                                                                                                                                                                             
## Project Structure                                                                                                                                                                                                         
                                                                                                                                                                                                                             
- `docs/customer-faqs/general-faqa.md`                                                                                                                                                                                       
- `docs/employee-handbook/benifits-overview.md`                                                                                                                                                                              
- `docs/employee-handbook/pet-policy.md`                                                                                                                                                                                     
- `docs/employee-handbook/remote-work-policy.md`                                                                                                                                                                             
- `utilities/utils.py`                                                                                                                                                                                                       
- `RAG/tf_idf_search.py`                                                                                                                                                                                                     
                                                                                                                                                                                                                             
## Setup & Run                                                                                                                                                                                                               
                                                                                                                                                                                                                             
### Install dependencies                                                                                                                                                                                                     
                                                                                                                                                                                                                             
Using `uv`:                                                                                                                                                                                                                  
                                                                                                                                                                                                                             
    uv add scikit-learn                                                                                                                                                                                                      
                                                                                                                                                                                                                             
Or with `pip`:                                                                                                                                                                                                               
                                                                                                                                                                                                                             
    pip install scikit-learn                                                                                                                                                                                                 
                                                                                                                                                                                                                             
### Run the search script                                                                                                                                                                                                    
                                                                                                                                                                                                                             
    python RAG/tf_idf_search.py                                                                                                                                                                                              
                                                                                                                                                                                                                             
### Example Queries Included                                                                                                                                                                                                 
                                                                                                                                                                                                                             
- `remote work policy`                                                                                                                                                                                                       
- `health insurance`                                                                                                                                                                                                         
- `pet policy`  
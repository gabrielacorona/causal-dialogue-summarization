# Technical Specification: Caching System & Causal Chain Preservation

This document provides a comprehensive technical overview of the engineering infrastructure built to support dialogue summarization experiments, focusing on the **Persistent Disk Caching System** and the **Causal Chain Dialogue Graph Generation**.

---

## 1. The Persistent Disk Caching System

Running extensive downstream sweeps across long transcripts is expensive and susceptible to network issues. To address this, the pipeline implements a rigorous, persistent disk-caching mechanism.

### How Caching Works
* **Stable Prompt Hashing**: Every API call is uniquely identified by hashing a key composed of:
  1. The model name (e.g., `gpt-5.4-mini`).
  2. The system prompt.
  3. The user prompt.
  4. Completion options (e.g., `max_tokens`, `temperature`, `response_format`).
* **Key Generation**: The parameters are formatted as a stable string and hashed using MD5 to generate a unique 32-character key.
* **Disk Persistence**: Cache files are saved as individual JSON files inside the `.api_cache/` directory inside the pipeline workspace:
  ```text
  .api_cache/
    ├── 3a7f8b9c0d1e2f3a4b5c6d7e8f9a0b1c.json
    └── 9f8e7d6c5b4a3f2e1d0c9b8a7f6e5d4c.json
  ```
* **Cache Hits & Misses**: Before executing any network request to OpenAI or DeepSeek, the orchestrator checks if the hash key exists on disk:
  * **Hit**: The cached JSON payload is read and returned instantly (0ms latency, $0 API cost).
  * **Miss**: The API call is executed, and the output is immediately written to disk before returning.

### API Resilience & Retry Policies
To prevent partial pipeline failures from corrupting caches or losing progress, the system includes:
* **Thread-Safe parallel processing**: Leverages thread pools (`ThreadPoolExecutor`) to dispatch multiple parallel graph extractions or filters safely.
* **Exponential Backoff & Jitter**: If the API returns rate limit errors (HTTP 429), the system backs off progressively:
  * Standard completions: retries after $20 \times (attempt + 1)$ seconds.
  * Speech-act filters: retries after $5 \times (attempt + 1)$ seconds.
* **Cache Integrity Guarantee**: If a fatal error occurs mid-run, all previously completed steps remain cached on disk, meaning a rerun will pick up exactly where it left off without redundant API calls.

---

## 2. Dialogue Graph & Causal JSON File Construction

To evaluate how well summaries preserve cause-and-effect, we first map the raw dialogue transcript into a structured **Causal Dialogue Event Graph**. This graph acts as the ground truth.

```mermaid
flowchart TD
    T[Raw Transcript JSON] --> PhaseA[Phase A: Narrative Event Extraction]
    PhaseA --> PhaseB[Phase B': Forward Direct Causation]
    PhaseA --> PhaseC[Phase C: Adjacent Turn Analysis]
    PhaseA --> PhaseD[Phase D: Same-Character Thread Recovery]
    PhaseB & PhaseC & PhaseD --> Union[Combine Candidate Links]
    Union --> Filter[Speech-Act Filter step1c]
    Filter --> Final[Filtered Dialogue Event Graph]
```

### The 4-Phase Construction Pipeline

The construction process is a **sequential pipeline** (a series of execution steps) rather than a list of examples. **Phase A** must execute first to establish the event nodes, which then act as the input for the parallel linking mechanisms in **Phases B', C, and D**:

#### Phase A: Narrative Event Extraction
* **Goal**: Chunk the raw transcript chronologically into discrete narrative events.
* **Output**: A series of event nodes, each possessing:
  * A unique ID (`event_001`, etc.).
  * Speaker and participants.
  * Chronological start and end turn indices.
  * Detailed event description.

#### Phase B': Forward Direct Causal Mapping (`fwd20`) — Local Scope
* **Goal**: Propose causal connections within a medium-range local sliding window of $20$ turns.
* **Scope**: Focuses on narrative event sequencing within a single conversation thread or scene.
* **Execution**: The LLM reviews a window of events and proposes directed edges where one event directly enables, triggers, or causes a subsequent event. Crucially, the LLM must write an explicit **causal rationale/reason** explaining *why* the causation exists.
* **Example**: A character draws a map $\rightarrow$ another character reads the map to locate a trapdoor $15$ turns later.

#### Phase C: Adjacent Turn Causal Analysis — Adjacent Scope
* **Goal**: Capture rapid, immediate back-and-forth dialogue dynamics.
* **Scope**: Restricts analysis to a very tight window of $\pm 3$ turns.
* **Execution**: Focuses on immediate verbal speech acts (e.g., question-and-answer pairs, commands followed by compliance, offers followed by decisions).
* **Example**: Character A asks "Where is the treasure?" $\rightarrow$ Character B answers "In the chest" $2$ turns later.

#### Phase D: Same-Character Dialogue Thread Tracking — Long-Range Scope
* **Goal**: Capture long-range causal links that span across different scenes and hours of conversation.
* **Scope**: Infinite/full-episode turn window (hundreds or thousands of turns apart).
* **Execution**: Dialogue is grouped by speaker. The system traces the conversational footprint of a single character across the entire transcript, identifying links where a character references, returns to, or acts upon an event or decision made much earlier.
* **Example**: Early in the episode, the DM tells a player they found a brass key $\rightarrow$ $1,800$ turns later in a different cavern, that player pulls out the brass key to unlock a door.

---

## 3. The Speech-Act Filter (`step1c`)

The 4-Phase construction proposes a massive quantity of candidate causal links (typically 17,000 to 24,000 per episode). To filter out noise and ensure strict causal fidelity, we pass every link through a rigorous **Speech-Act Filter**.

### Filtering Methodology
Each proposed link is audited by a dedicated model using a strict prompt grounded in linguistic and reasoning frameworks:
* **Austin & Searle Speech-Act Theory**: Checks if the conversational action (e.g., a command, request, or promise) has high illocutionary force that directly compelled the target event.
* **Talmy's Force Dynamics**: Verifies if there is a clear transmission of physical or psychological force (e.g., event A *blocked*, *forced*, or *enabled* event B).
* **Centering Theory**: Checks if the focus and attention of the dialogue naturally transition between the events.

### Strict Rationale Validation
During filtering:
* The stated reason is matched against the source and target events.
* Legacy links without a stated rationale are treated as quality misses and **automatically dropped**.
* Only links receiving a strict `keep: true` verdict from the speech-act auditor are retained.
* **Result**: Keeps roughly **19% to 20%** of proposed links, removing ~80% of candidate links as noise and producing a highly sparse, extremely accurate dialogue event graph (averaging ~3,300 to 4,800 links per episode).

---

## 4. Causal-Aware Summarization Experiment Integration

The newly introduced **Causal-Aware Summarization** script (`pipeline_v2/run_causal_aware.py`) directly leverages this dialogue graph and caching infrastructure to run the experiment. The process runs through four distinct stages:

### Step 1: Subgraph Extraction
For a target turn count $N$ (e.g., $N=1000$ turns), the pipeline extracts a sub-slice of the ground-truth dialogue graph:
* Event nodes are selected only if their start turn index is strictly less than $N$.
* Causal links are retained only if both the cause and effect event nodes fall within this $[0, N-1]$ range.

### Step 2: Causal Skeleton Context Injection
To feed the graph structure into the LLM without exceeding the prompt length limits, the sub-graph is formatted as a compact textual edge list:
* Each link is represented as: `Turn X ("Stated Cause Description") -> Turn Y ("Stated Effect Description")`.
* This acts as a **causal skeleton**—a structured blueprint of the narrative flow that the LLM must follow.

### Step 3: Causal-Constrained One-Shot Summarization
The raw transcript of the first $N$ turns is fed to the LLM alongside the causal skeleton. The model is given strict instructions:
1. Base the narrative summary strictly on the provided transcript.
2. Causal chains from the causal skeleton **must be preserved** (if Event A causes Event B in the graph, the summary must narratively describe this cause-and-effect).
3. Do not invent false causal bridges or represent parallel, concurrent actions as sequential chains.

### Step 4: Summary Graph Extraction & Alignment Evaluation
To verify if the model successfully preserved the causal chain:
1. **Summary Event Graph Extraction (`step4b`)**: The generated summary is parsed by an LLM to extract a summary causal graph (nodes = summary sentences, edges = causal connections between sentences).
2. **Prose Filtering (`step4c`)**: Filters out summary graph noise using the speech-act criteria.
3. **Graph Alignment & Matching (`step5c`)**: Summary sentences are mapped back to their original turns in the dialogue transcript using semantic embeddings and a turn proximity index.
4. **BFS-3 Path Verification**: If the summary graph asserts that Summary Sentence A caused Summary Sentence B, the system checks if the dialogue events mapped to A and B are reachable within **3 steps (hops)** in the ground-truth dialogue graph. Precision, recall, and F1 metrics are then computed based on this reachability check.

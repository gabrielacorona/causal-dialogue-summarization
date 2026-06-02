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

#### Phase A: Narrative Event Extraction
* **Goal**: Chunk the raw transcript chronologically into discrete narrative events.
* **Output**: A series of event nodes, each possessing:
  * A unique ID (`event_001`, etc.).
  * Speaker and participants.
  * Chronological start and end turn indices.
  * Detailed event description.

#### Phase B': Forward Direct Causal Mapping (`fwd20`)
* **Goal**: Propose immediate causal connections within a local sliding window of $20$ turns.
* **Execution**: The LLM reviews a window of events and proposes directed edges where one event directly enables, triggers, or causes a subsequent event. Crucially, the LLM must write an explicit **causal rationale/reason** explaining *why* the causation exists.

#### Phase C: Adjacent Turn Causal Analysis
* **Goal**: Capture rapid back-and-forth dialogue dynamics.
* **Execution**: Focuses on immediate turns within a small window ($\pm 3$ turns) to capture conversational actions like questions leading directly to answers, or offers leading to decisions.

#### Phase D: Same-Character Dialogue Thread Tracking
* **Goal**: Capture long-range indirect causal links that span across different scenes.
* **Execution**: Dialogues are grouped by speaker. The system traces historical spans of the same character across thousands of turns, allowing the model to link a character's late-stage actions to decisions or events established much earlier in the transcript.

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

The newly introduced **Causal-Aware Summarization** script (`pipeline_v2/run_causal_aware.py`) directly leverages this infrastructure:

1. **Subgraph Extraction**: For a given turn count $N$, it extracts the dialogue event subgraph covering turns $[0, N]$.
2. **Context Injection**: Takes the filtered causal JSON links in that range and formats them as compact edge representations:
   ```text
   Turn 24 ("Vex fires arrows...") -> Turn 28 ("Naga attacks Vex...")
   ```
3. **Narrative Summarization**: Feeds this structured causal skeleton alongside the raw transcript to the LLM, guiding the model to write an abstractive narrative summary that respects the validated causal relationships.
4. **Metrics Evaluation**: Extracts the causal graph from the summary and compares it against the dialogue graph using **BFS-3** sequence alignment, computing the final structural precision, recall, and F1 metrics.

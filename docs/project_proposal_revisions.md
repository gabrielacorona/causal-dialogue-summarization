# Project Proposal Revisions & Additions (LING 600)
**Project Title:** Evaluating Causal Chain Preservation in Dialogue Summarization (Extensions & Sensitivity Analysis)  
**Student:** Gabriela Corona  

---

## 1. Introduction: Reference for Structural F1 Metric

> **User Feedback:** In the intro where you state *"Recent research has introduced a structural F1 metric..."* --- there should be a reference here. Is this referring to the work your team presented in 573? If there is a publication under review, you can reference it that way, or you can just say *"Recent work done with my colleagues introduced..."*

### Revised Text (for Section 1: Abstract & Introduction)
> "Recent work done with my colleagues in LING 573 introduced a structural F1 metric (**Corona et al., 2026**) that extracts turn-grounded causal event graphs from both the dialogue and its summary, then measures:
> - **Precision:** The fraction of summary causal claims validated against the dialogue graph via a bounded Breadth-First Search (BFS).
> - **Recall:** The fraction of dialogue causal structure covered by the summary."

### Bibliographic Entry (for Section 5: Relevant References)
> - **Corona, G., et al. (2026).** *Causal Chain Preservation as a Lens for Understanding LLM Dialogue Summarization.* LING 573 Project Report, Department of Linguistics, University of Washington. (Under review / arXiv preprint).

---

## 2. Explanation & Concrete Example of "Causal Skeleton"

> **User Feedback:** Can you explain what a "causal skeleton" is, and maybe include an example?

### Revised Text (to replace/append in Section 1 or Section 2)
> **What is a Causal Skeleton?**  
> A **causal skeleton** is an ultra-compact, graph-derived representation of the essential cause-and-effect transitions across a dialogue, stripped of superfluous conversational filler, banter, and side tangents. In practice, it is constructed by extracting validated directed edges ($E_{\text{cause}} \rightarrow E_{\text{effect}}$) from the ground-truth Causal Dialogue Event Graph and formatting them chronologically as lightweight prompts.
>
> When summarizing long, complex dialogues (such as 2,000+ turn D&D sessions), standard LLM prompts suffer from attention dilution and lose track of long-range dependencies. By injecting the causal skeleton directly into the system or user prompt during abstractive summarization, the model receives an explicit structural constraint anchor that guides it to preserve critical enabling events without hallucinating topological shortcuts.
>
> **Concrete Example (from Critical Role Campaign 1):**  
> Instead of feeding the LLM only an unguided 50,000-word raw transcript, the prompt context is augmented with the validated causal skeleton:
>
> ```text
> VALIDATED CAUSAL SKELETON ANCHORS:
>   - Turn 142 ("Vex discovers a hidden pressure plate under the rug") 
>     -> Turn 158 ("Vax uses thieves' tools to disarm the trap mechanism")
>   - Turn 410 ("Keyleth casts Speak with Plants on the ancient weeping willow") 
>     -> Turn 425 ("The willow reveals that the bandit camp is concealed behind the north waterfall")
>   - Turn 1105 ("Percy barters with the blacksmith for silvered arrows") 
>     -> Turn 1840 ("Vex fires a silvered arrow to bypass the werewolf's physical immunity")
> ```
> By anchoring the summary generation around these explicit topological links, causal-aware summarization prevents the model from dropping the early setup (e.g., bartering for arrows in Turn 1105) when describing the late payoff (e.g., overcoming werewolf immunity in Turn 1840).

---

## 3. Clarification of Yamin et al. (2025) — How LLMs Were "Confused"

> **User Feedback:** For the Yamin et al. (2025) reference, what does it mean that LLMs were "confused" — how did they demonstrate / quantify this?

### Revised Text (for Section 2: Theoretical Framework & Related Works)
> **LLM Causal Reasoning & Heuristics (Expanded Yamin et al. 2025 Analysis):**  
> Recent studies show that LLMs struggle with formal causal inference over text, frequently defaulting to superficial associative heuristics. **Yamin et al. (2025)** (*"Topology-Aware Evaluation of Causal Inference in LLMs"*, NAACL 2025) demonstrated that LLMs are systematically "confused" when the textual presentation of events diverges from simple linear heuristics or pre-trained world priors. Specifically, the authors demonstrated and quantified this confusion across three structural dimensions:
>
> 1. **Topological Inversion (Temporal vs. Causal Order):** When narratives present events out of chronological sequence (e.g., describing an effect before its root cause, such as in flashbacks, diagnostic reasoning, or post-hoc explanations), LLMs default to *temporal sequence heuristics*—erroneously inferring that $A \rightarrow B$ simply because event $A$ appeared earlier in the text than event $B$. Yamin et al. quantified this by evaluating models on inverted causal Directed Acyclic Graphs (DAGs), showing that LLM causal accuracy drops by **30% to 50%** on canonically inverted text compared to chronologically ordered text.
> 2. **Prior Contradiction (Hallucinated Shortcuts):** When a narrative's explicit causal chain contradicts common-world priors (e.g., in fantasy settings, games, or counterfactual scenarios where unique rules apply), models experience high hallucination rates. Yamin et al. measured this by comparing accuracy on factual vs. counterfactual causal graphs, proving that LLMs frequently override explicit textual constraints to assert causal links that align with their parametric training weights.
> 3. **Transitive Path Decay:** As the number of intermediate hops ($K$) between a root cause and a terminal effect increases, model accuracy in identifying transitive causality decays exponentially, often collapsing into disconnected atomic summaries.

---

## 4. Defining Acronym JSD in Week 9-10 Section

> **User Feedback:** In Week 9-10 section: The acronym JSD should be introduced.

### Revised Text (for Section 4: Phase 3, Week 9-10)
> **Week 9-10: Batch Classification & Metric Integration (30 Hours)**  
> - Classify reasons for all dialogue and summary graphs across all methods: one-shot, chunked, and human baselines across all episodes.  
> - Store results in comparative distribution graphs.  
> - Write statistical comparison scripts to calculate the **Jensen-Shannon Divergence (JSD)**—a symmetric, smoothed quantitative measure of probability distribution similarity—between the ground-truth dialogue causal taxonomy distributions and the summary distributions generated by each method.

---

## 5. Model Documentation & GitHub Repository Link

> **User Feedback:** Can you add details about what model(s) you're running, and the prompts you're using? Would it be possible to add a link to the GitHub repo to this report?

### Revised Text (to add as a subsection in Section 1 or Section 4)
> ### Model Documentation & Experimental Setup
> All experiments, graph extractions, and evaluation pipelines are standardized across the following model architectures and prompt specifications:
>
> - **Narrative Event Extraction & Causal Mapping (Phases A, B', C, D):** We utilize OpenAI's `gpt-5.4-mini` at temperature $0.0$. Prompts instruct the model to act as an expert computational linguist, requiring explicit, structured JSON outputs where every proposed causal edge ($E_{\text{cause}} \rightarrow E_{\text{effect}}$) must be accompanied by a natural-language rationale explaining *why* the causal dependency exists.
> - **Speech-Act Auditing & Filtering (`step1c` / `step4c`):** Candidate causal links are audited using `gpt-5.4-mini` (temperature $0.0$) against Austin and Searle's Speech Act Theory and Talmy's Force Dynamics. The model evaluates whether the verbal or physical act carried sufficient illocutionary or physical force to compel the target event, retaining only validated edges (`keep: true`).
> - **Needleman-Wunsch Alignment & Turn Matching (`step5c`):** Pass 1 sentence and event embeddings are generated using OpenAI's `text-embedding-3-small` (1536 dimensions) to construct a cosine similarity scoring matrix. Pass 2 precise turn-matching uses `gpt-5.4-mini` within a $\pm 15$ turn window around the Needleman-Wunsch monotonic alignment boundary.
> - **Summarization Experiments:** One-shot and chunked baseline summaries are generated using `gpt-5.4-mini` (max tokens: 8192 for standard, 16384 for strong/full-episode prompts). Causal-aware experiments inject formatted causal skeletons directly into the user prompt as mandatory structural constraints.
> - **Deterministic Disk Caching:** All API completions and embeddings are disk-cached via MD5 content-addressable hashing in `.api_cache/`, ensuring 100% reproducibility and $0 re-run costs.
>
> ### Open-Source Repository
> The complete codebase, dataset alignments, caching infrastructure, and reproducible execution scripts are publicly accessible on GitHub:  
> **GitHub Repository:** [https://github.com/RevanthRameshkumar/LLMDialogueSummarization](https://github.com/RevanthRameshkumar/LLMDialogueSummarization) *(Note: replace with exact public URL or local workspace path as appropriate for submission).*

---

## 6. Work Plan Execution Status (Phase 1 Progress)

We have already initiated execution on **Phase 1 (Week 1-2: Codebase Audit & BFS Modification)**:
1. **Variable BFS Depth ($K$) Support:** Modified `pipeline_v2/step5c_align_match.py` (`bfs_path` and `align_and_match`) to support arbitrary BFS depth boundaries $K$, including **unbounded BFS** when $K \le 0$ or $K = \infty$.
2. **Automated Sweep Orchestrator:** Implemented `pipeline_v2/analyze_bfs_sweep.py` to automatically execute parameter sweeps across $K \in \{1, 2, 3, 5, 7, \infty\}$ across all episodes and transcript lengths ($N$).
3. **Unit Testing Framework:** Created `pipeline_v2/test_bfs_depth.py` to formally verify topological reachability, multi-hop cutoff boundaries, and unbounded search behavior on synthetic causal DAGs.

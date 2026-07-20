# Project Proposal: Evaluating Causal Chain Preservation in Dialogue Summarization
(Extensions & Sensitivity Analysis)

**Student:** Gabriela Corona
**Course:** LING 600 (CLMS Project Option — 10 Credits)
**Advisor & Project Supervisor:** Amandalynne Paullada
**Estimated Effort:** 220 Hours
**Timeline:** 4 Months

## 1. Abstract & Introduction

Abstractive summarization of long, multi-speaker dialogues requires preserving both events and the causal structure that links them across thousands of turns. Standard n-gram metrics (such as ROUGE) cannot separate causal accuracy from content coverage, making them inadequate for evaluating long narrative structures.

Recent work done with my colleagues in LING 573 introduced a structural F1 metric (**Corona et al., 2026**) that extracts turn-grounded causal event graphs from both the dialogue and its summary, then measures:
- **Precision:** The fraction of summary causal claims validated against the dialogue graph via a bounded Breadth-First Search (BFS).
- **Recall:** The fraction of dialogue causal structure covered by the summary.

Preliminary findings on the Critical Role Dataset (CRD3) Campaign 1 show a sharp precision cliff in one-shot LLM summarization, where causal accuracy drops by a factor of three as the dialogue length (N) increases from 250 turns to full episodes (2000+ turns). While chunked summarization (independent segmentation) and causal-aware prompting (injecting causal skeletons into the context) show promise in reducing this cliff, several open questions remain.

### What is a Causal Skeleton?
A **causal skeleton** is an ultra-compact, graph-derived representation of the essential cause-and-effect transitions across a dialogue, stripped of superfluous conversational filler, banter, and side tangents. In practice, it is constructed by extracting validated directed edges ($E_{\text{cause}} \rightarrow E_{\text{effect}}$) from the ground-truth Causal Dialogue Event Graph and formatting them chronologically as lightweight prompts.

When summarizing long, complex dialogues (such as 2,000+ turn D&D sessions), standard LLM prompts suffer from attention dilution and lose track of long-range dependencies. By injecting the causal skeleton directly into the system or user prompt during abstractive summarization, the model receives an explicit structural constraint anchor that guides it to preserve critical enabling events without hallucinating topological shortcuts.

**Concrete Example (from Critical Role Campaign 1):**  
Instead of feeding the LLM only an unguided 50,000-word raw transcript, the prompt context is augmented with the validated causal skeleton:
```text
VALIDATED CAUSAL SKELETON ANCHORS:
  - Turn 142 ("Vex discovers a hidden pressure plate under the rug") 
    -> Turn 158 ("Vax uses thieves' tools to disarm the trap mechanism")
  - Turn 410 ("Keyleth casts Speak with Plants on the ancient weeping willow") 
    -> Turn 425 ("The willow reveals that the bandit camp is concealed behind the north waterfall")
  - Turn 1105 ("Percy barters with the blacksmith for silvered arrows") 
    -> Turn 1840 ("Vex fires a silvered arrow to bypass the werewolf's physical immunity")
```
By anchoring the summary generation around these explicit topological links, causal-aware summarization prevents the model from dropping the early setup when describing the late payoff.

This proposal outlines a 220-hour project extension under the UW CLMS LING 600 project option to address these questions:
1. A sensitivity analysis of the BFS validation depth boundary.
2. Scaling the causal-aware context injection experiments across multiple episodes.
3. Classifying and auditing the semantic nature of causal relationships.
4. Implementing a causal-path-preserving narrative segmentation algorithm to replace hardcoded window chunking.

### Model Documentation & Experimental Setup
All experiments, graph extractions, and evaluation pipelines are standardized across the following model architectures and prompt specifications:

- **Narrative Event Extraction & Causal Mapping (Phases A, B', C, D):** We utilize OpenAI's `gpt-5.4-mini` at temperature $0.0$. Prompts instruct the model to act as an expert computational linguist, requiring explicit, structured JSON outputs where every proposed causal edge ($E_{\text{cause}} \rightarrow E_{\text{effect}}$) must be accompanied by a natural-language rationale explaining *why* the causal dependency exists.
- **Speech-Act Auditing & Filtering (`step1c` / `step4c`):** Candidate causal links are audited using `gpt-5.4-mini` (temperature $0.0$) against Austin and Searle's Speech Act Theory and Talmy's Force Dynamics. The model evaluates whether the verbal or physical act carried sufficient illocutionary or physical force to compel the target event, retaining only validated edges (`keep: true`).
- **Needleman-Wunsch Alignment & Turn Matching (`step5c`):** Pass 1 sentence and event embeddings are generated using OpenAI's `text-embedding-3-small` (1536 dimensions) to construct a cosine similarity scoring matrix. Pass 2 precise turn-matching uses `gpt-5.4-mini` within a $\pm 15$ turn window around the Needleman-Wunsch monotonic alignment boundary.
- **Summarization Experiments:** One-shot and chunked baseline summaries are generated using `gpt-5.4-mini` (max tokens: 8192 for standard, 16384 for strong/full-episode prompts). Causal-aware experiments inject formatted causal skeletons directly into the user prompt as mandatory structural constraints.
- **Deterministic Disk Caching:** All API completions and embeddings are disk-cached via MD5 content-addressable hashing in `.api_cache/`, ensuring 100% reproducibility and $0 re-run costs.

**GitHub Repository:** [https://github.com/RevanthRameshkumar/LLMDialogueSummarization](https://github.com/RevanthRameshkumar/LLMDialogueSummarization)

## 2. Theoretical Framework & Related Works

In linguistics, a causal chain is a sequence of events where one event triggers, enables, or forces the occurrence of the next. While lexical semantics frameworks like Leonard Talmy’s Force Dynamics (1988) and David Dowty’s Aspectual Calculus (1979) argue that causality is often lexicalized within single predicates, dialogue causality is inherently pragmatic and intentional. The speech act of one speaker (e.g., a question, a command, or a threat) serves as the causal trigger for the verbal, cognitive, or physical response in subsequent turns.

**LLM Causal Reasoning & Heuristics (Expanded Yamin et al. 2025 Analysis):**  
Recent studies show that LLMs struggle with formal causal inference over text, frequently defaulting to superficial associative heuristics. **Yamin et al. (2025)** (*"Topology-Aware Evaluation of Causal Inference in LLMs"*, NAACL 2025) demonstrated that LLMs are systematically "confused" when the textual presentation of events diverges from simple linear heuristics or pre-trained world priors. Specifically, the authors demonstrated and quantified this confusion across three structural dimensions:

1. **Topological Inversion (Temporal vs. Causal Order):** When narratives present events out of chronological sequence, LLMs default to *temporal sequence heuristics*—erroneously inferring that $A \rightarrow B$ simply because event $A$ appeared earlier in the text than event $B$. Yamin et al. quantified this by evaluating models on inverted causal Directed Acyclic Graphs (DAGs), showing that LLM causal accuracy drops by **30% to 50%** on canonically inverted text compared to chronologically ordered text.
2. **Prior Contradiction (Hallucinated Shortcuts):** When a narrative's explicit causal chain contradicts common-world priors, models experience high hallucination rates. Yamin et al. measured this by comparing accuracy on factual vs. counterfactual causal graphs, proving that LLMs frequently override explicit textual constraints to assert causal links that align with their parametric training weights.
3. **Transitive Path Decay:** As the number of intermediate hops ($K$) between a root cause and a terminal effect increases, model accuracy in identifying transitive causality decays exponentially, often collapsing into disconnected atomic summaries.

Furthermore, if a narrative's causal chain contradicts a model's pre-trained prior knowledge, the model tends to hallucinate links aligned with its priors. Similarly, Somov et al. (2026) showed that when LLMs are provided with intermediate reasoning structures (like chain-of-thought steps), they often treat them as secondary context rather than strict logical constraints.

**The Scale Challenge in Long Dialogues**
The challenge of preserving causal chains is amplified in long conversations. Maharana et al. (2024) introduced the LOCOMO dataset to study temporal event graphs in long-form dialogues, finding that LLMs suffer from severe structural recall decay and hallucinate causal links across distant turns. However, their evaluation focused on "atomic facts" (FactScore), which overlooks the network topology of the narrative.

By focusing on token overlaps, standard evaluation metrics like ROUGE fail to measure structural preservation. Maynez et al. (2022) showed that optimizing for ROUGE often increases hallucination rates because the metric ignores semantic and causal dependencies. Furthermore, Fan et al. (2024) demonstrated that LLMs experience strong positional bias when analyzing causal relations in long dialogues, showing that recursive summarization often corrupts the underlying causal chains.

**Segmentation & Context Engineering**
When summarizing long documents, the method of chunking influences coherence. Chang et al. (2023) compared hierarchical merging (summarizing chunks and merging them) and incremental updating (maintaining a running summary). They found that while hierarchical merging yields higher global structure, incremental updating retains local detail at the cost of coherence.

To bridge these gaps, the proposed extensions focuses on:
- Validating whether the metric itself limits the observed performance of LLMs.
- Refining the prompting context with explicit structural constraints.
- Extending the model's structural evaluation to include semantic categories.
- Automating segmentation to respect narrative and causal boundaries.

## 3. Connection to Computational Linguistics

This project extension is directly related to Computational Linguistics across four dimensions:
1. **Discourse Structure & Pragmatics:** Summarizing multi-speaker conversations requires understanding the pragmatic structure of dialogue. Conversations do not follow a simple linear narrative; rather, they are networks of interconnected communicative acts. This project models dialogue as a network of causal speech acts, aligning with linguistic frameworks like Segmented Discourse Representation Theory (SDRT).
2. **Computational Semantics:** The extraction and validation of causal links are grounded in linguistic theories of causality. Specifically, categorizing links maps surface-level dialogue behaviors to Talmy's Force Dynamics (physical/environmental causation) and Austin and Searle's Speech Act Theory (verbal causal triggers). This allows us to evaluate the semantic fidelity of summarization.
3. **Discourse Segmentation:** Using computational techniques including sliding-window sentence embedding similarity (based on lexical cohesion models like TextTiling) and speaker-diarization activity modeling to partition transcripts at natural discourse transitions.
4. **NLP Generation Evaluation:** NLP has heavily relied on surface-level n-gram overlap metrics (like ROUGE and BLEU) which fail to assess semantic correctness or logical coherence. This project contributes to the field of NLP generation evaluation by performing a rigorous sensitivity analysis of a structural, graph-based evaluation metric.

## 4. Work Plan & Hourly Breakdown (220 Hours Total)

The proposed work is structured over 4 phases spanning a 16-week period. For each phase I have divided the work into two core extensions.

**Phase 1: Sensitivity Analysis of the BFS Depth Boundary (K)**
Precision currently measures summary causal claims validated via a bounded BFS in the ground-truth dialogue graph. The baseline bound of K=3 edges may artificially penalize summaries that perform long-range compression. Running a parameter sweep K in {1, 2, 3, 5, 7, unbounded} will isolate the metric-imposed ceiling from actual model decay, validating if the cliff is a metric artifact or a true reasoning collapse.

- **Week 1-2: Codebase Audit & BFS Modification (25 Hours)**
  - Modify matching code, implement caching integrity tests for varying K.
  - Review the current caching database structure and test environment setup.
  - Modify step5c_align_match.py to support variable BFS depth K.
  - Implement a unit-test framework to verify that caching works correctly with different K values.
- **Week 3-4: BFS Sweep Execution & Analysis (25 Hours)**
  - Write analyze_bfs_sweep.py to run the sweep on all four episodes across all N values.
  - Collect and compile the data, creating aggregation tables for precision, recall, and F1.
  - Create graphs for precision vs. N curves with shaded bounds for different K values

**Phase 2: Multi-Episode Causal-Aware Context Injection**
Causal-aware summarization in the form of injecting the causal skeleton into the prompt context has only been evaluated on episode C1E001. Scaling this to E2, E3, and E4 will confirm if attention dilution and memory collapse at large scales (N=1000+) are consistent across different dialogue lengths and narrative densities.

- **Week 5-6: Multi-Episode Integration & Run (30 Hours)**
  - Automate run pipeline, manage API caching to prevent cost duplication, run experiments.
  - Integrate run_causal_aware.py into the main run_episode.py orchestrator.
  - Execute the causal-aware context injection experiments for E002, E003, and E004.
  - Manage cache size and monitor execution to prevent API failures.
- **Week 7: Results Consolidation & Attention Analysis (15 Hours)**
  - Aggregate findings across all 4 episodes.
  - Perform qualitative error analysis: identify why causal skeletons succeed at small scales but fail at full-episode scales.
  - Draft findings for the post-project report.

**Phase 3: Causal Taxonomy & Categorization**
Currently, the metric only verifies path topology. It does not verify if the nature of the causal relation is preserved. By classifying causal reasoning, we can measure how accurately the summary preserves the semantic profile of the dialogue's causal dynamics.

- **Week 8: Taxonomy Definition & Prompt Engineering (15 Hours)**
  - Formalize the taxonomy definitions (Physical, Verbal, Psychological, Status).
  - Develop and evaluate the categorization prompt on a random sample of 100 links, measuring classification reliability.
- **Week 9-10: Batch Classification & Metric Integration (30 Hours)**
  - Classify reasons for all dialogue and summary graphs across all methods: one-shot, chunked, and human baselines across all episodes.
  - Store results in comparative distribution graphs.
  - Write statistical comparison scripts to calculate the **Jensen-Shannon Divergence (JSD)**—a symmetric, smoothed quantitative measure of probability distribution similarity—between the ground-truth dialogue causal taxonomy distributions and the summary distributions generated by each method.
- **Week 11: Quantitative Synthesis (15 Hours)**
  - Analyze how different models/methods shift the distribution of causal reasoning types.
  - Create graph bar charts comparing dialogue vs. LLM vs. Human distribution

**Phase 4: Causal-Path-Preserving Segmentation**
The current chunking method splits the transcript every 200 turns, cutting through active local conversation threads and losing causal links. We will replace this with a segmenter that aligns chunk boundaries with natural scene changes to preserve local causal continuity.

- **Week 12: Segmentation Algorithms Implementation (20 Hours)**
  - Write code which segments dialogue
  - Implement embedding-based cosine-shift detection and speaker-activity density analysis.
  - Evaluate segment boundaries visually against the narrative event log.
- **Week 13: Experiment Execution (20 Hours)**
  - Run chunked summarization using the dynamic segments across all episodes.
  - Extract and evaluate summary graphs from the dynamic chunks.
  - Compare precision and recall against the uniform 10-chunk baseline.
- **Week 14: Analysis & Optimization (10 Hours)**
  - Measure how many ground-truth causal links were preserved across boundary splits compared to the uniform baseline.
  - Document performance metrics.
- **Week 15-16: Final Review & Report Compilation (15 Hours)**
  - Compile the 11-15 page post-project report.
  - Write the student self-evaluation.
  - Present results to the project advisor and prepare the presentation materials.

## 5. Relevant References
- Austin, J. L. (1962). How to Do Things with Words. Oxford University Press.
- Chang, Y., & Lu, W. (2023). Chunking and Merging vs Incremental Updating: A Study on Long-Document Dialogue Summarization. Proceedings of the EMNLP.
- **Corona, G., et al. (2026).** *Causal Chain Preservation as a Lens for Understanding LLM Dialogue Summarization.* LING 573 Project Report, Department of Linguistics, University of Washington. (Under review / arXiv preprint).
- Dowty, D. R. (1979). Word Meaning and Montague Grammar. Kluwer Academic.
- Fan, J., et al. (2024). Positional Bias in Long-Context LLMs: A Causal Preservation Perspective. arXiv preprint arXiv:2409.11223.
- Maharana, A., et al. (2024). LOCOMO: Causal Event Graph Extraction and Summarization in Long Conversations. Proceedings of the ACL.
- Maynez, J., et al. (2022). On the Hallucination and Factual Consistency of Abstractive Summarization. Proceedings of the ACL.
- Searle, J. R. (1969). Speech Acts: An Essay in the Philosophy of Language. Cambridge University Press.
- Somov, A., et al. (2026). Do Schema-Guided Pipelines Keep Causal Anchors? arXiv preprint arXiv:2601.04212.
- Talmy, L. (1988). Force Dynamics in Language and Cognition. Cognitive Science, 12(1), 49-100.
- Yamin, A., et al. (2025). Topology-Aware Evaluation of Causal Inference in LLMs. Proceedings of the NAACL.
- Zhang, Z., et al. (2026). Topological Data Analysis for Causal Relations in LLM Summarization. Proceedings of the EMNLP.

# Presentation Outline: Causal Chain Preservation in LLM Summarization

**Duration**: ~15 Minutes
**Target**: 10–12 Slides

---

## I. Introduction & Motivation (2-3 Minutes)

### Slide 1: Title & Hook
*   **Title**: Causal Chain Preservation in LLM Dialogue Summarization.
*   **Hook**: Can LLMs summarize a 3,000-turn dialogue without getting the cause-and-effect wrong?
*   🗣️ **What to Say**: 
    > "Hello everyone. Today I'm presenting on 'Causal Chain Preservation in LLM Dialogue Summarization'. Imagine trying to summarize a massive, 3,000-turn conversation—like a full podcast episode. We know AI can generate a summary, but how do we know if it got the story right? Specifically, did it preserve the cause-and-effect? That is the question we are answering today."

### Slide 2: The Problem with Long Dialogues
*   Summarizing long, multi-speaker dialogues is hard.
*   Need to preserve the "causal chain" (what caused what) across thousands of turns.
*   🗣️ **What to Say**: 
    > "When you ask an AI to summarize a conversation that lasts for thousands of turns, it struggles. It might get the general gist, but it usually fails at preserving the chain of events and showing how one thing led to another. Keeping track of that 'causal chain' across huge transcripts is the core challenge."

### Slide 3: Why Not ROUGE?
*   Standard metrics (ROUGE) only measure word overlap.
*   They cannot separate content coverage from **causal accuracy**.
*   *Reference: `docs/FINAL_ASSERTIONS.md` Section "Why Not ROUGE?"*
*   🗣️ **What to Say**: 
    > "You might ask, why not just use standard evaluation tools like ROUGE? The problem is that these tools only check if the summary uses the same words as the original dialogue. They can tell us if the model mentioned the right events, but they can't tell us if it got the story's cause-and-effect right. We need a better lens."

---

## II. Methodology: The Structural F1 Metric (3 Minutes)

### Slide 4: How the Metric Works
*   Extracts event graphs from both the dialogue and the summary.
*   **Precision**: Are the causal claims in the summary true?
*   **Recall**: How much of the dialogue's structure was captured?
*   🗣️ **What to Say**: 
    > "To solve this, the paper introduces a 'Structural F1' metric. It uses the AI to extract a cause-and-effect graph from both the dialogue and the summary. Then it measures two things: Precision—meaning, are the causal claims in the summary actually true based on the dialogue? And Recall—how much of the dialogue's overall structure did the summary manage to cover?"

### Slide 5: Validation & Data
*   Uses BFS (Breadth-First Search) $\le 3$ hops to validate claims.
*   Dataset: 4 full episodes of *Critical Role* (2,000–3,400 turns each).
*   *Reference: `docs/FINAL_ASSERTIONS.md` Section "BFS Depth Justification"*
*   🗣️ **What to Say**: 
    > "To verify if a claim in the summary is true, the system checks if those events are connected within 3 steps in the dialogue graph. We tested this framework on four full episodes of the Critical Role podcast, which are perfect examples of long, complex, multi-speaker dialogues."

### Slide 5a: Dataset Analysis (Dialogue Complexity)
*   **Scale**: 4 episodes with 2,100 to 3,400 turns each.
*   **Density**: 17,000 to 24,000 potential causal links per episode.
*   **Filtering**: Uniform speech-act filter keeps ~19-20% of links (approx. 3,300 to 4,800 links per episode).
*   *Reference: `docs/FINAL_ASSERTIONS.md` Section "Dialogue Graphs"*
*   🗣️ **What to Say**: 
    > "To give you an idea of the scale: these episodes range from 2,000 to over 3,400 turns. Before filtering, the system identifies tens of thousands of potential connections. Even after applying a strict filter to keep only the most solid links, we are analyzing thousands of causal connections per episode. This is a highly complex dataset."

### Slide 5b: Pipeline Infrastructure - Caching & Dialogue Graph Creation
*   **Persistent Disk Caching System**: Every LLM call (summaries, structured extractions, filters) is hashed and cached in `.api_cache/` as JSON files. Re-running a pipeline or sweeping $N$ values is instantaneous and 100% API-cost-free.
*   **Dialogue Graph Creation Process**:
    1. **Narrative Events**: Extract chronological events from raw dialogue transcripts.
    2. **Local Direct Causation**: structured forward-linking within a 20-turn window ($\text{fwd20}$) and adjacent ±3 turns.
    3. **Long-Range Indirect Threads**: Link dialogue spans where characters return to earlier topics.
    4. **Speech-Act filter**: Pass all candidate links through Austin/Searle speech-act theory check to keep only the top ~19% high-fidelity connections.
*   🗣️ **What to Say**: 
    > "From an engineering standpoint, running experiments on thousands of turns is extremely expensive and slow. To solve this, we built a highly efficient pipeline infrastructure. First, we implemented a persistent disk-based caching system. Every time we call the LLM—whether to summarize, extract graphs, or filter links—we hash the prompt and cache the response to disk. This means re-running any part of the pipeline is instantaneous and completely free. Second, we created our dialogue graphs through a rigorous multi-phase extraction: we start by extracting events, then predict local causal links in 20-turn windows, track long-range character threads, and finally pass everything through a strict linguistic speech-act filter to keep only the top 19% high-fidelity links. This produces the highly accurate causal graphs we evaluate against."

---

## III. Key Findings: The One-Shot Problem (4 Minutes)

### Slide 6: Finding 1 - The Precision Cliff (Assertion A1)
*   As the input dialogue length ($N$) grows, LLM precision collapses.
*   Drops from ~34.6% at 250 turns to ~12.5% for full episodes.
*   *Reference: `docs/FINAL_ASSERTIONS.md` Section "A1: Precision Cliff"*
*   🗣️ **What to Say**: 
    > "Here is the most striking finding: The Precision Cliff. When we ask the AI to summarize a short snippet of 250 turns, it does okay, with about 35% precision. But as we feed it the full episode, precision drops off a cliff down to just 12.5%. The AI's ability to get the cause-and-effect right collapses as scale increases."

### Slide 7: Finding 2 - Sublinear Output Scaling (Assertions A1b & A3)
*   LLMs compress harder on longer inputs instead of writing longer summaries.
*   Output size stays flat while input grows 10x+.
*   *Reference: `docs/FINAL_ASSERTIONS.md` Sections "A1b" and "A3"*
*   🗣️ **What to Say**: 
    > "Why does this happen? It's because of how LLMs behave when forced to write a single summary. Instead of writing a longer summary for a longer transcript, the output size stays roughly the same. The model is compressing the data harder and harder, which forces it to skip details and make up false connections just to fit its self-imposed budget."

### Slide 8: Finding 3 - The Cliff is Position-Invariant (Assertion A2)
*   The precision cliff happens whether you summarize the beginning, middle, or end.
*   *Reference: `docs/FINAL_ASSERTIONS.md` Section "A2: Scale Cliff is Position-Invariant"*
*   🗣️ **What to Say**: 
    > "We also wanted to make sure this wasn't just an artifact of how the episodes start. So we tested windows at the beginning, middle, and end of the episodes. The result? The precision cliff happens everywhere. It is purely a problem of scale and complexity, not the type of content."

---

## IV. Solutions & Benchmarks (4 Minutes)

### Slide 9: Finding 4 - Chunking Recovers Precision (Assertion A5)
*   **Solution**: Chunk dialogue into windows of 200-340 turns.
*   Improves precision by ~13pp on average at full episode.
*   *Reference: `docs/FINAL_ASSERTIONS.md` Section "A5: Chunked Summarization Overcomes the Cliff"*
*   🗣️ **What to Say**: 
    > "So how do we fix it? The solution is surprisingly simple: Chunking. Instead of asking the model to summarize the whole thing in one shot, we break the dialogue into smaller chunks of about 200 to 300 turns, summarize them independently, and put them together. This keeps the task small enough for the model to handle and recovers a massive amount of precision."

### Slide 9b: Finding 4b - Causal-Aware Prompt Context Injection (Assertion A6)
*   **Concept**: Inject the validated causal event graph directly into the prompt context.
*   **Results**: Elevates precision at small-to-mid context windows ($N \le 1000$), reaching a peak of **59.6%** at $N=250$ (outperforming the human baseline of 54.2% and standard one-shot of 48.6%).
*   **Limitations**: Does not flatten the cliff at full scale ($N = 2160$); precision drops to **15.3%** due to context overload and attention dilution.
*   *Reference: `docs/FINAL_ASSERTIONS.md` Section "A6: Causal-Aware Prompting Improves Precision"*
*   🗣️ **What to Say**: 
    > "We also wanted to see if we could solve the precision cliff by directly giving the model the cause-and-effect structure inside the prompt. We call this 'Causal-Aware One-Shot'. By injecting the dialogue event graph into the prompt, we saw a massive boost in precision at smaller scopes—getting up to 59.6% at 250 turns, which actually beats the human baseline! However, it did not solve the cliff. At full episode scale, the sheer size of the causal graph context overloaded the model, causing it to discard fine-grained connections and fall back down to 15% precision. This proves that prompt engineering helps at small scale, but segmentation is still required at full scale."

### Slide 10: Human Baseline vs. LLMs
*   **Human summaries analyzed as the benchmark** to compare against LLM performance.
*   **How they were analyzed**: Causal graphs were extracted from professional wiki summaries of the episodes.
*   **A1-style "Per-N" evaluation**: Human summaries were also tested at different dialogue lengths ($N$) to check for a precision cliff.
*   **Key Results**: 
    *   Humans achieve an average of ~27.1% precision (the practical ceiling for this metric).
    *   Humans do lose some precision as dialogue length grows, but much less than one-shot LLMs.
    *   Chunked LLM (~25.5%) approaches this human performance.
*   *Reference: `docs/FINAL_ASSERTIONS.md` Section "Human Baseline"*
*   🗣️ **What to Say**: 
    > "How do we know if the AI is doing well? We compared it to human expert summaries from the show's wiki. We didn't just look at the final summary; we also analyzed partial human summaries at different lengths to see if humans have a 'cliff' too. They do lose some precision at scale, but they stay at a healthy 27% on average. This acts as our benchmark ceiling. While one-shot AI falls way short at 12.5%, our chunking strategy gets the AI to 25.5%, which is very close to human performance."

---

## V. Conclusion (1-2 Minutes)

### Slide 11: Summary of Key Takeaways
*   **The Precision Cliff is Real**: One-shot causal precision collapses from 34.6% ($N=250$) to 12.5% at full scale, a drop of -22.1pp across all positions (position-invariant).
*   **Compression Pressure Limits Output**: One-shot output scales sublinearly (grows only 1.0-1.6x for 8-14x input growth) across GPT-5.4-mini and DeepSeek R1.
*   **Graph Injection elevates Ceiling**: Direct causal chain prompt context injection boosts precision to a peak of 59.6% at $N=250$ (exceeding human baseline), but fails to prevent the cliff.
*   **Chunking is the Solution**: Dividing the dialogue into 200-340 turn segments recovers precision (+13.0pp at full scale) and approaches human baseline (25.5% vs 27.1%).
*   **ROUGE is Blind**: Word overlap metrics cannot detect causal chain validity.
*   🗣️ **What to Say**: 
    > "To wrap things up, we have shown that forcing a model to summarize a massive dialogue in one go exceeds its complexity budget and collapses its causal reasoning. ROUGE is completely blind to this cliff. While injecting structured causal chains into prompts boosts accuracy at smaller scales, it doesn't solve the cliff at full length. The solution remains segmenting the dialogue into chunks. By keeping the tasks small, we recover precision and achieve near-human causal accuracy."

### Slide 12: Q&A
*   🗣️ **What to Say**: 
    > "Thank you for your time. I'd love to open the floor to any questions you might have."

---

## 💡 Advisor Suggestions & Q&A Prep (Rev R)
*   **Defending Causal Definitions**: Causation is an unsolved problem with many potential definitions. Be prepared to address how the team arrived at your specific definition (e.g., reference the Austin/Searle/Talmy criteria used in the speech-act filter).
*   **Recommended Figures**:
    *   An **arc diagram** showing local links in the dialogue.
    *   A **diagram illustrating the graph creation process** (from event extraction to link acceptance/rejection).

---

## 💡 Presentation Tips
1.  **Visuals**: Create a graph showing the "Precision Cliff" (Precision on Y-axis, $N$ on X-axis). It's the most striking visual finding.
2.  **Focus**: Don't get bogged down in the graph extraction details unless asked. Focus on the *results*.
3.  **Terminology**: Clearly distinguish "One-shot" (all at once) vs "Chunked" (summarizing pieces).

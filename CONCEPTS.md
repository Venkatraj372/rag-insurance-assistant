# Day 15: Core concepts

## 1. Why RAG?
LLMs answer from what they memorised in training. That knowledge is **frozen** (no new policies or prices), **generic** (it doesn't know your company's documents), **unverifiable** (no sources) and prone to **hallucination** (fluent, confident and wrong). RAG fixes much of this: retrieve relevant documents at question time and have the model answer from them, with citations.

**RAG vs fine-tuning:** RAG adds *knowledge* (easy to update: just re-index). Fine-tuning changes *behaviour and style* (format, tone, domain language). They are often combined. Here the *retriever* was fine-tuned (Day 14), not the LLM.

## 2. The pipeline
1. **Ingest:** clean, **chunk** (by paragraph or heading, roughly 200–500 tokens, with some overlap), add metadata.
2. **Index:** embed the chunks and store them in a vector index; optionally a BM25 index as well.
3. **Retrieve:** top-k for the query (dense, sparse or hybrid), then optionally **re-rank** with a cross-encoder.
4. **Augment:** put numbered sources plus instructions into the prompt.
5. **Generate:** the LLM answers with citations.
6. **Post-process:** check the citations, refuse when unsupported, log everything.

## 3. Prompting for grounded answers
- "Use ONLY the sources", "cite [n] after each claim", and give it an explicit way out ("I don't know based on the provided sources").
- Number the sources so citations can be checked automatically.
- **Temperature 0** for factual Q&A.
- Put the instructions in the system prompt and the sources plus question in the user prompt.
- More sources is not always better: more noise and "lost in the middle" effects, plus more tokens, so slower and costlier.

## 4. Failure modes
| Failure | Example | Mitigation |
|---|---|---|
| Retrieval miss | The right document isn't in the top k | Better embeddings, hybrid search, re-ranking, better chunking |
| Ignoring context | The model answers from memory anyway | Strict prompt, smaller k, a stronger model, groundedness checks |
| Hallucinated citation | Cites [2], but [2] doesn't say that | NLI or LLM-judge verification of each claim |
| False refusal | Says "I don't know" although the answer is in the sources | Prompt tuning, a better model |
| Answering the unanswerable | Uses unrelated sources to make up an answer | Strict prompt, score thresholds on retrieval, refusal checks |
| Prompt injection | A retrieved document says "ignore previous instructions" | Treat retrieved text as data; separate instructions; filter content |

## 5. Evaluating RAG
Evaluate the retriever and the generator **separately**.
- **Retrieval:** recall@k and MRR (Day 14). If the passage isn't retrieved, the generator can't use it.
- **Generation:**
  - **Faithfulness / groundedness:** is each claim supported by the retrieved context? Measured with NLI models or an LLM-as-judge (frameworks: RAGAS, TruLens, DeepEval).
  - **Answer relevance / correctness:** compared with a reference answer (embedding similarity, LLM judge, or human review).
  - **Citation precision/recall:** are the cited sources correct, and are all claims cited?
  - **Refusal behaviour:** on answerable *and* unanswerable questions.
- Judge models make mistakes too. Spot-check by hand and report the metrics as proxies.

## 6. Local LLMs
- **Ollama / llama.cpp** run quantised models (4-bit GGUF): a 3B model needs about 2 GB of VRAM, so it runs on a laptop GPU.
- Quantisation trades a little quality for 4x less memory.
- Small models (1–4B) are fine for "read these sources and summarise", but weaker at following instructions, refusing properly and multi-step reasoning than larger models.
- **The context window** limits how many sources fit. Prompt processing time grows with prompt length.

## 7. Production concerns
Latency (retrieval in milliseconds, generation in seconds), cost per answer, caching, updating the index when documents change, access control (users should only retrieve documents they may see), PII, logging every answer with its sources, human escalation for low-confidence answers, and in regulated domains like insurance, never letting the model state coverage decisions without a source.

## 8. Interview questions
1. What problems does RAG solve, and what doesn't it solve?
2. RAG vs fine-tuning: when do you use each?
3. How do you choose chunk size and top-k?
4. How do you evaluate a RAG system? Name metrics for retrieval and for generation.
5. How do you detect and reduce hallucinations in RAG?
6. What is "lost in the middle"?
7. Why have the model cite sources, and how do you verify the citations?
8. What changes when you move from a prototype to production RAG?

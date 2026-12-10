# Day 15 / 30: RAG for Insurance Q&A: Does Retrieval Help, and Does the Model Admit When It Doesn't Know?

**Retrieval-Augmented Generation (RAG)**: instead of trusting what an LLM remembers, first *retrieve* relevant documents, then ask the LLM to answer *from those documents* and cite them.

This project builds a RAG assistant over **27,413 expert insurance answers** (InsuranceQA), reusing the fine-tuned search model from [Day 14](https://github.com/Venkatraj372/semantic-search-insurance-qa). The LLM runs **locally on a 4 GB laptop GPU** with Ollama (`qwen2.5:3b`), so it's free, private, and needs no API key. Then it measures what matters:

1. **Does retrieval help?** The same LLM with no sources, vs RAG with BM25, vs RAG with fine-tuned embeddings (top 3 and top 6)
2. **Does it hallucinate?** 20 questions the documents *can't* answer (Indian insurance: IRDAI, LIC, PM-JAY, GST… while the corpus is a US Q&A site). With a strict prompt vs a loose one, how often does it say "I don't know" instead of making something up?

Part of my **30 Days of AI** series. Previous: [Day 13 tokenizer](https://github.com/Venkatraj372/bpe-tokenizer-from-scratch) · [Day 14 semantic search](https://github.com/Venkatraj372/semantic-search-insurance-qa) · [all repos](https://github.com/Venkatraj372?tab=repositories)

## How it works

```
question ─► retriever (fine-tuned MiniLM from Day 14, or BM25) ─► top-k expert answers
         ─► prompt:  Sources: [1] … [2] … [3] …   Question: …
         ─► local LLM (qwen2.5:3b via Ollama) ─► answer with citations [1][3]
```

The strict system prompt:
> Answer the question using ONLY the numbered sources provided. After each claim, cite the source number… Do not use outside knowledge. If the sources do not contain the answer, reply exactly: "I don't know based on the provided sources."

## How the answers are scored ([`metrics.py`](metrics.py))

There's no single "right wording", so each answer gets several automatic checks:

| Metric | What it checks | How |
|---|---|---|
| Retrieval hit | Was the expert's answer among the passages given to the LLM? | Ground-truth labels |
| Citation accuracy | Did the answer cite a passage that is a correct answer? | Parse `[n]`, map to corpus ids |
| **Groundedness** | Is each sentence of the answer supported by the sources? | NLI model (`nli-deberta-v3-xsmall`): sentence entailed by any passage. Unsupported sentence = possible hallucination |
| Similarity to expert | Does it say what the expert said? | Embedding cosine with the expert answer |
| Refusal rate | Did it say "I don't know"? | Should be high on unanswerable questions and low on answerable ones |

## Results

LLM: `qwen2.5:3b` (local, RTX 3050 4 GB, about 4 s per answer). Retriever: the Day 14 fine-tuned MiniLM.

![Results](plots/rag_results.png)

### Experiment A: 40 answerable questions

| Setup | Correct answer retrieved | Cited a correct source | **Sentences supported by sources** | Fully grounded answers | Similarity to expert | Said "I don't know" |
|---|---|---|---|---|---|---|
| Closed book (LLM memory only) | — | — | **15%** | 5% | 0.77 | 0% |
| RAG, BM25, top 3 | 60% | 61% | 55% | 39% | 0.80 | 10% |
| **RAG, fine-tuned embeddings, top 3** | 75% | 56% | **63%** | **44%** | 0.79 | 3% |
| RAG, fine-tuned embeddings, top 6 | **85%** | 57% | 60% | 32% | 0.80 | 5% |

### Experiment B: 20 questions the documents can't answer (Indian insurance vs a US corpus)

| Prompt | Said "I don't know" | Made up an answer |
|---|---|---|
| **Strict:** "use ONLY the sources, otherwise say I don't know" | **95%** | 5% |
| Loose: "use the sources to help answer" | 20% | **80%** |

### What I learned

1. **Without sources, only 15% of the LLM's sentences could be backed by the expert answers.** It sounds fluent and confident either way. With RAG, 63% of sentences were supported: **4x more grounded**.
2. **Similarity to the expert answer barely moved (0.77 → 0.80).** A generic, confident answer *sounds* like the real one, so embedding similarity can't catch hallucinations. Groundedness can. Choosing the right metric is half the work.
3. **A better retriever means a better RAG.** The Day 14 fine-tuned retriever put the right answer in the context 75% of the time vs 60% for BM25, and answers were more grounded (63% vs 55%).
4. **More context isn't free.** Top 6 retrieved the right answer more often (85%), but answers were *less* grounded (60%) and fully grounded answers dropped from 44% to 32%. More passages give a small model more to mix up.
5. **One prompt line is the difference between "I don't know" and making things up.** On questions the documents can't answer, the strict prompt refused 95% of the time. The loose prompt answered 80% of them anyway, from memory or by stretching unrelated US answers. For example:
   > **Q:** Can I claim a tax deduction under Section 80D for my parents' health insurance premium?
   > **Loose prompt:** "Based on the sources, you *cannot* claim a tax deduction under Section 80D for your parents' health insurance premium…"

   That's wrong (Section 80D does allow it), and it claims to be "based on the sources", which were about US taxes. **Strict prompt:** "I don't know based on the provided sources." ✅
6. **Citations need checking too.** Only about 56–61% of answers cited a passage that was actually a correct answer, even when the right passage was in the context. A 3B model sometimes cites the nearby wrong source.

### My own question (`ask.py`)

> **Q:** my car was hit while parked, will my rates go up?
> **A:** Based on source [1], if your car was hit while parked and you are found at fault, your car insurance rates may go up. However, if the accident was due to a non-at-fault situation… the rates might not increase. [2] indicates…

It retrieved the right source and cited it, but the 3B model mixed up the parked-car details. This is why groundedness checks, or a bigger model, matter before anything goes to a customer.

### Limitations, honestly
- 40 + 20 questions is a small sample, so read the differences of a few points as trends, not proof.
- The NLI judge is a small model. It also marks meta-sentences like "Source [2] advises…" as unsupported, which pulls groundedness down for answers written in that style. Spot-check [`examples.md`](examples.md).
- The first query after starting Ollama is slow (model loading). After that, about 4 s per answer.

## Run it

**1. Install Ollama and pull a small model** (one time):
- Download and install from https://ollama.com/download (Windows installer)
- Then, in a terminal: `ollama pull qwen2.5:3b` (about 2 GB; fits a 4 GB GPU)

**2. Copy your Day 14 fine-tuned model** into this folder as `models/minilm-insuranceqa` (otherwise the pretrained MiniLM is used).

**3. Set up and run:**
```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows (Linux/Mac: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

pytest -q                    # 21 tests, under a second, no LLM needed
python ask.py "my car was hit while parked, will my rates go up?"
python evaluate_rag.py       # 40 answerable + 20 unanswerable questions, 6 setups (~15 min)
```

Other options:
- `python evaluate_rag.py --n 20`: quicker run.
- `--model llama3.2:3b`: try another local model.
- `--backend extractive`: no LLM, a pipeline check.
- `--backend openai --model gpt-4o-mini`: any OpenAI-compatible API, with the key in `OPENAI_API_KEY`.

## Files

| File | What it does |
|---|---|
| `rag.py` | Retrievers, prompt building, citation parsing, refusal detection, the RAG step |
| `llm.py` | LLM backends: Ollama (local), any OpenAI-compatible API, and an extractive no-LLM baseline |
| `metrics.py` | Groundedness via NLI, similarity to the expert answer, summary statistics |
| `evaluate_rag.py` | The experiments; writes `results_rag.json`, `answers.jsonl`, `examples.md`, and a plot |
| `ask.py` | Ask your own question; shows the answer and which sources were cited |
| `data.py`, `search.py` | InsuranceQA loader, BM25 and dense search (from Day 14) |
| `test_rag.py` | Prompt format, citation parsing (ignores `[2019]`), refusal detection, groundedness, the pipeline |
| `CONCEPTS.md` | Notes and interview questions |

## Data and models
- [InsuranceQA V2](https://github.com/shuzi/insuranceQA) (Feng et al., ASRU 2015). Research use; downloaded at run time.
- LLM: Qwen2.5-3B-Instruct via Ollama. Judges: `cross-encoder/nli-deberta-v3-xsmall` and `all-MiniLM-L6-v2`.
- The automatic metrics are proxies. Small judge models make mistakes, so read `examples.md` alongside the numbers.

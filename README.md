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

<!-- RESULTS: filled in after running evaluate_rag.py -->
_Run `python evaluate_rag.py` to fill in this section._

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

# rag-azure

[![CI](https://github.com/piterramon33/rag-azure/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/rag-azure/actions/workflows/ci.yml)

Question answering over your own documents, with **Azure AI Search** as a vector and
hybrid index and answers that **cite the fragment they came from**.

It is the Azure version of [rag-over-your-docs](https://github.com/piterramon33/rag-over-your-docs):
same loading and chunking code, but the index, the model provider and the hosting are
now swappable, and there is a **local mode that needs no account and costs nothing**.

<p align="center">
  <img src="docs/ui-demo.gif" width="640"
       alt="The web UI in local mode: typing 'What is form QF-17 used for?', a grounded answer with citation [1], and clicking the citation highlights the quoted sentence in forklift_safety.md">
</p>

And through the API:

```text
POST /query  {"question": "How often are probe thermometers calibrated?"}      # local mode, extractive answer

{
  "answer": "Monitoring and records Probe thermometers are calibrated once a month against a reference thermometer. [1]",
  "citations": [
    {"n": 1, "source": "cold_chain_handbook.pdf", "page": 2, "chunk_id": "cold_chain_handbook.pdf:2:0",
     "score": 0.033, "text": "2. Monitoring and records
Probe thermometers are calibrated once a month ..."}
  ],
  "grounded": true,
  "mode": "hybrid",
  "latency_ms": 6.1
}
```

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        D[("Documents<br/>local folder or Blob Storage")] --> L[load<br/>PDF pages, .md, .txt]
        L --> C[chunk<br/>overlapping, never across pages]
        C --> E[embed]
    end

    subgraph Providers["Model provider (MODEL_PROVIDER)"]
        P1[local<br/>hash embeddings + extractive answers]
        P2[Azure OpenAI]
        P3[OpenRouter]
    end

    subgraph Index["Index (SEARCH_BACKEND)"]
        I1[("in-memory<br/>cosine + BM25 + RRF")]
        I2[("Azure AI Search<br/>HNSW vectors + BM25 + RRF")]
    end

    E --> Index
    E -.uses.-> Providers

    U([Client]) -->|POST /query| A[FastAPI<br/>Azure Container Apps, scale to zero]
    A -->|embed the question| Providers
    A -->|vector, hybrid or keyword search| Index
    A -->|answer from the top-k passages, citing them| Providers
    A -->|answer + cited fragments| U
```

Two independent switches decide where things run:

| Variable | Values | What it changes |
|---|---|---|
| `MODEL_PROVIDER` | `local`, `azure_openai`, `openrouter` | Who writes the answer |
| `EMBEDDING_PROVIDER` | same, plus `fastembed`; defaults to `MODEL_PROVIDER` | Who embeds text |
| `SEARCH_BACKEND` | `memory`, `azure_search` | Where chunks are indexed |
| `SEARCH_MODE` | `hybrid`, `vector`, `keyword` | Default retrieval mode (also per request) |
| `HYBRID_VECTOR_WEIGHT` | number above 0, default `1` | How much vector search counts in hybrid fusion |
| `RERANKER` | `none` (default), `fastembed` | Reorders the retrieved passages with a cross-encoder |

## Run it locally (no Azure account, no cost)

Requires Python 3.11 or newer.

```powershell
git clone https://github.com/piterramon33/rag-azure
cd rag-azure
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

python -m rag_azure.ingest            # load -> chunk -> embed -> index (sample_docs/)
uvicorn rag_azure.api:app             # http://127.0.0.1:8000
```

Open http://127.0.0.1:8000 to ask questions in the browser. The page shows the answer with
clickable `[n]` citations, the passages behind them, and the sentence the answer quotes.

Or, in a second terminal:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query -ContentType application/json `
  -Body '{"question": "What does alarm code D-315 mean?"}' | ConvertTo-Json -Depth 5
```

With no `.env` file the defaults are `MODEL_PROVIDER=local` and `SEARCH_BACKEND=memory`.

### Free semantic embeddings

The default local embedder is lexical: it cannot tell that "doctor's note" means
"medical certificate". For a free embedder that can, install the `semantic` extra and
switch to [fastembed](https://github.com/qdrant/fastembed), which runs
`BAAI/bge-small-en-v1.5` (384 dimensions) on the CPU with ONNX Runtime:

```powershell
pip install -e ".[semantic]"
$env:EMBEDDING_PROVIDER = "fastembed"
python -m rag_azure.ingest              # the first run downloads the model (about 70 MB)
```

The same extra provides a reranker. With `RERANKER=fastembed`, the pipeline fetches the top 20
passages (`RERANK_CANDIDATES`) and a cross-encoder, `Xenova/ms-marco-MiniLM-L-6-v2` (about 90 MB),
reads each one together with the question and keeps the best `TOP_K`. It works with any
embedder and any search mode, including Azure AI Search.

It is optional so that the default install, the tests and CI stay download-free.
Put your own `.pdf`, `.md` or `.txt` files in a folder and run `python -m rag_azure.ingest path\to\folder`.
`sample_docs/` holds eight fictional documents so everything works out of the box.

Run it again after editing the folder and only the new or changed files are chunked and embedded;
files that are gone leave the index. Changing the chunking or embedding settings triggers a full
rebuild on its own, and `--full` forces one.

### API

| Endpoint | Purpose |
|---|---|
| `GET /` | A one-page web UI over `/query`: question, search mode, number of passages, optional API key (kept in the browser tab only) |
| `GET /health` | Liveness, plus which providers are active |
| `POST /query` | `{"question", "mode"?, "top_k"?}` returns the answer, the cited fragments, a `grounded` flag and the latency. Requires the `X-API-Key` header when `QUERY_API_KEY` is set, is refused on a cloud index without one, and answers `429` with `Retry-After` above `QUERY_RATE_LIMIT_PER_MINUTE` (default 60) |
| `POST /ingest` | Syncs the index with `DOCS_DIR`, or with the blob container when one is configured, and reports what was added, updated and removed. `?full=true` rebuilds it from scratch. Requires the `X-Admin-Key` header when `ADMIN_API_KEY` is set, and is refused on a cloud index without one |

### Using a real model

Copy `.env.example` to `.env`, then install the cloud extras with `pip install -e ".[azure,dev]"`.

```ini
# Azure OpenAI
MODEL_PROVIDER=azure_openai
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com
AZURE_OPENAI_API_KEY=...

# or OpenRouter
MODEL_PROVIDER=openrouter
OPENROUTER_API_KEY=...
```

Re-run the ingestion after changing the embedding provider: vectors from different
embedders are not comparable, and the index is created with the dimension of the active one.
Any OpenAI-compatible endpoint works through `OPENROUTER_BASE_URL`. If your OpenRouter model list
has no embedding model, set `EMBEDDING_PROVIDER=local` (or `azure_openai`) and keep OpenRouter for chat.

## Evaluation: vector vs hybrid

Two question sets over the sample documents. Each question has the expected answer, the file
it lives in and a pattern that identifies the passage:

- `eval/questions.jsonl`: 20 questions, mostly worded like the documents.
- `eval/paraphrases.jsonl`: 6 questions that avoid the documents' own words
  ("thumb drive" for "USB stick", "temporary staff" for "agency workers").

A question is a **hit at k** when one of the top-k chunks comes from the right file and
contains that passage. No LLM is involved, so the numbers isolate the retriever.

```powershell
python eval/run_eval.py                                              # lexical embedder only
python eval/run_eval.py --embedders local,fastembed                  # needs the semantic extra
python eval/run_eval.py --embedders local,fastembed --write-readme   # refresh the tables below
```

<!-- eval:start -->
**Main set** (20 questions)

| Embeddings | Search mode | Hit@1 | Hit@3 | Hit@5 | MRR | Mean latency | p95 latency |
|---|---|---|---|---|---|---|---|
| local hash | Vector only | 70% | 90% | 100% | 0.825 | 9.50 ms | 12.68 ms |
| local hash | Hybrid, vector weight 1 | 90% | 95% | 100% | 0.927 | 11.36 ms | 12.35 ms |
| local hash | Hybrid, vector weight 2 | 75% | 95% | 100% | 0.854 | 8.89 ms | 17.33 ms |
| local hash | Hybrid + reranker | 100% | 100% | 100% | 1.000 | 6697.39 ms | 20439.17 ms |
| fastembed bge-small | Vector only | 75% | 90% | 90% | 0.817 | 57.29 ms | 326.29 ms |
| fastembed bge-small | Hybrid, vector weight 1 | 80% | 95% | 100% | 0.879 | 125.13 ms | 480.36 ms |
| fastembed bge-small | Hybrid, vector weight 2 | 80% | 95% | 100% | 0.879 | 112.07 ms | 472.92 ms |
| fastembed bge-small | Hybrid + reranker | 100% | 100% | 100% | 1.000 | 7500.19 ms | 14989.53 ms |
| none | Keyword only (BM25) | 90% | 95% | 100% | 0.927 | 0.33 ms | 1.14 ms |

**Paraphrase set: questions that avoid the documents' wording** (6 questions)

| Embeddings | Search mode | Hit@1 | Hit@3 | Hit@5 | MRR | Mean latency | p95 latency |
|---|---|---|---|---|---|---|---|
| local hash | Vector only | 17% | 17% | 33% | 0.208 | 29.76 ms | 180.37 ms |
| local hash | Hybrid, vector weight 1 | 17% | 50% | 67% | 0.339 | 13.59 ms | 104.75 ms |
| local hash | Hybrid, vector weight 2 | 17% | 33% | 67% | 0.297 | 16.25 ms | 115.63 ms |
| local hash | Hybrid + reranker | 67% | 83% | 100% | 0.764 | 12744.43 ms | 20167.80 ms |
| fastembed bge-small | Vector only | 67% | 83% | 100% | 0.764 | 258.20 ms | 1098.11 ms |
| fastembed bge-small | Hybrid, vector weight 1 | 67% | 67% | 67% | 0.667 | 101.03 ms | 566.26 ms |
| fastembed bge-small | Hybrid, vector weight 2 | 67% | 67% | 83% | 0.700 | 125.49 ms | 730.03 ms |
| fastembed bge-small | Hybrid + reranker | 67% | 83% | 100% | 0.764 | 6070.19 ms | 10720.40 ms |
| none | Keyword only (BM25) | 17% | 67% | 67% | 0.361 | 0.66 ms | 2.51 ms |

_30 chunks, `memory` index, 3 timed runs per question and mode. Latency includes embedding the question; reranked rows rerank the top 20, timed on the scoring pass alone._
<!-- eval:end -->

How to read this, honestly:

- **These numbers come from the local, in-memory index**, produced by the script above on a
  laptop. The latency has no network in it. For the same run against a real Azure AI Search
  service, see the next section.
- **No configuration wins everywhere.** Each one fails on a different kind of question.
- **Paraphrases need a semantic embedder.** On the paraphrase set, fastembed with vector search
  finds the answer in the top 5 for all six questions, against two out of six for the lexical
  hash embedder. "Can temporary staff operate the high-lift trucks?" only works when the model
  knows that temporary staff are agency workers.
- **Hybrid search can hurt paraphrases.** With fastembed, hybrid drops two paraphrase answers
  out of the top 5 that vector search had found. BM25 finds nothing useful for those questions,
  so Reciprocal Rank Fusion promotes chunks that merely share a word with the question.
- **Weighting the vector side helps a semantic embedder and hurts a lexical one.** With
  `HYBRID_VECTOR_WEIGHT=2`, fastembed hybrid keeps its main-set results exactly and wins back one
  of the two lost paraphrases (Hit@5 67% to 83%). The hash embedder goes the other way: its
  vectors are a noisier copy of what BM25 already does, so giving them more say drops main-set
  Hit@1 from 90% to 75%. Hence the default stays 1, and 2 is the suggestion for fastembed or a
  hosted embedding model. That recommendation rests on one paraphrase question: it is a
  direction to test on your own documents, not a tuned constant. Weights 3 to 6 were tried
  during development and did no better.
- **A reranker beats every fusion setting, at a price.** Reordering the top 20 with the
  cross-encoder puts the right passage first for all 20 main-set questions with both embedders,
  and for 4 of the 6 paraphrases. It also undoes the hybrid paraphrase losses above: fastembed
  hybrid goes from 4 to 6 paraphrases in the top 5, and the lexical hash embedder catches up with
  fastembed. During development, vector and keyword search with the reranker reached the same
  main-set result, so the table only shows the hybrid rows. The price is latency: the
  cross-encoder reads 20 passages per question, which took 6 to 13 seconds on average on the
  laptop used here, against milliseconds for retrieval alone. That machine was slow when it ran
  (Python itself took several seconds to start), so read it as "far slower", not as a benchmark;
  it is why the reranker stays off by default.
- **Exact identifiers need BM25.** On the main set, whose questions mostly reuse the documents'
  wording, fastembed with vector search alone misses "What is form QF-17 used for?" and the
  lost access card question entirely. Hybrid recovers both. With the lexical hash embedder,
  hybrid lifts Hit@1 from 70% to 90%.
- **The semantic model costs latency, and the latency columns are noisy.** Embedding the
  question with fastembed on a laptop CPU made queries several times slower than with the hash
  embedder. Across three runs of the same code the mean latencies moved by a factor of 2 to 4
  (fastembed vector search measured between about 30 and 120 ms), while every hit rate stayed
  identical. Read the latency columns as orders of magnitude, not as exact figures.
- The sets are small (26 questions, 30 chunks): treat them as a regression check for the
  pipeline, not as a benchmark. Differences of one question move a rate by 5 to 17 points.

### Does it know when to say "I don't know"?

Retrieval scores say nothing about the answer itself. `eval/run_answer_eval.py` runs the whole
pipeline on the 26 answerable questions above and on 12 it cannot answer
(`eval/unanswerable.jsonl`): ten **near misses**, whose topic is in the documents but whose
fact is not ("How many days of paid annual leave do interns get?" when only employees are
covered), and two off-topic questions. An answer is correct when it cites the passage that
holds the fact; the right reply to an unanswerable question is "I don't know".

```powershell
python eval/run_answer_eval.py                  # local answerer, free
python eval/run_answer_eval.py --write-readme   # refresh the table below
```

<!-- answers:start -->
| Answerer | Search mode | Answered correctly | Wrong passage cited | Refused by mistake | Near misses refused | Off-topic refused |
|---|---|---|---|---|---|---|
| local extractive | Hybrid (vector + BM25, RRF) | 17/26 | 4/26 | 5/26 | 0/10 | 2/2 |
| local extractive | Keyword only (BM25) | 18/26 | 3/26 | 5/26 | 0/10 | 2/2 |
| local extractive | Vector only | 17/26 | 4/26 | 5/26 | 0/10 | 2/2 |
| `qwen2.5:3b` via Ollama | Hybrid (vector + BM25, RRF) | 15/26 | 8/26 | 3/26 | 9/10 | 2/2 |

_26 answerable and 12 unanswerable questions, `local` embeddings, top 5 passages._
<!-- answers:end -->

- **The local answerer does not know what it does not know.** It refuses both off-topic
  questions and none of the ten near misses: it quotes the closest sentence, so the interns
  question gets the employees' 25 days and the outdoor speed limit gets the indoor one. Its
  only test is word overlap, and a near miss overlaps by design. Spotting a missing fact takes
  a model that reads the passage, which is what the answerer prompt asks a real model to do.
- **A real model, even a small one, mostly does.** On 2026-12-28 the same script ran
  `qwen2.5:3b` (3B parameters, about 1.9 GB) on a laptop CPU through Ollama, which serves an
  OpenAI-compatible API, so the OpenRouter client only needed a different base URL. It refused
  9 of the 10 near misses; the one it answered swapped facts (asked how often the ammonia
  detectors are calibrated, it gave the monthly thermometer calibration). It refused 3
  answerable questions by mistake, against 5 for the local answerer.
- **Its weak spot is citing, not reading.** Most of its 8 "wrong passage" answers state the
  right fact (one hour, 7 degrees, 12 euros, 14:00, 600 euros) but cite another passage or none,
  so the script cannot credit them. A small model numbers its sources loosely; this column is
  where a larger model should gain most. Hybrid mode only, one run, about 30 minutes on CPU.
- To repeat it: install [Ollama](https://ollama.com), run `ollama pull qwen2.5:3b`, then set
  `MODEL_PROVIDER=openrouter`, `OPENROUTER_BASE_URL=http://localhost:11434/v1`,
  `OPENROUTER_CHAT_MODEL=qwen2.5:3b` and any non-empty `OPENROUTER_API_KEY`, and run
  `python eval/run_answer_eval.py --modes hybrid`. The same script with `azure_openai` or the
  real OpenRouter scores a hosted model (paid); that has not been run here.
- "Correct" means the cited passage holds the fact. The local answerer cites a whole chunk, so
  it can be counted correct while quoting a neighbouring sentence; read that column as an upper
  bound. Twelve questions are a smoke test, not a benchmark: write near misses for your own
  documents, they are where a RAG system fails quietly.

### Measured against a real Azure AI Search service

On 2026-12-15 the same evaluation ran once against a free-tier Azure AI Search service in
East US, queried from a laptop over the internet, and the service was then deleted. Ingestion
ran from the laptop with `SEARCH_BACKEND=azure_search`; 10 timed runs per question and mode.

| Embeddings | Search mode | Main Hit@1 | Main Hit@5 | Main MRR | Paraphrase Hit@5 | Mean latency |
|---|---|---|---|---|---|---|
| local hash | Vector only | 70% | 100% | 0.825 | 33% | 238 ms |
| local hash | Hybrid (Azure RRF) | 80% | 100% | 0.885 | 50% | 229 ms |
| fastembed bge-small | Vector only | 75% | 90% | 0.817 | 100% | 318 ms |
| fastembed bge-small | Hybrid (Azure RRF) | 75% | 100% | 0.854 | 67% | 250 ms |
| none | Keyword only (BM25) | 85% | 100% | 0.910 | 67% | 191 ms |

- **Vector search gives the same hit rates as the in-memory index** for both embedders, as
  expected: the embeddings are identical and 30 chunks are few enough for HNSW to be exact.
- **Keyword and hybrid rank a little lower than locally** (BM25 Hit@1 85% against 90%).
  Azure AI Search uses its own analyzer and BM25 parameters, and fuses with its own RRF, so the
  local index is an approximation of the service, not a copy.
- **Latency is now the network.** Every mode costs about 200 to 300 ms per question, against
  a few milliseconds locally; the difference between modes disappears in the round trip.
- A `POST /query` through the API with `QUERY_API_KEY` set returned 401 without the key and a
  grounded, cited answer with it. The Container Apps part of the deployment was not tested:
  the subscription used had its only Container Apps environment taken (see "Deploy to Azure").

A write-up of what the answer evaluation found, in Spanish: [docs/caso-de-estudio.md](docs/caso-de-estudio.md).

## Design decisions

- **Provider and index are separate settings.** "Which model" and "where the index lives" vary
  independently: Azure AI Search with local embeddings is a valid, nearly free deployment, and
  Azure OpenAI with the in-memory index is a valid way to test prompts.
- **Hybrid by default.** Azure AI Search runs the keyword and the vector query in one request and
  merges them with Reciprocal Rank Fusion. The in-memory index implements the same recipe
  (cosine + BM25 + RRF with k = 60), so local behaviour predicts cloud behaviour in kind, if not in numbers.
- **One knob for fusion, not a router.** `HYBRID_VECTOR_WEIGHT` maps to the vector query's
  `weight` in Azure AI Search, so the same setting works on both backends. Locally it multiplies
  the vector side's RRF term. Azure's documentation is not explicit about where the weight enters
  its fusion, so treat the local numbers for weights other than 1 as an estimate of the service's.
  Choosing the mode per question (hybrid when the question holds a code like "QF-17") was tried
  and dropped: a pattern that finds codes also fires on words like "PC", and it caught two
  questions out of 26.
- **Local mode is honest about what it is.** The local embedder hashes words and character
  n-grams: deterministic, dependency-free, lexical. The local "answerer" quotes the sentence that
  overlaps the question most. Both exist so the whole system runs and is tested without credentials;
  neither replaces a real model.
- **The UI is three static files.** No framework and no build step, served by the same FastAPI
  app, so the container stays one process. The page sends a Content-Security-Policy that allows
  only its own script and the same origin, and every piece of server text is inserted as text,
  never as HTML: a document cannot inject markup into the page through a cited passage.
- **Citations are structural, not decorative.** The model sees numbered passages and must cite `[n]`.
  The API maps each `[n]` back to file, page and text, drops numbers that were never offered, and
  reports `grounded: false` when an answer cites nothing or cites a passage it was not given.
  Chunks never cross a PDF page, so a citation always points at one page.
- **The index dimension follows the embedder.** The vector field is created at ingestion time with
  the length of the first embedding, so switching models needs no schema edit, only a re-ingest.
- **The index is its own record of what was ingested.** Each file's content hash, plus a signature of
  the chunking and embedding settings, is stored with its chunks, so there is no separate state to
  lose. Embeddings are computed before old chunks are deleted, and on Azure AI Search the hash is
  uploaded last, so an interrupted run is redone instead of passing for complete.
- **No tokenizer, no numpy in the default install.** Chunk sizes use the 0.75 words-per-token
  rule of thumb. The image stays small and cold starts after scale-to-zero stay short.
- **The semantic model is opt-in.** fastembed brings ONNX Runtime and a model download, so it
  lives in the `semantic` extra. It is left out of the container image too: a download on every
  cold start would undo the point of scaling to zero.
- **Keyless where Azure allows it cheaply.** The app pulls its image and reads blobs with a
  user-assigned managed identity. The search admin key and model keys are Container App secrets,
  injected by Bicep and never written to outputs or to the repository.
- **Nothing is open by default in the cloud.** `/ingest` needs `X-Admin-Key` and `/query` needs
  `X-API-Key`. On a cloud index the app refuses either endpoint when its key is not configured,
  so a deployment cannot end up public by forgetting a setting.
- **A global rate limit caps model spend.** `/query` allows `QUERY_RATE_LIMIT_PER_MINUTE` calls per
  minute in total, not per client. A per-client limit would need the caller's IP, which behind the
  Container Apps ingress means trusting a forwarded header that callers can forge. The aim here is
  a ceiling on the token bill, which a global counter guarantees. The key is checked first, so
  calls with a wrong key never use up the budget. The counter lives in memory, which is exact
  because the template runs at most one replica.

## Public demo on Hugging Face Spaces

`demo/space/` holds a Docker Space that runs the project in local mode: fastembed embeddings,
hybrid search and the extractive answerer, with no Azure service and no paid API. The index is
built into the image, queries are capped at 20 per minute across all visitors, and `POST /ingest`
stays closed because each start picks a random admin key.

```bash
HF_TOKEN=<token with write access> HF_SPACE=<user>/rag-azure-demo python scripts/publish_space.py
```

The script creates the Space if needed and uploads only `pyproject.toml`, `rag_azure/`,
`sample_docs/` and the two files in `demo/space/`. Hugging Face builds the image in a few minutes.

## Deploy to Azure

Requires the [Azure CLI](https://aka.ms/installazurecliwindows) and `az login`. The scripts are
written for Windows PowerShell 5.1 and also run on PowerShell 7.

```powershell
.\scripts\deploy.ps1
```

If script execution is blocked on your machine, run it as
`powershell -ExecutionPolicy Bypass -File .\scripts\deploy.ps1`.

That creates the resource group `rg-rag-azure` in `westeurope`, deploys `infra/main.bicep`,
builds the image in the cloud (`az acr build`, no local Docker needed), creates the Container App,
uploads `sample_docs/` to Blob Storage and calls `POST /ingest`. It prints the API URL at the end.

It also generates two keys and keeps them in the git-ignored `.deploy/` folder: one for
`POST /ingest` and one for `POST /query`. Calls to the deployed API need the query key:

```powershell
$key = (Get-Content .deploy\rg-rag-azure.querykey -Raw).Trim()
Invoke-RestMethod -Method Post -Uri https://<app-url>/query -Headers @{ "X-API-Key" = $key } `
  -ContentType application/json -Body '{"question": "What does alarm code D-315 mean?"}'
```

The web UI at `https://<app-url>/` asks for the same key in its "API key" field.
`-QueryRateLimitPerMinute` sets the global cap (30 by default, 0 turns it off).

| Resource | Tier | Role |
|---|---|---|
| Azure AI Search | Free | Vector + keyword index |
| Storage account | Standard LRS | `docs` blob container with the source documents |
| Container Apps | Consumption, 0 to 1 replicas | The FastAPI app |
| Container Registry | Basic (optional) | Holds the image |
| Log Analytics | Pay-as-you-go, capped at 1 GB/day | Container logs |
| Managed identity | - | Image pull and blob read without keys |

With a real model:

```powershell
$env:AZURE_OPENAI_API_KEY = "<key>"
.\scripts\deploy.ps1 -ModelProvider azure_openai -AzureOpenAiEndpoint https://<your-resource>.openai.azure.com
```

```powershell
$env:OPENROUTER_API_KEY = "<key>"
.\scripts\deploy.ps1 -ModelProvider openrouter
```

Keys are read from environment variables so they do not land in your shell history. The template
does not create an Azure OpenAI resource: bring an existing one with a chat and an embedding deployment.

Things to know before you run it:

- **One free search service per subscription.** If you already have one, the deployment fails;
  delete the other one or change the SKU in `infra/main.bicep` (Basic is billed).
- **Some subscriptions allow only one Container Apps environment in total**, across all regions
  (error `MaxNumberOfGlobalEnvironmentsInSubExceeded`). If you already run one for another
  project, the deployment fails during validation and creates nothing. Free up that slot or ask
  Azure support for a higher quota.
- **Some regions refuse new customers** (error `RequestDisallowedByAzure`, "not accepting new
  customers"), which happened with `westeurope`. Pick another region with `-Location`. If a
  failed attempt left an empty `rg-rag-azure` in the old region, delete it first, because the
  template deploys into the resource group's region.
- **Resource providers are registered for you.** A new subscription often has
  `Microsoft.Search` and others unregistered; the script registers what is missing.
- **Role assignments need Owner or User Access Administrator** on the subscription or resource group.
- **The first request after idle is slow** (a few seconds): that is the price of scaling to zero.
- This deployment has not been run as part of building this repository. The Bicep file is compiled
  and the scripts are parsed in CI, and the Azure adapters are tested against fakes, but nothing
  here was verified against a live subscription.

## Estimated cost

Rough figures for a demo with light traffic, using list prices at the time of writing. Check the
[Azure pricing calculator](https://azure.microsoft.com/pricing/calculator/) for your region.

| Resource | Estimate per month | Why |
|---|---|---|
| Azure AI Search (Free) | 0 USD | Free tier: 50 MB, 3 indexes |
| Container Apps | about 0 USD | Scales to zero; the monthly free grant (180,000 vCPU-seconds, 360,000 GiB-seconds, 2 million requests) covers a demo |
| Storage (LRS) | under 0.05 USD | A few megabytes of documents |
| Log Analytics | about 0 USD | First 5 GB per month are free; ingestion is capped at 1 GB/day |
| Container Registry (Basic) | about 5 USD | The only fixed cost. Avoid it with `-Image <public image>` |
| Model usage | per token | `local`: 0. Azure OpenAI / OpenRouter: a query sends roughly 1,000 input tokens, well under a cent with a small model |

So: **about 5 USD per month with the registry, close to zero without it**, plus model tokens if
you use a hosted model. Local mode costs nothing.

## Destroy everything

```powershell
.\scripts\destroy.ps1
```

Everything lives in one resource group, so the script lists what is in it, asks you to type the
group name, and deletes the group. Use `-Force` to skip the prompt and `-NoWait` to return
immediately. Confirm afterwards with:

```powershell
az group exists --name rg-rag-azure
```

## Tests and CI

```powershell
pip install -e ".[azure,dev]"
ruff check .
pytest
```

The tests run fully offline in local mode. The Azure AI Search and Blob adapters are exercised
against in-process fakes using the real SDK model classes. GitHub Actions runs lint, tests and the
local evaluation on Python 3.11 and 3.13, compiles the Bicep file, parses the PowerShell scripts,
builds the Docker image and smoke-tests it.

## Project layout

```text
rag_azure/
  load.py, chunk.py     document loading and chunking (from rag-over-your-docs)
  embeddings.py         local hash, fastembed and OpenAI-compatible embedders
  llm.py                prompt with [n] citations, chat and extractive answerers
  index/                memory.py (cosine + BM25 + RRF), azure_search.py
  pipeline.py           ingest() and query()
  rerank.py             optional cross-encoder pass (fastembed)
  api.py                FastAPI app
  web/                  the web UI: plain HTML, CSS and JS, no build step
  evaluation.py         hit@k, MRR, latency; answer and refusal scoring
eval/                   20 + 6 answerable and 12 unanswerable questions, two scripts
infra/main.bicep        AI Search, Storage, Container Apps, optional registry
scripts/                deploy.ps1, destroy.ps1, publish_space.py
demo/space/             Dockerfile and README of the Hugging Face Space
sample_docs/            fictional documents used by the demo and the evaluation
```

## Limitations and next steps

- The default local embedder is lexical; the semantic one (fastembed) is opt-in and not in the Azure container image (the Space demo uses it).
- The reranker is local and runs on the CPU of whatever serves the API, so it adds seconds per
  question there. Azure AI Search's semantic ranker would move that work to the service; it is
  not used here. The container image does not ship the reranker.
- Two paraphrases still miss first place with every configuration, reranker included.
- Incremental ingestion is tested against a fake of the Azure AI Search client, not a live service:
  the measurements above predate it. While a changed file is being replaced, its chunks are briefly
  missing from the index.
- Files are identified by name, so two files with the same name in different subfolders are treated as one.
- The answer evaluation has only been run with the local answerer, which refuses none of the
  near-miss questions. Scoring a real model on it, and an LLM judge for faithfulness, are the
  natural next layers.

## License

MIT

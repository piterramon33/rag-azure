# rag-azure

[![CI](https://github.com/piterramon33/rag-azure/actions/workflows/ci.yml/badge.svg)](https://github.com/piterramon33/rag-azure/actions/workflows/ci.yml)

Question answering over your own documents, with **Azure AI Search** as a vector and
hybrid index and answers that **cite the fragment they came from**.

It is the Azure version of [rag-over-your-docs](https://github.com/piterramon33/rag-over-your-docs):
same loading and chunking code, but the index, the model provider and the hosting are
now swappable, and there is a **local mode that needs no account and costs nothing**.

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
| `EMBEDDING_PROVIDER` | same, defaults to `MODEL_PROVIDER` | Who embeds text |
| `SEARCH_BACKEND` | `memory`, `azure_search` | Where chunks are indexed |
| `SEARCH_MODE` | `hybrid`, `vector`, `keyword` | Default retrieval mode (also per request) |

## Run it locally (no Azure account, no cost)

Requires Python 3.11 or newer.

```powershell
git clone https://github.com/piterramon33/rag-azure
cd rag-azure
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

python -m rag_azure.ingest            # load -> chunk -> embed -> index (sample_docs/)
uvicorn rag_azure.api:app             # http://127.0.0.1:8000/docs
```

In a second terminal:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/query -ContentType application/json `
  -Body '{"question": "What does alarm code D-315 mean?"}' | ConvertTo-Json -Depth 5
```

With no `.env` file the defaults are `MODEL_PROVIDER=local` and `SEARCH_BACKEND=memory`.
Put your own `.pdf`, `.md` or `.txt` files in a folder and run `python -m rag_azure.ingest path\to\folder`.
`sample_docs/` holds eight fictional documents so everything works out of the box.

### API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness, plus which providers are active |
| `POST /query` | `{"question", "mode"?, "top_k"?}` returns the answer, the cited fragments, a `grounded` flag and the latency |
| `POST /ingest` | Rebuilds the index from `DOCS_DIR`, or from the blob container when one is configured. Requires the `X-Admin-Key` header when `ADMIN_API_KEY` is set, and is refused on a cloud index without one |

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

`eval/questions.jsonl` has 20 questions over the sample documents, each with the expected
answer, the file it lives in and a pattern that identifies the passage. A question is a
**hit at k** when one of the top-k chunks comes from the right file and contains that passage.
No LLM is involved, so the numbers isolate the retriever.

```powershell
python eval/run_eval.py                  # print the table
python eval/run_eval.py --write-readme   # also refresh the table below
```

<!-- eval:start -->
_20 questions over 30 chunks. Setup: `local` embeddings, `memory` index, 20 timed runs per question._

| Search mode | Hit@1 | Hit@3 | Hit@5 | MRR | Mean latency | p95 latency |
|---|---|---|---|---|---|---|
| Vector only | 70% | 90% | 100% | 0.825 | 6.97 ms | 11.16 ms |
| Hybrid (vector + BM25, RRF) | 90% | 95% | 100% | 0.927 | 6.56 ms | 8.84 ms |
| Keyword only (BM25) | 90% | 95% | 100% | 0.927 | 0.35 ms | 0.51 ms |
<!-- eval:end -->

How to read this, honestly:

- **These numbers come from local mode**: lexical hash embeddings and a brute-force in-memory
  index. They were produced by the script above on a laptop, not by Azure AI Search, and the
  latency has no network in it. Against Azure AI Search the latency will be
  dominated by the network round trip and by the embedding call. Run the same script with
  `SEARCH_BACKEND=azure_search` to measure your own deployment (that makes billable calls).
- **Hybrid beats vector-only at rank 1** (90% vs 70%). In four questions the right chunk was
  second for the vector query and BM25 pulled it to first (for example "How much is charged for a
  missing Euro pallet?"). Both find the answer within the top 5 for every question.
- **Keyword-only reaches the same totals as hybrid, on different questions.** BM25 alone ranks the
  `E-204` alarm first, where hybrid has it third because the vector side votes for other chunks.
  Hybrid ranks "When does a sick employee need a doctor's note?" first, where BM25 alone has it
  third. The local embedder is itself lexical, so fusion has less to add than it would with a
  semantic model.
- **The hardest question is a paraphrase.** "Above what temperature are chilled deliveries
  rejected?" (the document says "refused") lands at rank 4 or 5 in every mode. That is the kind
  of miss a semantic embedder is for.
- The set is small (20 questions, 30 chunks): treat it as a regression check for the pipeline,
  not as a benchmark.

## Design decisions

- **Provider and index are separate settings.** "Which model" and "where the index lives" vary
  independently: Azure AI Search with local embeddings is a valid, nearly free deployment, and
  Azure OpenAI with the in-memory index is a valid way to test prompts.
- **Hybrid by default.** Azure AI Search runs the keyword and the vector query in one request and
  merges them with Reciprocal Rank Fusion. The in-memory index implements the same recipe
  (cosine + BM25 + RRF with k = 60), so local behaviour predicts cloud behaviour in kind, if not in numbers.
- **Local mode is honest about what it is.** The local embedder hashes words and character
  n-grams: deterministic, dependency-free, lexical. The local "answerer" quotes the sentence that
  overlaps the question most. Both exist so the whole system runs and is tested without credentials;
  neither replaces a real model.
- **Citations are structural, not decorative.** The model sees numbered passages and must cite `[n]`.
  The API maps each `[n]` back to file, page and text, drops numbers that were never offered, and
  reports `grounded: false` when an answer cites nothing or cites a passage it was not given.
  Chunks never cross a PDF page, so a citation always points at one page.
- **The index dimension follows the embedder.** The vector field is created at ingestion time with
  the length of the first embedding, so switching models needs no schema edit, only a re-ingest.
- **No tokenizer, no numpy.** Chunk sizes use the 0.75 words-per-token rule of thumb. The image
  stays small and cold starts after scale-to-zero stay short.
- **Keyless where Azure allows it cheaply.** The app pulls its image and reads blobs with a
  user-assigned managed identity. The search admin key and model keys are Container App secrets,
  injected by Bicep and never written to outputs or to the repository.
- **`/ingest` is closed by default in the cloud.** It needs `X-Admin-Key`, and the app refuses to
  rebuild a cloud index when no admin key is configured.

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
  embeddings.py         local hash embedder, OpenAI-compatible embedder
  llm.py                prompt with [n] citations, chat and extractive answerers
  index/                memory.py (cosine + BM25 + RRF), azure_search.py
  pipeline.py           ingest() and query()
  api.py                FastAPI app
  evaluation.py         hit@k, MRR, latency
eval/                   20 questions and the comparison script
infra/main.bicep        AI Search, Storage, Container Apps, optional registry
scripts/                deploy.ps1, destroy.ps1
sample_docs/            fictional documents used by the demo and the evaluation
```

## Limitations and next steps

- The local embedder is lexical. A small ONNX sentence model would make local mode semantic at the cost of a download.
- No reranker: Azure AI Search's semantic ranker is not used here.
- One index, rebuilt in full on every ingestion. Incremental updates would need per-document deletes.
- The evaluation scores retrieval only. An LLM judge for faithfulness is the natural next layer.

## License

MIT

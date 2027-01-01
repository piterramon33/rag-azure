---
title: RAG Azure demo
emoji: 📄
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Ask the sample documents; every answer cites its passage
---

# RAG Azure, local-mode demo

Ask questions about eight sample documents of a fictional cold-storage company.
Every answer quotes the passage it comes from, and the demo says so when the
documents do not hold the answer.

This demo runs [rag-azure](https://github.com/piterramon33/rag-azure) in local mode:
local embeddings (`BAAI/bge-small-en-v1.5`), hybrid search (vector + BM25, fused with RRF)
and the extractive answerer. It uses no Azure service and no paid API. The Azure version
swaps in Azure AI Search and Azure OpenAI; see the repository.

Limits: queries are capped at 20 per minute across all visitors, and the index cannot be
changed from the page.

What to expect from local mode: the extractive answerer returns the sentence that best
matches the question, so it can answer from a nearby passage instead of the right one, and
it rarely says "I don't know". The repository's evaluation measures both, and shows a small
open model (`qwen2.5:3b`) refusing 9 of 10 questions whose answer is not in the documents.
The example questions under the search box are a good start.

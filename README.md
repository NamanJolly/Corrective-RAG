# Corrective RAG

Corrective RAG is a retrieval-augmented generation workflow that does more than answer a question from a vector store. It first checks whether the retrieved context is actually good enough, then decides whether to refine the retrieved passages, rewrite the query for web search, or mark the query as ambiguous. The goal is to reduce hallucinations and improve answer quality when a single retrieval pass is not reliable.

## Why This Project Matters

Standard RAG assumes that the first retrieval result is sufficient. In practice, that assumption often fails for vague questions, underspecified prompts, or topics that are not well covered in the local corpus. This project shows how to make a RAG system more dependable by adding control logic around retrieval quality.

The main significance of this design is:

- Better answer grounding by checking whether retrieved chunks are truly relevant.
- Lower hallucination risk by rejecting weak or mixed evidence before generation.
- Fallback coverage for out-of-corpus questions through web search.
- More transparent behavior because the system can explain when a query is ambiguous.

## Project Structure

The notebooks build the system in stages:

1. `1_basic_rag.ipynb` - baseline RAG over a local document collection.
2. `2_retrieval_refinement.ipynb` - adds retrieval refinement with LLM-based filtering.
3. `3_retrieval_evaluator.ipynb` - introduces a retrieval evaluator that scores relevance and routes the workflow.
4. `4_web_search_refinement.ipynb` - adds web search as an external knowledge source.
5. `5_query_rewrite.ipynb` - rewrites user questions into search-friendly web queries.
6. `6_ambiguous.ipynb` - combines the evaluator, rewrite, web search, and ambiguity routing into one corrective flow.

The `documents/` folder contains the source material used by the notebooks.

## Core Terminology

### RAG: Retrieval-Augmented Generation

RAG combines retrieval from a knowledge base with generation from an LLM. Instead of asking the model to answer from its internal weights alone, the system retrieves relevant context first and then prompts the model with that context.

### Corrective RAG

Corrective RAG adds a decision layer on top of ordinary RAG. That layer inspects retrieval quality and changes the workflow when the evidence is weak, incomplete, or ambiguous.

### Document Loader

The notebooks use `PyPDFLoader` to read PDF documents. This converts source files into LangChain document objects that can be split and embedded.

### Text Splitter

`RecursiveCharacterTextSplitter` breaks long documents into smaller chunks. Chunking is important because embeddings and retrieval work better on compact passages than on full books or large PDFs.

### Embeddings

`OpenAIEmbeddings` converts text into vectors. Similar texts end up near each other in vector space, which makes semantic search possible.

### Vector Store

`FAISS` stores embedding vectors and supports fast nearest-neighbor similarity search. In this project it acts as the internal knowledge index.

### Retriever

The retriever queries the vector store and returns the top matching chunks. The notebooks use similarity search with `k=4`, meaning the top four candidate chunks are passed into the next stage.

### LLM Judge / Evaluator

The evaluator is an LLM prompt that scores retrieved chunks and decides whether they are relevant, need refinement, or are ambiguous. This is the corrective mechanism that keeps weak retrieval from flowing directly into generation.

### Query Rewrite

Query rewrite transforms a user question into a search-oriented keyword query. This is useful when the original wording is conversational but the web search engine works better with compact terms.

### Web Search

`TavilySearchResults` is used as the web search tool. It expands the system beyond the local corpus when the internal documents are insufficient.

### Structured Output

Several notebooks use structured LLM outputs so the workflow can branch deterministically. The evaluator and rewrite steps return machine-readable JSON-like objects instead of free-form text.

### Ambiguous Routing

When the evaluator cannot confidently label a query as clearly relevant or clearly irrelevant, the workflow can route to an `ambiguous` state. This is useful because forcing a bad answer is often worse than admitting uncertainty.

## Workflow Summary

The full corrective flow works like this:

1. Load and chunk the source documents.
2. Embed the chunks and build a FAISS vector index.
3. Retrieve the most similar chunks for the user question.
4. Score or filter the retrieved chunks with an LLM judge.
5. If the local evidence is strong, generate the answer from the refined context.
6. If the evidence is weak or unclear, either rewrite the question for web search or mark it ambiguous.
7. If web search is needed, fetch external context, refine it, and generate the final answer.

This design is significant because it treats retrieval as a decision problem, not just a similarity lookup.

## Technical Stack

- Python notebooks for experimentation and step-by-step development.
- LangChain for document loading, prompts, retrievers, and chains.
- FAISS for vector similarity search.
- OpenAI embeddings and chat models for semantic retrieval and reasoning.
- Tavily web search for fallback external evidence.
- LLM-based structured routing for corrective control flow.

## Implementation Notes

- Embeddings used in the notebooks are based on `text-embedding-3-large`.
- Generation uses `gpt-4o-mini` with temperature set to `0` for more stable outputs.
- Retrieval commonly uses similarity search with `k=4` to keep the context window focused.
- Some notebooks rely on `with_structured_output(...)` to force consistent routing fields.

## How To Use The Notebooks

Open the notebooks in order if you want to understand the progression from basic RAG to corrective routing. Each notebook introduces one additional layer of control, so the repository reads like a miniature curriculum:

- baseline retrieval first,
- refinement second,
- evaluation and routing third,
- external search and rewrite after that,
- and finally the ambiguous-case orchestration.

## Conceptual Takeaway

The core idea behind this project is that answer quality depends on more than generation quality. A good RAG system must also judge retrieval quality, recognize uncertainty, and choose a better path when the first answer path is weak. That makes the system more reliable for real-world questions where the relevant evidence is incomplete, noisy, or split across internal and external sources.

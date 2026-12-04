# game-rag never calls a language model

- **Status:** Accepted
- **Date:** 2026-12-04

## Context

RAG frameworks usually own the whole loop: they call a model provider,
often through an agent that decides when to search with tool calls, and the
ranking, chunking and prompt formatting are buried inside. A game cannot
work that way:

- The model is the game's choice and may be anything — a small local model
  behind Ollama, vLLM, TensorRT-LLM or llama.cpp, or a frontier model behind
  an API. Ripple Effect's own setup is fully local, but the library must not
  assume it.
- The small local models a game can afford are not trusted to drive tool
  calls. *When* to retrieve and *what to do with the result* are gameplay
  decisions, and the engine makes them.
- Scoring, chunking and prompt formatting are where a game's behaviour is
  tuned. Hidden, they cannot be.

## Decision

1. **No provider code, ever.** No crate of this workspace sends a request to
   a language model or depends on a provider's SDK. game-rag answers a
   query with retrieved context and, if asked, a formatted prompt fragment;
   the caller sends it wherever it likes.
2. **The engine drives augmentation.** The API is called, it returns; it
   never calls back into the game, owns a loop, or assumes an agent or tool
   calls exist. Like Ripple Effect's engine, it imposes no protocol on its
   host and starts no threads of its own.
3. **A component, not a framework.** game-rag ships everything it needs to
   work — the embedding model runtime ([*embeddings-are-onnx-on-the-cpu*](embeddings-are-onnx-on-the-cpu.md)),
   the chunkers, the scorers, the formatters — so a host plugs in nothing to
   get started. Each stage is still a separate, documented step with its
   parameters exposed, and can be replaced: the experience is low-level by
   design.
4. **Every result explains itself.** A retrieved chunk carries the
   breakdown of its score, so a designer can see why an NPC said what it
   said.

## Consequences

- Ripple Effect's AI-persona system is a plugin for its engine built *on*
  this library; that is where personas, scenes and prompts-as-gameplay live,
  not here.
- Embedding is the one model this library runs, because retrieval cannot
  happen without it, and it runs in-process.
- Anything that would make this a framework — an agent loop, a provider
  adapter, a chat history — is out of scope. A request for one is answered
  with the hook that lets the host build it.

## Options considered

- **Pluggable provider adapters in optional crates.** Even optional, they
  would make the library's tests, docs and issues about providers. Rejected.
- **Tool-call retrieval (the model asks).** Assumes a model capable of it
  and gives the gameplay decision to the model. Rejected.

# Security

## Reporting a vulnerability

Please **do not open a public issue**. Report it privately through
[GitHub's security advisories](https://github.com/ConnectingTheDots-DCWK/game-rag/security/advisories/new).
You will get an acknowledgement within a week, and a fix or a plan for one
as soon as the problem is understood.

## What counts

`game-rag` reads game content and assembles text for a language model, so
beyond the usual memory-safety and denial-of-service bugs, these are in
scope:

- Content from one scope (a save, a player, an NPC's private knowledge)
  retrievable from another scope it should be isolated from.
- A crafted corpus or query that makes indexing or retrieval exhaust memory
  or time far beyond its size.

Prompt injection *carried by* retrieved content is a property of the model
consuming it, but if `game-rag` makes it easier than it needs to be, we want
to hear about it.

## Supported versions

Before 1.0, only the latest release receives fixes.

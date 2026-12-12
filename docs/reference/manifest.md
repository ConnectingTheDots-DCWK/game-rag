# The bake manifest

A manifest lists one locale's documents for `game-rag-bake` to bake into a
pack. It is the contract between a game's content and game-rag: an exporter
writes one manifest per locale, and game-rag never reads an engine's own
files (ADR
[*labels-are-the-hosts-and-aliases-are-baked*](../adrs/labels-are-the-hosts-and-aliases-are-baked.md)).
How to write the lore itself is in [the writing guide](../guides/writing-lore.md).

```sh
game-rag-bake check manifest.en-US.json          # what is wrong, no model needed
game-rag-bake check manifest.en-US.json --json   # the same, for a tool
game-rag-bake manifest.en-US.json --model <dir> -o en-US.pack
```

## Example

```json
{
  "locale": "en-US",
  "documents": [
    {
      "id": "1bfe4923-974a-5ed6-a59a-ad4557516979",
      "key": "world/places/whiterun",
      "title": "Whiterun",
      "path": "whiterun/en-US.md",
      "aliases": ["Dragonsreach", "the Jarl's city"],
      "importance": 1.5,
      "story_time": 4450,
      "links": ["a8a9611e-9bf5-5b24-9cf4-6c0601c9745e"],
      "valid": { "from": 1200 },
      "periods": [
        { "heading": ["Whiterun", "The siege"], "valid": { "from": 4450, "to": 4451 } }
      ]
    }
  ]
}
```

## Fields

A field the manifest does not name is refused, so a typo is an error, not a
value silently left out.

### The manifest

| Field | Type | | |
| --- | --- | --- | --- |
| `locale` | string | required | The language the documents are written in, as a BCP 47 tag (`en-US`). The pack records it. |
| `documents` | array | required | The documents, in any order. |

### A document

| Field | Type | | |
| --- | --- | --- | --- |
| `id` | UUID | required | The document's identity: the same in every locale's manifest, since it names the subject, not the text. Scopes are granted and loaded by it (ADR [*selection-is-by-document-id*](../adrs/selection-is-by-document-id.md)). Unique within the manifest, and across every pack a game opens together. |
| `key` | string | optional | A name for people and tools, such as the file it came from. Not baked. |
| `title` | string | required | Its title in this locale. The top of every chunk's heading path, so it is embedded with every section. |
| `text` or `path` | string | one required | Its Markdown, as text or as a path relative to the manifest. Exactly one of the two. |
| `aliases` | array of string | default `[]` | The other names it goes by, in any language. The pack keeps each once, trimmed, compared without case, and without the title. Retrieval does not use them ([aliases](../research/aliases/)); the host reads them as `DocumentMeta::aliases`. |
| `importance` | number | default `0` | The author's weight for it: 0 is neutral, positive ranks it higher, negative lower. Scored through `tanh`, so it saturates around ±3. |
| `story_time` | integer | optional | Where it sits in the story, in the game's own units (years, days, chapters: anything that only grows). The closer it is to the query's `now`, at or before it, the higher it ranks. |
| `links` | array of UUID | default `[]` | Documents it refers to. A strong hit may bring the linked document's best chunk with it, if the scope has it loaded. A link to a document no open pack holds is never followed. |
| `valid` | interval | default: always | When its subject is true in the world (ADR [*what-has-not-happened-is-not-retrieved*](../adrs/what-has-not-happened-is-not-retrieved.md)). A query asked at a `now` before `from` does not retrieve it; one at or after `to` retrieves it as past. |
| `periods` | array of period | default `[]` | Sections true at other times than the document. |

### An interval

| Field | Type | | |
| --- | --- | --- | --- |
| `from` | integer | optional | When it begins to hold, in `story_time`'s units. Absent: it always has. |
| `to` | integer | optional | When it stops holding, exclusive. Absent: it still does. Must be after `from`. |

### A period

| Field | Type | | |
| --- | --- | --- | --- |
| `heading` | array of string | required | The section's heading path as docling reads the Markdown: from the document's title down, each heading's text as written in this locale, without any anchor. It covers the section and every section nested in it, unless a deeper period names one of those. |
| `valid` | interval | required | When the section is true. |

## Diagnostics

`check` reports every problem. A bake runs the same checks and refuses on
the first error, before it embeds anything. The codes are stable, so a tool
can act on them; the messages are for people and may change.

| Code | Severity | Meaning |
| --- | --- | --- |
| `manifest` | error | The file is not a manifest: not JSON, a missing field, or one it does not name. Reported by the CLI only, which could not read a manifest to check. |
| `locale` | error | The locale is empty. |
| `duplicate-id` | error | Two documents share an id. |
| `title` | error | A document's title is empty. |
| `interval` | error | A `valid` or a period's interval does not begin before it ends. |
| `source` | error | A document's `path` cannot be read. |
| `convert` | error | A document's Markdown could not be converted. |
| `empty` | error | A document has no text to retrieve. |
| `period-heading` | error | A period names a heading path no section with text is under: a typo, a heading changed in this locale, or a section with no text of its own or below it. |
| `link-self` | warning | A document links to itself. The link is never followed. |
| `link-unknown` | warning | A document links to an id this manifest does not hold. Another pack the game opens alongside may hold it; otherwise the link is never followed. |
| `alias-redundant` | warning | Some of a document's aliases repeat its title or another alias (ignoring case), or are empty. The bake drops them. |

`--json` prints an array of objects with `severity` (`error` or `warning`),
`code`, `document` (its id, or `null`) and `message`. The command exits 1 if
any diagnostic is an error, and 0 otherwise.

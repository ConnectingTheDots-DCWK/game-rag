# Provenance and licence

The UESP corpus is about 300 pages of the Lore namespace of the Unofficial
Elder Scrolls Pages (https://en.uesp.net/wiki/Lore:Main_Page): the pages the
Lore:Skyrim article links to, about the world's places, people, factions,
history, gods and the books written inside it. UESP's text is licensed
under Creative Commons Attribution-ShareAlike 2.5
(https://creativecommons.org/licenses/by-sa/2.5/), by the UESP's
contributors. Each page's URL, where its authors are listed in its history,
is in `pages.json`. The Elder Scrolls is a trademark of ZeniMax Media; the
corpus is used only to measure retrieval and is not a game.

**The pages are not in this repository.** CC BY-SA is a share-alike licence
and this repository is MIT OR Apache-2.0, so the pages are downloaded into
`.cache/corpora/uesp/` by `fetch.py` (through the wiki's MediaWiki API) and
never committed. Only these files are committed:
- `fetch.py`;
- `pages.json`: which pages, the revision each was taken at, its kind, and
  the SHA-256 of the text the suite was made against;
- the suites `testbed/suites/uesp.*.json`, whose questions were written by
  a model about the pages.

`fetch.py` takes each page's plain text from the API's TextExtracts, which
drops tables, images and templates, and keeps the prose, the section
headings and the links between the selected pages.

```sh
python3 -I testbed/corpora/uesp/fetch.py
cargo run --release -p game-rag-testbed -- run testbed/suites/uesp.en.json
```

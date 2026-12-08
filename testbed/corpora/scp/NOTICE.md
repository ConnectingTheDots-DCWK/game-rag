# Provenance and licence

The SCP corpus is about 200 articles from the SCP Foundation wiki
(https://scp-wiki.wikidot.com). They are licensed under Creative Commons
Attribution-ShareAlike 3.0 (https://creativecommons.org/licenses/by-sa/3.0/).
Each article's author and URL are in `pages.json`.

**The articles are not in this repository.** CC BY-SA is a share-alike
licence and this repository is MIT OR Apache-2.0, so the articles are
downloaded into `.cache/corpora/scp/` by `fetch.py` (from the scp-data
export at https://scp-data.tedivm.com) and never committed. Only these
files are committed:
- `fetch.py`;
- `pages.json`: which pages, their authors, their object classes, and the
  SHA-256 of the HTML the suite was made against;
- the suite `testbed/suites/scp.en.json`, whose questions were written by
  a model about the articles.

`fetch.py` converts each article's HTML to Markdown. It removes the wiki's
licence box, rating widget, navigation and images, and keeps the text,
headings and links between the selected articles.

```sh
python3 -I testbed/corpora/scp/fetch.py
cargo run --release -p game-rag-testbed -- run testbed/suites/scp.en.json
```

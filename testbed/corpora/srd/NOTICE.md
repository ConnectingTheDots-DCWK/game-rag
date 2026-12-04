# Provenance and licence

This work includes material taken from the System Reference Document 5.1
("SRD 5.1") by Wizards of the Coast LLC and available at
https://dnd.wizards.com/resources/systems-reference-document. The SRD 5.1 is
licensed under the Creative Commons Attribution 4.0 International License,
available at https://creativecommons.org/licenses/by/4.0/legalcode.

The Italian text is from the official Italian edition of the SRD 5.1
(https://dnd.wizards.com/it/resources/systems-reference-document), under
the same licence.

What is here, and how it differs from the source:

- `en-US/` and `it-IT/`: the 318 spells of the "Spell Descriptions" chapter
  found in both PDFs (`SRD_CC_v5.1.pdf` and `SRD_CC_v5.1_IT.pdf`, SHA-256
  pinned in `extract.py`), one Markdown file per spell and language. The
  text was extracted with `pdftotext` and reflowed. Line breaks, page
  footers and the PDFs' typographic hyphens were removed, and the four stat
  lines were set as bold labels. *Dominate Person* is missing: its two
  editions disagree on the details used to pair spells.
- `classes.json`: each class's spells, from the English "Spell Lists"
  chapter.
- The Italian files were paired with the English ones by `extract.py`.
  Spells were matched within groups of the same level, school, ritual tag
  and components, and an embedding model decided inside each group. A
  pairing error is possible, though a check of 40 pairs found none.

Regenerate with `python3 -I testbed/corpora/srd/extract.py`, then run
`game-rag-testbed manifests`.

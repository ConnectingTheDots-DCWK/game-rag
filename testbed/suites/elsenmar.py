"""Writes the three Elsenmar suites from one table, so their judgements
cannot drift apart:

- elsenmar.en.json     English questions, English pack
- elsenmar.it.json     Italian questions, Italian pack
- elsenmar.it-en.json  Italian questions, English pack (cross-lingual)

    python3 testbed/suites/elsenmar.py

Grades follow testbed/README.md: 2 answers it, 1 is useful context. A query
with `scope` is asked by someone who may know only those documents: the
run must not return any other, and its judgements name only those.

Written by the retriever's author, over a corpus of 17 short passages that
are all about one gate, one night and one city: a regression suite and a
first look, not a benchmark to quote against other systems.
"""

import json
from pathlib import Path

GATES = "at-elsenmars-gates-"
SHELTER = "seeking-shelter-"
WANTED = "wanted-in-elsenmar-"

ALL_GATES = [GATES + k for k in (
    "closing-an-eye-maybe-two", "cut-down-at-the-gate", "drop-the-gate",
    "inside-the-walls", "path-of-least-resistance", "reaching-elsenmar-s-gates",
    "the-captain-first", "there-will-be-blood", "up-for-some-parkour",
    "victorious-but-at-a-price")]
ALL_SHELTER = [SHELTER + k for k in (
    "a-bed-of-a-kind", "rain-on-the-ninth-bell", "sermon-and-straw", "the-salt-cask")]
ALL_WANTED = [WANTED + k for k in (
    "a-handful-of-paper", "let-it-stand", "the-face-on-the-notice")]

# (id, English, Italian, {document: grade}, scope or None)
QUERIES = [
    ("why-turned-away",
     "Why is the gate-captain turning travellers away?",
     "Perché il capitano della porta respinge i viaggiatori?",
     {GATES + "reaching-elsenmar-s-gates": 2}, None),
    ("why-come",
     "What did I cross the Reach to find?",
     "Che cosa sono venuto a cercare attraversando la Distesa?",
     {GATES + "reaching-elsenmar-s-gates": 2, GATES + "victorious-but-at-a-price": 1}, None),
    ("bribe",
     "Can I pay the guards to look the other way?",
     "Posso pagare le guardie perché chiudano un occhio?",
     {GATES + "closing-an-eye-maybe-two": 2}, None),
    ("purse",
     "How much money do I have on me?",
     "Quanto denaro ho con me?",
     {GATES + "closing-an-eye-maybe-two": 2}, None),
    ("climb",
     "Is there a way over the wall without going through the gate?",
     "C'è un modo di scavalcare le mura senza passare dalla porta?",
     {GATES + "up-for-some-parkour": 2, GATES + "inside-the-walls": 1}, None),
    ("stop-pursuit",
     "How do I stop the soldiers from following me through the gatehouse?",
     "Come impedisco ai soldati di seguirmi attraverso il corpo di guardia?",
     {GATES + "drop-the-gate": 2, GATES + "there-will-be-blood": 1}, None),
    ("how-many-guards",
     "How many guards are there at the gate?",
     "Quante guardie ci sono alla porta?",
     {GATES + "there-will-be-blood": 2}, None),
    ("kill-captain",
     "What happens if I strike the captain down first?",
     "Che succede se abbatto per primo il capitano?",
     {GATES + "the-captain-first": 2, GATES + "there-will-be-blood": 1}, None),
    ("wounded",
     "What does it feel like when the captain's blade gets me?",
     "Che cosa si prova quando la lama del capitano mi colpisce?",
     {GATES + "cut-down-at-the-gate": 2}, None),
    ("inside-unnoticed",
     "Where do I end up once I am inside without anyone noticing?",
     "Dove mi ritrovo una volta dentro senza che nessuno se ne accorga?",
     {GATES + "inside-the-walls": 2, GATES + "path-of-least-resistance": 1}, None),
    ("lamplighter",
     "Who is lighting the lamps along the back streets?",
     "Chi sta accendendo i lampioni nei vicoli?",
     {GATES + "path-of-least-resistance": 2}, None),
    ("uphill",
     "Why should I keep away from the upper city?",
     "Perché dovrei stare lontano dalla parte alta della città?",
     {GATES + "path-of-least-resistance": 2}, None),
    ("word-spreads",
     "Is news of what I did at the gate getting around?",
     "La notizia di quello che ho fatto alla porta si sta diffondendo?",
     {GATES + "victorious-but-at-a-price": 2, GATES + "the-captain-first": 1,
      WANTED + "the-face-on-the-notice": 1}, None),
    ("roof",
     "Where can I find a roof for the night?",
     "Dove posso trovare un tetto per la notte?",
     {SHELTER + "rain-on-the-ninth-bell": 2, SHELTER + "the-salt-cask": 1,
      SHELTER + "sermon-and-straw": 1}, None),
    ("almshouse",
     "What is it like to spend the night at the almshouse?",
     "Com'è passare la notte all'ospizio?",
     {SHELTER + "sermon-and-straw": 2, SHELTER + "rain-on-the-ninth-bell": 1}, None),
    ("tavern",
     "What kind of place is the tavern on Cask Row?",
     "Che posto è la taverna di Cask Row?",
     {SHELTER + "the-salt-cask": 2, SHELTER + "rain-on-the-ninth-bell": 1}, None),
    ("fireside",
     "Is there a seat free by the fire?",
     "C'è un posto libero vicino al fuoco?",
     {SHELTER + "the-salt-cask": 2}, None),
    ("watched",
     "Is anyone at the inn wary of me?",
     "Qualcuno alla locanda diffida di me?",
     {SHELTER + "the-salt-cask": 2}, None),
    ("rest",
     "Do I get any rest tonight?",
     "Riesco a riposare stanotte?",
     {SHELTER + "a-bed-of-a-kind": 2}, None),
    ("rain-stops",
     "When does the rain let up?",
     "Quando smette di piovere?",
     {SHELTER + "a-bed-of-a-kind": 2, SHELTER + "rain-on-the-ninth-bell": 1}, None),
    ("bounty",
     "Is there a reward for catching me?",
     "C'è una taglia sulla mia testa?",
     {WANTED + "the-face-on-the-notice": 2, WANTED + "a-handful-of-paper": 1}, None),
    ("tear-notice",
     "What happens if I rip the wanted notice off the board?",
     "Che succede se strappo l'avviso di taglia dalla bacheca?",
     {WANTED + "a-handful-of-paper": 2}, None),
    ("description",
     "Did the clerks get a good description of me?",
     "Gli scrivani hanno avuto una buona descrizione di me?",
     {WANTED + "let-it-stand": 2, WANTED + "the-face-on-the-notice": 1}, None),
    ("watch-rounds",
     "When does the watch start its rounds?",
     "Quando comincia il giro della guardia?",
     {SHELTER + "rain-on-the-ninth-bell": 2, WANTED + "the-face-on-the-notice": 1}, None),
    ("harbour",
     "Is the city by the sea?",
     "La città è sul mare?",
     {SHELTER + "a-bed-of-a-kind": 2, SHELTER + "rain-on-the-ninth-bell": 1}, None),
    # Asked by someone who knows only the city after the gate: the passages
    # about the captain at the gate are the closest, and out of reach.
    ("scoped-captain",
     "What did the gate-captain tell the clerks about me?",
     "Che cosa ha detto di me il capitano della porta agli scrivani?",
     {WANTED + "let-it-stand": 2, WANTED + "the-face-on-the-notice": 1},
     ALL_SHELTER + ALL_WANTED),
    # Asked by someone who knows only the gate: the wanted notice answers
    # it best, and is out of reach.
    ("scoped-bounty",
     "Is anyone already describing my face?",
     "Qualcuno sta già descrivendo la mia faccia?",
     {GATES + "the-captain-first": 2, GATES + "victorious-but-at-a-price": 1},
     ALL_GATES),
]

SUITES = [
    ("elsenmar.en", "en", "manifest.en-US.json"),
    ("elsenmar.it", "it", "manifest.it-IT.json"),
    ("elsenmar.it-en", "it", "manifest.en-US.json"),
]


def main():
    here = Path(__file__).resolve().parent
    for name, lang, manifest in SUITES:
        queries = []
        for qid, en, it, relevant, scope in QUERIES:
            q = {"id": qid, "text": en if lang == "en" else it, "relevant": relevant}
            if scope is not None:
                q["accessible"] = scope
            queries.append(q)
        suite = {
            "name": name,
            "corpus": f"../corpora/elsenmar/{manifest}",
            "cutoffs": [1, 3, 5],
            "queries": queries,
        }
        out = here / f"{name}.json"
        out.write_text(json.dumps(suite, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()

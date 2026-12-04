"""Extracts the spells of the D&D System Reference Document 5.1 from
Wizards of the Coast's official English and Italian PDFs, pairs each Italian
spell with its English original, and writes one Markdown file per spell and
language: en-US/<key>.md and it-IT/<key>.md, the key being the English name.

    python3 -I testbed/corpora/srd/extract.py

Needs `pdftotext` (poppler-utils) and Ollama with `qwen3-embedding:4b`, for
pairing. The PDFs are downloaded into .cache/srd/ and checked against pinned
digests. The output is committed (CC BY 4.0, see NOTICE.md), so this only
runs again to change how the corpus is cut.

Pairing. The two PDFs list spells in their own alphabetical order, so
order says nothing. A spell is paired only within the group of spells that
share its level, school, ritual tag and components (V, S, M). Inside a
group, the embeddings of the two texts decide, and a pair is kept only if
each side is the other's closest match. Any spell that cannot be paired is
reported and left out.
"""

import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / ".cache" / "srd"
PDFS = {
    "en": ("https://media.wizards.com/2023/downloads/dnd/SRD_CC_v5.1.pdf",
           "2504d2a0abb0a4d491a939be4f17910a2dde0312570ab8d208080225ccf0a1f0"),
    "it": ("https://media.wizards.com/2023/downloads/dnd/SRD_CC_v5.1_IT.pdf",
           "2ef143b8abeae9558d30b405ea48e2ee9b5d700dd11cd955e6117e61cbddd3f7"),
}
LANG = {
    "en": dict(locale="en-US", start="Spell Descriptions", end="Traps",
               fields=("Casting Time:", "Range:", "Components:", "Duration:"),
               higher="At Higher Levels."),
    "it": dict(locale="it-IT", start="Descrizioni degli incantesimi", end="Trappole",
               fields=("Tempo di lancio:", "Gittata:", "Componenti:", "Durata:"),
               higher="Ai livelli superiori."),
}
# Italian D&D calls conjuration "evocazione" and evocation "invocazione".
SCHOOLS_IT = {
    "abiurazione": "abjuration", "evocazione": "conjuration", "divinazione": "divination",
    "ammaliamento": "enchantment", "invocazione": "evocation", "illusione": "illusion",
    "necromanzia": "necromancy", "trasmutazione": "transmutation",
}
FOOTER = re.compile(r"(System|Systems) Reference Document 5\.1\s+\d+\s*$")
EMBEDDER = "qwen3-embedding:4b"


def pdf(lang):
    url, digest = PDFS[lang]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / Path(url).name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        print(f"fetching {url}", file=sys.stderr)
        data = urllib.request.urlopen(url).read()
        if hashlib.sha256(data).hexdigest() != digest:
            sys.exit(f"{url}: digest mismatch")
        path.write_bytes(data)
    text = subprocess.run(["pdftotext", "-raw", str(path), "-"], check=True,
                          capture_output=True, text=True).stdout
    # The English PDF separates words with tab, newline, space, no-break
    # space; its hyphens are runs of soft and non-breaking hyphens.
    text = text.replace("\t\n  ", " ").replace("\r", "").replace(" ", " ")
    text = re.sub("-?[­‐‑]+", "-", text)
    text = re.sub("[ \t]+", " ", text)
    # Contagion's entry says "Component:" in both PDFs.
    text = re.sub(r"(?m)^ ?Component: ", "Components: ", text)
    text = re.sub(r"(?m)^ ?Componente: ", "Componenti: ", text)
    return [line.strip() for line in text.split("\n")]


def spells(lang):
    cfg = LANG[lang]
    lines = pdf(lang)
    lines = lines[lines.index(cfg["start"]) + 1:]
    lines = lines[:lines.index(cfg["end"])]
    lines = [l for l in lines if not FOOTER.search(l)]
    starts = [i for i, l in enumerate(lines) if l.startswith(cfg["fields"][0])]
    out = []
    for n, i in enumerate(starts):
        heads = [k for k in range(i - 1, -1, -1) if lines[k]][:2]
        kind, name = lines[heads[0]], lines[heads[1]]
        end = len(lines)
        if n + 1 < len(starts):
            nxt = [k for k in range(starts[n + 1] - 1, -1, -1) if lines[k]][:2]
            end = nxt[1]
        body = lines[i:end]
        # Each field runs until the next one starts; the description is
        # everything after the duration's line.
        fields, k = {}, 0
        for f, label in enumerate(cfg["fields"]):
            value = [body[k][len(label):].strip()]
            k += 1
            nxt_label = cfg["fields"][f + 1] if f + 1 < len(cfg["fields"]) else None
            while nxt_label and k < len(body) and not body[k].startswith(nxt_label):
                value.append(body[k])
                k += 1
            fields[label] = " ".join(v for v in value if v)
        prose, paras = body[k:], [[]]
        for l in prose:
            if not l:
                continue
            if l.startswith(cfg["higher"]) and paras[-1]:
                paras.append([])
            paras[-1].append(l)
        text = "\n\n".join(join(p) for p in paras if p)
        out.append(dict(name=name, kind=kind, fields=fields, text=text))
    return out


def join(lines):
    s = ""
    for l in lines:
        if s.endswith("-") and not s.endswith(" -") and l[:1].islower():
            s = s[:-1] + l  # a word broken across lines
        else:
            s = f"{s} {l}" if s else l
    return s


def signature(lang, s):
    kind = s["kind"].lower()
    ritual = "ritual" in kind or "rituale" in kind
    if lang == "en":
        m = re.match(r"(\d)\w\w-level (\w+)", kind)
        level, school = (int(m[1]), m[2]) if m else (0, kind.split()[0])
    else:
        m = re.search(r"(\d)° livello", kind)
        level = int(m[1]) if m else 0
        school = next(v for k, v in SCHOOLS_IT.items() if k in kind)
    comp = s["fields"][LANG[lang]["fields"][2]]
    letters = tuple(sorted(set(re.findall(r"\b([VSM])\b", comp.split("(")[0]))))
    return (level, school, ritual, letters)


def class_lists():
    """Each class's spells, from the English "Spell Lists" chapter: what a
    character of that class may know, for scoped queries."""
    lines = [l for l in pdf("en") if l and not FOOTER.search(l)]
    lines = lines[lines.index("Spell Lists") + 1:lines.index("Spell Descriptions")]
    classes, current = {}, None
    for l in lines:
        m = re.fullmatch(r"(\w+) Spells", l)
        if m:
            current = classes.setdefault(m[1].lower(), [])
        elif current is not None and not re.match(r"(Cantrips|\d\w\w Level)", l):
            current.append(slug(l))
    return classes


def embed(texts):
    req = urllib.request.Request(
        "http://localhost:11434/api/embed",
        data=json.dumps({"model": EMBEDDER, "input": texts}).encode(),
        headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))["embeddings"]


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (sum(x * x for x in a) ** 0.5 * sum(y * y for y in b) ** 0.5)


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower().replace("’", "").replace("'", "")).strip("-")


def markdown(lang, s):
    labels = LANG[lang]["fields"]
    head = "\n".join(f"**{l[:-1]}:** {s['fields'][l]}" for l in labels)
    return f"# {s['name']}\n\n*{s['kind']}*\n\n{head}\n\n{s['text']}\n"


def main():
    en, it = spells("en"), spells("it")
    print(f"{len(en)} English spells, {len(it)} Italian", file=sys.stderr)
    groups = {}
    for lang, items in (("en", en), ("it", it)):
        for s in items:
            groups.setdefault(signature(lang, s), {"en": [], "it": []})[lang].append(s)
    pairs, unpaired = [], []
    for sig, g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        if len(g["en"]) == 1 and len(g["it"]) == 1:
            pairs.append((g["en"][0], g["it"][0]))
            continue
        if not g["en"] or not g["it"]:
            unpaired += [s["name"] for s in g["en"] + g["it"]]
            continue
        ve = embed([s["name"] + "\n" + s["text"] for s in g["en"]])
        vi = embed([s["name"] + "\n" + s["text"] for s in g["it"]])
        sim = [[cosine(a, b) for b in vi] for a in ve]
        for i, row in enumerate(sim):
            j = max(range(len(row)), key=row.__getitem__)
            if max(range(len(sim)), key=lambda r: sim[r][j]) == i:
                pairs.append((g["en"][i], g["it"][j]))
            else:
                unpaired.append(g["en"][i]["name"])
    for lang, locale in (("en", "en-US"), ("it", "it-IT")):
        out = HERE / locale
        out.mkdir(exist_ok=True)
        for old in out.glob("*.md"):
            old.unlink()
    for e, i in pairs:
        key = slug(e["name"])
        (HERE / "en-US" / f"{key}.md").write_text(markdown("en", e), encoding="utf-8")
        (HERE / "it-IT" / f"{key}.md").write_text(markdown("it", i), encoding="utf-8")
    print(f"paired {len(pairs)}; unpaired: {', '.join(unpaired) or 'none'}", file=sys.stderr)
    keys = {slug(e["name"]) for e, _ in pairs}
    classes = {c: sorted(k for k in ks if k in keys) for c, ks in class_lists().items()}
    missing = sorted({k for ks in class_lists().values() for k in ks} - keys)
    (HERE / "classes.json").write_text(json.dumps(classes, indent=2) + "\n", encoding="utf-8")
    print(f"classes: {', '.join(f'{c} {len(k)}' for c, k in classes.items())}; "
          f"listed but not paired: {', '.join(missing) or 'none'}", file=sys.stderr)


if __name__ == "__main__":
    main()

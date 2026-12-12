# Writing lore a character can be asked about

This guide is for anyone writing a game's world for retrieval, such as
Ripple Effect's world pages. A character answers from the passages game-rag
retrieves, and how the lore is written decides which passages those are.
The fields a page's manifest carries, and what `game-rag-bake check`
reports, are in [the manifest reference](../reference/manifest.md).
Every guideline says which of three kinds of evidence it rests on:

- **Measured:** a suite in `docs/research/` showed it, and the number is
  given.
- **By design:** it follows from how baking and retrieval work, and no
  suite has tested it.
- **Untested:** a suggestion, with the reason for it. It is a guideline
  until a suite settles it.

The suites are generated questions over real lore and catalogues: UESP's
Elder Scrolls lore pages (308), SCP articles (200), the D&D 5.1 SRD's
spells (318) and Elsenmar's narration. The numbers say what helped there,
not what any one game will get.

## How a page becomes something a character can retrieve

Knowing this explains most of the guidelines below:

- **Chunks.** At bake time each page is cut into chunks of at most 256
  tokens, about 180 words, along its headings. Each chunk is embedded
  together with its heading path, from the page's title down, such as
  *Whiterun › History › Balgruuf's reign*.
- **Ranking.** A question is matched against every chunk the asking
  character has loaded, by meaning (dense similarity) and by shared words
  (BM25), and the best chunks are returned.
- **Links.** A hit then brings in one page it links to, or that links to
  it: the one most similar to the question.
- **Time.** When the game says what moment of the story it is, chunks
  whose facts haven't happened yet are never returned. Chunks whose facts
  have ended are returned and marked as past.

## Who knows what

**1. Give each character the pages it would know, not the whole world.**
*Measured.*
- **The gain on UESP:** a role's 170 pages, instead of all 309, raised MRR
  from 0.87 to 0.92 in English and from 0.75 to 0.82 for Italian
  questions. The answer plus 24 other pages reached 0.99.
- **Against a bigger model:** on SRD the small model with 25 pages loaded
  beat the large one with everything loaded (0.65 against 0.47).
- **Why:** every page a character doesn't know is one fewer that can
  outrank the right one. A character's knowledge is the cheapest accuracy
  lever there is, as well as what keeps secrets from leaking
  ([mask-size](../research/mask-size/), [uesp-baseline](../research/uesp-baseline/)).

In Ripple, labels are how an author sorts pages; the game turns them
into what each character knows.

**2. Keep navigation out of what characters know.** *Measured.*
- **What counts:** a page that only lists other pages, such as a contents
  page, a portal or an index, is never an answer.
- **What it cost on UESP:** the wiki's main page was linked from every
  page's header. It was in the top 10 of 175 questions out of 723, while
  answering none of them ([distractors](../research/distractors/)).
- **What to do:** don't export such a page, or don't give it to any
  character. A page that lists other pages but also says something about
  them, like an overview of a province's places, is lore. Keep it.

## Names

**3. Name the subject in the title, and call it what players will call
it.** *Measured, and by design.*
- **Named questions do well:** on UESP, where questions name people and
  places as players do, MRR is 0.92 over all 308 pages.
- **Unnamed ones don't:** on SRD, where a question describes a spell
  without naming it, MRR is 0.40. With only ten spells loaded, the first
  result is still wrong for 36% of questions
  ([uesp-baseline](../research/uesp-baseline/), [mask-size](../research/mask-size/)).
- **Why the title matters:** it is the top of every chunk's heading path,
  so it is embedded with every section of the page.

**4. Write the names players will use into the page; `aliases` are for
the game.** *Measured.*
- **What was measured:** on UESP, 245 redirects as aliases changed no
  ranking. As keywords, MRR moved by −0.002. Through a name index, it
  fell by 0.014–0.023, because questions name Skyrim or the Nords as
  context far more often than as their subject
  ([aliases](../research/aliases/)).
- **So:** a name that matters belongs in the text, which is embedded and
  indexed: a nickname in the first sentence (*"Dragonsreach, the Jarl's
  keep, …"*). *Untested in itself.*
- **What `aliases` still do:** the pack keeps them, and the game can read
  them (`DocumentMeta::aliases`), for example to match a name a player
  types to a page.

## Languages

**5. Ship each language's pages, translated, and ask in the same
language.** *Measured.*
- **The cost of crossing languages:** Italian questions over English
  pages lose from a seventh to more than half of their MRR. On UESP it
  fell from 0.88 for English questions to 0.76, on SRD from 0.40 to 0.17,
  and on Elsenmar from 0.70 for Italian over Italian pages to 0.49.
- **Within one language, Italian holds up:** Italian over Italian pages
  scored as well as English over English on Elsenmar (0.72 against 0.71).
  The embedding model handles each language; it is weak only across them
  ([bootstrap-baseline](../research/bootstrap-baseline/)).

**6. Translate a page's meaning and its terms.** *Measured.*
- **What a hand check found:** of 30 Italian translations checked by hand,
  5 changed what was asked and 5 left game terms in English. The faithful
  ones ranked as well as English
  ([italian-sample](../research/bootstrap-baseline/italian-sample.md)).
- **What follows for translators:** a term left in another language, or a
  sentence that drifts, is retrieved as a different fact.

## Pages and sections

**7. Write one subject per page, and give each section a heading that
says what it is about.** *By design, and partly measured.*
- **By design:** a chunk is retrieved on its own, carrying only its
  heading path, so a section titled *History* under *Whiterun* reads as
  *Whiterun › History*. A section whose heading and first lines don't say
  what it is about relies on the page's title alone.
- **Measured:** pages about one subject each are easy on UESP (0.98 on
  single-page questions), and Elsenmar's narration is hard (0.65). There,
  every passage is the same night at the same gate, told in the second
  person, so every passage looks like every other.
- **Not separated:** the two suites ask different kinds of questions too,
  so how much of that gap is the writing is untested.

**8. Leave catalogue entries to an exact lookup.** *Measured.*
- **Look-alike entries are hard:** entries that differ in numbers and
  small rules, such as spells, items or recipes, are hard to tell apart by
  meaning. SRD's spells are retrieved at 0.40 MRR, and its misses are real
  confusions (*heal* behind *sleep*, *true seeing* behind *disguise self*).
- **What to do:** a game that knows which item a player means should look
  it up by id. Lore *about* an item, such as its history, who made it and
  where it was lost, is what retrieval is for.

**9. When pages resemble each other, make each say early what sets it
apart.** *Measured, with an untested remedy.*
- **What resemblance costs:** a character who knows the answer plus 24
  pages that read most like it, instead of 24 random ones, is answered
  worse on every suite: MRR 0.06 lower on UESP in English, 0.13 on SRD,
  0.14 on SRD across languages. On UESP, ten look-alikes cost more than
  fifty random pages ([corpus-shape](../research/corpus-shape/)).
- **Where it comes from:** the holds of one province, the jarls of its
  cities, the spells of one element. The right page is still near the
  top, but below its look-alikes.
- **The remedy, untested:** each chunk is matched on its own, so a page's
  title and the first lines of each section should carry what is
  particular to it: a name, a place, a time, what happened only there. A
  section that opens with what every hold has in common reads like every
  other hold.

**10. Keep a survey page a survey: tell each part in full on its own
page.** *Measured, with an untested remedy.*
- **What long pages cost:** the longest quarter of UESP's pages takes five
  times the top-10 places of the shortest, on questions they do not
  answer. Cutting every page after its first 1,000 words, which keeps
  every question's answer, raises MRR by 0.018, and by 0.043 on
  questions that need two pages.
- **Which pages:** the first places the cut frees were held by long
  surveys, such as Tamriel, the Imperials, Tiber Septim and Morrowind
  (3,900 to 7,700 words). Their later sections retell what each part's
  own page says, and the retelling outranks it.
- **A long page is not itself harder to find:** on UESP, pages of every
  length are found as well (MRR 0.97 to 1.00).
- **The remedy, untested:** keep a survey to what holds across its parts,
  and link to the page that tells each part. Whether that gains what the
  cut did is not measured ([corpus-shape](../research/corpus-shape/)).

## Links
## Links

**11. Link a page to the pages a reader needs next, where they need them.**
*Measured.*
- **What links are for:** a question that needs two pages is answered
  when a hit brings in the other one through a link. On SCP, links take
  both pages into the top 10 for 65% of such questions, against 52%
  without.
- **Each hit brings one link:** the one most similar to the question. So
  a page with many links is fine: a link to an unrelated page is rarely
  the one chosen.
- **Where the link sits matters for readers only:** a link in a page's
  header or footer counts as much as one in its prose, but tells a reader
  nothing ([distractors](../research/distractors/)).

**12. Don't play broad pages down for being broad.** *Measured.*
- **What was tried:** pages that much of the world links to, such as a
  province, a people or an empire, look like distractors. On UESP, scoring
  them down by how many pages link to them lost accuracy at every
  strength.
- **Why it failed:** a third of the questions that need two pages need one
  of the 20 most linked pages.
- **What to do:** set a page's `importance` for what it means in the
  story, not for how many pages mention it
  ([distractors](../research/distractors/)).

## Time

**13. Say when a page is true with `valid`, and when a section is with
`periods`.** *Measured.*
- **The problem:** asked at a moment of the story, retrieval without
  intervals listed pages that hadn't happened yet in 13% of what it
  returned. The story term (`storyTime`) alone brought that only to 12%.
- **With intervals:** spoilers fall to 0, and the current holder of a
  role is found more often (MRR +0.03 over the story term). Questions
  about the past lose nothing
  ([temporal](../research/temporal/)).
- **When to use which:** `valid` dates a whole page. A period dates one
  section, by its anchor (`## The reign of Torygg {#reign}`), so one page
  can say a reign ended or a city fell without being split.

**14. Put facts that change at different times in different sections.**
*By design.*
- **Why:** a section is as fine as the dating goes. A section about an
  era that also tells what happens later in that era is visible from the
  era's start, so later events leak early.
- **What to do:** when part of a section only becomes true later, give it
  a section and a period of its own.

**15. Don't remove what has ended; it is marked as past.** *Measured.*
- **The game's side:** game-rag gives templates `valid_from` and
  `valid_to`, so the text a model reads can say "until 4E 201".
- **What was tried:** scoring ended facts down cost the questions about
  the past far more than it gained the present (MRR from 0.99 to 0.12 at
  half weight), so it is off.
- **What to do:** a page about a dead king stays useful. Give it an end;
  don't delete it.

**16. Name the role, not only its holder.** *Untested.*
- **Measured:** questions about who holds a role at a moment stay the
  hardest kind (MRR 0.30). When their first result is wrong, it is most
  often a broad page about a people or a realm, not an ended holder.
- **The suggestion:** a page or section about a holder that names the
  role in its heading (*High King of Skyrim*, not only *Torygg*) gives the
  question something to match.

## What no suite has measured yet

- **Importance and boosts.** They are the game's levers for what matters
  at a moment. A suite for them needs questions whose right answer depends
  on the game's state, which no suite has.
- **The remedies above.** Openings that set look-alike pages apart (9),
  and surveys that summarise and link instead of retelling (10), follow
  from what was measured, but neither was written and measured.
- **Splitting a long page.** Cutting tails helps; whether moving a long
  page's sections to pages of their own does the same is open.

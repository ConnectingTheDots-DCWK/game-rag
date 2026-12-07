//! A Unigram tokenizer model, held compactly.
//!
//! Hugging Face `tokenizers` builds e5's 250,002-piece multilingual
//! vocabulary into 223 MB of maps and byte trie, the largest single thing
//! a game running game-rag would hold (`docs/research/memory/`). The
//! pieces themselves are a few megabytes. This model keeps them in one
//! byte buffer, and finds a position's matching pieces in a double-array
//! trie (`yada`, the structure SentencePiece itself uses). Everything else
//! — normalising, pre-tokenising, special tokens, post-processing — is
//! still `tokenizers`' own, built from the same `tokenizer.json`, so the
//! model is the only thing that changed, and the tests below check it
//! token for token against `tokenizers`' Unigram.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use tokenizers::decoders::DecoderWrapper;
use tokenizers::models::unigram::UnigramTrainer;
use tokenizers::normalizers::NormalizerWrapper;
use tokenizers::pre_tokenizers::PreTokenizerWrapper;
use tokenizers::processors::PostProcessorWrapper;
use tokenizers::{AddedToken, Model, Token, TokenizerImpl};

/// A tokenizer whose model is [`Unigram`].
pub(crate) type Compact = TokenizerImpl<
    Unigram,
    NormalizerWrapper,
    PreTokenizerWrapper,
    PostProcessorWrapper,
    DecoderWrapper,
>;

/// What an unknown character scores below the lowest piece, as in
/// `tokenizers` and SentencePiece: low enough that any path through real
/// pieces wins.
const UNK_PENALTY: f64 = 10.0;

/// The pieces, their scores, and their order for lookup.
pub(crate) struct Unigram {
    /// Every piece's bytes, in id order.
    bytes: Vec<u8>,
    /// Where each piece ends in `bytes`; it starts where the one before
    /// ends.
    ends: Vec<u32>,
    scores: Vec<f64>,
    /// Every non-empty piece to its id, as a double-array trie. A piece
    /// listed twice keeps only its last id, as `tokenizers`' map from
    /// piece to id does.
    trie: yada::DoubleArray<Vec<u8>>,
    /// The empty piece's id, if there is one: the trie cannot hold it, and
    /// it never matches text.
    empty: Option<u32>,
    min_score: f64,
    unk: Option<u32>,
}

impl Unigram {
    /// The model of `pieces` (with their scores), in id order.
    #[cfg(test)]
    fn new(pieces: &[(&str, f64)], unk: Option<u32>) -> Result<Self, String> {
        let mut vocab = Vocab::default();
        for &(p, s) in pieces {
            vocab.push(p, s)?;
        }
        Ok(Self::from_vocab(vocab, unk)?.expect("pieces the trie can hold"))
    }

    /// The model of `v`, or `None` if the trie cannot hold its pieces: a
    /// NUL byte in one, or none but the empty piece.
    fn from_vocab(v: Vocab, unk: Option<u32>) -> Result<Option<Self>, String> {
        let n = v.scores.len();
        if let Some(u) = unk
            && u as usize >= n
        {
            return Err(format!("unk_id {u} is outside the {n} pieces"));
        }
        if v.bytes.contains(&0) {
            return Ok(None);
        }
        let piece = |id: u32| piece(&v.bytes, &v.ends, id);
        let mut sorted: Vec<u32> = (0..u32::try_from(n).map_err(|_| "too many pieces")?).collect();
        // Equal pieces put the highest id first, and dedup keeps the first.
        sorted.sort_unstable_by(|&a, &b| piece(a).cmp(piece(b)).then(b.cmp(&a)));
        sorted.dedup_by(|a, b| piece(*a) == piece(*b));
        let empty = sorted.first().copied().filter(|&id| piece(id).is_empty());
        let keys: Vec<(&[u8], u32)> = sorted
            .iter()
            .skip(usize::from(empty.is_some()))
            .map(|&id| (piece(id), id))
            .collect();
        if keys.is_empty() {
            return Ok(None);
        }
        let trie = yada::builder::DoubleArrayBuilder::build(&keys).map_err(|e| e.to_string())?;
        let trie = yada::DoubleArray::new(trie).map_err(|e| e.to_string())?;
        Ok(Some(Self {
            min_score: v.scores.iter().copied().fold(f64::INFINITY, f64::min),
            bytes: v.bytes,
            ends: v.ends,
            scores: v.scores,
            trie,
            empty,
            unk,
        }))
    }

    fn piece(&self, id: u32) -> &[u8] {
        piece(&self.bytes, &self.ends, id)
    }

    fn id_of(&self, piece: &[u8]) -> Option<u32> {
        if piece.is_empty() {
            self.empty
        } else if piece.contains(&0) {
            // No piece has one, and the trie's walk assumes none.
            None
        } else {
            self.trie.exact_match_search(piece)
        }
    }

    /// Calls `found` with the length and id of every piece `text` starts
    /// with, shortest first: the order `tokenizers`' trie yields them in,
    /// which decides ties below.
    fn prefixes(&self, text: &[u8], mut found: impl FnMut(usize, u32)) {
        // No piece holds a NUL, so none reaches past one; and the trie's
        // walk would read a NUL as the end of a key.
        let end = text.iter().position(|&b| b == 0).unwrap_or(text.len());
        for (id, len) in self.trie.common_prefix_search(&text[..end]) {
            found(len, id);
        }
    }

    /// The best segmentation of `sentence` (Viterbi over every piece that
    /// matches, an unknown character where none of a character's length
    /// does), as `(start, end, id)` with unknowns run together into one
    /// segment. `tokenizers`' `encode_optimized`, step for step.
    fn segments(&self, sentence: &str) -> Result<Vec<(usize, usize, u32)>, String> {
        const NONE: usize = usize::MAX;
        let size = sentence.len();
        let unk_score = self.min_score - UNK_PENALTY;
        // Per end position: the best path's score, its last piece's id and
        // where that piece starts.
        let mut best: Vec<(f64, u32, usize)> = vec![(0.0, 0, NONE); size + 1];
        let bytes = sentence.as_bytes();
        let mut at = 0;
        while at < size {
            let here = best[at].0;
            let char_len = sentence[at..].chars().next().map_or(1, char::len_utf8);
            let mut whole_char = false;
            self.prefixes(&bytes[at..], |len, id| {
                let candidate = self.scores[id as usize] + here;
                let node = &mut best[at + len];
                if node.2 == NONE || candidate > node.0 {
                    *node = (candidate, id, at);
                }
                whole_char |= len == char_len;
            });
            if !whole_char {
                let unk = self
                    .unk
                    .ok_or("a character has no piece and there is no unk_id")?;
                let candidate = unk_score + here;
                let node = &mut best[at + char_len];
                if node.2 == NONE || candidate > node.0 {
                    *node = (candidate, unk, at);
                }
            }
            at += char_len;
        }
        let mut out = Vec::new();
        let mut unknown_from: Option<usize> = None;
        let mut end = size;
        let mut unknown_end = size;
        while end > 0 {
            let (_, id, start) = best[end];
            if Some(id) == self.unk {
                if unknown_from.is_none() {
                    unknown_end = end;
                }
                unknown_from = Some(start);
            } else {
                if let Some(from) = unknown_from.take() {
                    out.push((from, unknown_end, self.fused()));
                }
                out.push((start, end, id));
            }
            end = start;
        }
        if let Some(from) = unknown_from {
            out.push((from, unknown_end, self.fused()));
        }
        out.reverse();
        Ok(out)
    }

    /// The id of a run of unknowns. `tokenizers` looks the run up as a
    /// piece, but it is never one a path could have used instead: an
    /// unknown scores below every piece, so a piece spanning the run would
    /// have beaten it. So the run is unk.
    fn fused(&self) -> u32 {
        self.unk
            .expect("a run of unknowns exists only with an unk_id")
    }
}

impl Model for Unigram {
    type Trainer = UnigramTrainer;

    fn tokenize(&self, sequence: &str) -> tokenizers::Result<Vec<Token>> {
        if sequence.is_empty() {
            return Ok(Vec::new());
        }
        Ok(self
            .segments(sequence)?
            .into_iter()
            .map(|(start, end, id)| Token::new(id, sequence[start..end].to_owned(), (start, end)))
            .collect())
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.id_of(token.as_bytes())
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        ((id as usize) < self.scores.len())
            .then(|| String::from_utf8_lossy(self.piece(id)).into_owned())
    }

    fn get_vocab(&self) -> HashMap<String, u32> {
        // In id order, so a repeated piece ends on its last id.
        (0..u32::try_from(self.scores.len()).expect("under 2³¹ pieces"))
            .map(|id| (String::from_utf8_lossy(self.piece(id)).into_owned(), id))
            .collect()
    }

    fn get_vocab_size(&self) -> usize {
        self.scores.len()
    }

    fn save(&self, _: &Path, _: Option<&str>) -> tokenizers::Result<Vec<PathBuf>> {
        Err("game-rag's Unigram model is read-only".into())
    }

    fn get_trainer(&self) -> UnigramTrainer {
        UnigramTrainer::default()
    }
}

/// A Unigram `tokenizer.json` as a [`Compact`] tokenizer, or `None` if its
/// model is another kind (or uses byte fallback, which this model does not
/// do): the caller then reads it with `tokenizers` whole.
pub(crate) fn read(json: &[u8]) -> Result<Option<Compact>, String> {
    #[derive(Deserialize)]
    struct Peek {
        model: PeekModel,
    }
    #[derive(Deserialize)]
    struct PeekModel {
        #[serde(rename = "type")]
        kind: Option<String>,
        #[serde(default)]
        byte_fallback: bool,
    }
    #[derive(Deserialize)]
    struct File {
        #[serde(default)]
        added_tokens: Vec<AddedToken>,
        normalizer: Option<NormalizerWrapper>,
        pre_tokenizer: Option<PreTokenizerWrapper>,
        post_processor: Option<PostProcessorWrapper>,
        decoder: Option<DecoderWrapper>,
        model: Held,
    }
    // Two passes over the bytes, so a model that is not ours costs a parse
    // that keeps nothing rather than a vocabulary built and thrown away.
    let peek: Peek = serde_json::from_slice(json).map_err(|e| e.to_string())?;
    if peek.model.kind.as_deref() != Some("Unigram") || peek.model.byte_fallback {
        return Ok(None);
    }
    let file: File = serde_json::from_slice(json).map_err(|e| e.to_string())?;
    let Held(Some(model)) = file.model else {
        return Ok(None);
    };
    let mut tokenizer = TokenizerImpl::new(model);
    tokenizer
        .with_normalizer(file.normalizer)
        .map_err(|e| e.to_string())?;
    tokenizer.with_pre_tokenizer(file.pre_tokenizer);
    tokenizer.with_post_processor(file.post_processor);
    tokenizer.with_decoder(file.decoder);
    tokenizer
        .add_tokens(file.added_tokens)
        .map_err(|e| e.to_string())?;
    Ok(Some(tokenizer))
}

/// Piece `id` of the pieces in `bytes`, each ending at its `ends` entry.
fn piece<'a>(bytes: &'a [u8], ends: &[u32], id: u32) -> &'a [u8] {
    let id = id as usize;
    let start = if id == 0 { 0 } else { ends[id - 1] as usize };
    &bytes[start..ends[id] as usize]
}

/// The pieces as they are read: bytes appended, no map built.
#[derive(Default)]
struct Vocab {
    bytes: Vec<u8>,
    ends: Vec<u32>,
    scores: Vec<f64>,
}

impl Vocab {
    fn push(&mut self, piece: &str, score: f64) -> Result<(), String> {
        self.bytes.extend_from_slice(piece.as_bytes());
        self.ends
            .push(u32::try_from(self.bytes.len()).map_err(|_| "the pieces exceed 4 GiB")?);
        self.scores.push(score);
        Ok(())
    }
}

impl<'de> Deserialize<'de> for Vocab {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Piece<'a>(#[serde(borrow)] Cow<'a, str>, f64);
        struct Pieces;
        impl<'de> Visitor<'de> for Pieces {
            type Value = Vocab;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a list of [piece, score]")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Vocab, A::Error> {
                let mut v = Vocab::default();
                if let Some(n) = seq.size_hint() {
                    v.ends.reserve(n);
                    v.scores.reserve(n);
                }
                while let Some(Piece(p, s)) = seq.next_element()? {
                    v.push(&p, s).map_err(de::Error::custom)?;
                }
                Ok(v)
            }
        }
        d.deserialize_seq(Pieces)
    }
}

/// A Unigram model as read, `None` where the trie cannot hold it.
struct Held(Option<Unigram>);

impl<'de> Deserialize<'de> for Held {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Fields;
        impl<'de> Visitor<'de> for Fields {
            type Value = Held;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a Unigram model")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Held, A::Error> {
                let mut vocab = None;
                let mut unk = None;
                while let Some(key) = map.next_key::<Cow<'de, str>>()? {
                    match &*key {
                        "vocab" => vocab = Some(map.next_value::<Vocab>()?),
                        "unk_id" => unk = map.next_value::<Option<u32>>()?,
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                let vocab = vocab.ok_or_else(|| de::Error::missing_field("vocab"))?;
                Unigram::from_vocab(vocab, unk)
                    .map(Held)
                    .map_err(de::Error::custom)
            }
        }
        d.deserialize_map(Fields)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pieces that exercise the rules: overlapping pieces, a tie between
    /// one piece and two (`xy` against `x` then `y`), a two-byte character
    /// with a piece and three-byte ones without, and a piece made only of
    /// characters that have none (`z€`), and the lowest-scoring piece
    /// (`€a`), which a path through an unknown `€` must still lose to.
    const PIECES: [(&str, f64); 13] = [
        ("<unk>", 0.0),
        ("a", -1.0),
        ("ab", -1.5),
        ("abc", -4.0),
        ("b", -1.0),
        ("c", -1.0),
        ("bc", -1.2),
        ("é", -2.0),
        ("x", -1.0),
        ("y", -1.0),
        ("xy", -2.0),
        ("z€", -100.0),
        ("€a", -100.0),
    ];

    fn model() -> Unigram {
        Unigram::new(&PIECES, Some(0)).unwrap()
    }

    #[test]
    fn prefixes_come_shortest_first() {
        let m = model();
        let mut seen = Vec::new();
        m.prefixes(b"abcd", |len, id| seen.push((len, id)));
        assert_eq!(seen, vec![(1, 1), (2, 2), (3, 3)]);
        seen.clear();
        m.prefixes(b"zz", |len, id| seen.push((len, id)));
        assert!(seen.is_empty());
    }

    #[test]
    fn the_cases_the_pieces_were_chosen_for() {
        let m = model();
        let ids = |t: &str| -> Vec<u32> { m.tokenize(t).unwrap().iter().map(|t| t.id).collect() };
        assert_eq!(ids("xy"), [10], "a tie keeps the path found first");
        assert_eq!(ids("z€"), [11], "a piece beats unknowns, however bad");
        assert_eq!(ids("zz€€"), [0, 11, 0], "a piece splits the unknowns");
        assert_eq!(
            ids("zzz a"),
            [0, 1],
            "unknowns, the space too, run together into one"
        );
        assert_eq!(
            ids("€ab"),
            [12, 4],
            "an unknown scores below the lowest piece"
        );
    }

    #[test]
    fn no_unk_id_is_needed_where_every_character_has_a_piece() {
        let m = Unigram::new(&[("a", -1.0), ("b", -1.0), ("ab", -1.5)], None).unwrap();
        assert_eq!(m.tokenize("aab").unwrap().len(), 2);
        assert!(m.tokenize("c").is_err());
    }

    /// What no trained vocabulary has, but `tokenizers` still defines: an
    /// empty piece, and positive scores, under which an unknown character
    /// can beat a piece that reached the same position.
    #[test]
    fn odd_vocabularies_tokenize_as_tokenizers_does() {
        for pieces in [
            vec![("<unk>", 0.0), ("", -1.0), ("a", -1.0), ("b", -2.0)],
            vec![("<unk>", 0.0), ("a", 50.0), ("a€", 0.0)],
        ] {
            let ours = Unigram::new(&pieces, Some(0)).unwrap();
            let theirs = tokenizers::models::unigram::Unigram::from(
                pieces.iter().map(|&(p, s)| (p.to_owned(), s)).collect(),
                Some(0),
                false,
            )
            .unwrap();
            // " a!" has bytes that sort before every piece, where the search
            // would otherwise look into the empty one.
            for text in ["ab", "a€", "€", "ba€a", " a!"] {
                assert_eq!(
                    ids(&ours.tokenize(text).unwrap()),
                    ids(&theirs.tokenize(text).unwrap()),
                    "{pieces:?} on {text:?}"
                );
            }
            for piece in ["", "a", "a€", "a\0"] {
                assert_eq!(
                    ours.token_to_id(piece),
                    theirs.token_to_id(piece),
                    "{piece:?}"
                );
            }
        }
    }

    /// Only a plain Unigram file is ours; `None` sends it to `tokenizers`.
    #[test]
    fn other_models_are_left_to_tokenizers() {
        let file = |model: &str| {
            format!(
                r#"{{"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{model}}}"#
            )
        };
        let unigram = r#"{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["a",-1.0]]"#;
        assert!(
            read(file(&format!("{unigram}}}")).as_bytes())
                .unwrap()
                .is_some()
        );
        assert!(
            read(file(&format!(r#"{unigram},"byte_fallback":true}}"#)).as_bytes())
                .unwrap()
                .is_none()
        );
        // Pieces the trie cannot hold: one with a NUL, or only the empty one.
        let nul = r#"{"type":"Unigram","unk_id":0,"vocab":[["<unk>",0.0],["a\u0000",-1.0]]}"#;
        assert!(read(file(nul).as_bytes()).unwrap().is_none());
        let empty = r#"{"type":"Unigram","vocab":[["",0.0]]}"#;
        assert!(read(file(empty).as_bytes()).unwrap().is_none());
        assert!(
            read(file(r#"{"type":"WordPiece","vocab":{"a":0}}"#).as_bytes())
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_repeated_piece_is_its_last_id() {
        let m = Unigram::new(&[("<unk>", 0.0), ("x", -1.0), ("x", -2.0)], Some(0)).unwrap();
        assert_eq!(m.token_to_id("x"), Some(2));
        assert_eq!(m.get_vocab()["x"], 2);
    }

    /// The same pieces as `model()`, in `tokenizers`' own Unigram.
    fn reference() -> tokenizers::models::unigram::Unigram {
        tokenizers::models::unigram::Unigram::from(
            PIECES.iter().map(|&(p, s)| (p.to_owned(), s)).collect(),
            Some(0),
            false,
        )
        .unwrap()
    }

    fn ids(tokens: &[Token]) -> Vec<(u32, (usize, usize))> {
        tokens.iter().map(|t| (t.id, t.offsets)).collect()
    }

    proptest::proptest! {
        /// Ties, unknown characters (fused into one token), multi-byte
        /// characters with and without a piece: every string over this
        /// alphabet tokenizes as `tokenizers` does it.
        #[test]
        fn tokenizes_as_tokenizers_does(text in "[abcéxyz€ \\x00]{0,24}") {
            let (ours, theirs) = (model(), reference());
            proptest::prop_assert_eq!(
                ids(&ours.tokenize(&text).unwrap()),
                ids(&theirs.tokenize(&text).unwrap())
            );
        }
    }

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// Every Markdown file under `dir`, recursively.
    fn markdown(dir: &Path, out: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for e in entries.flatten() {
            let path = e.path();
            if path.is_dir() {
                markdown(&path, out);
            } else if path.extension().is_some_and(|x| x == "md") {
                out.push(std::fs::read_to_string(&path).unwrap());
            }
        }
    }

    /// The real e5 tokenizer, read both ways, over every corpus text this
    /// checkout has and every suite's questions: the same ids, padding and
    /// truncation included, token for token. Needs
    /// `bash tool/fetch_model.sh`; the UESP and SCP corpora count when
    /// they have been fetched into `.cache/`.
    #[test]
    #[ignore = "needs the model: bash tool/fetch_model.sh"]
    fn the_e5_tokenizer_tokenizes_as_tokenizers_does() {
        let json =
            std::fs::read(root().join(".cache/models/multilingual-e5-small-int8/tokenizer.json"))
                .expect("bash tool/fetch_model.sh");
        let ours = read(&json).unwrap().expect("e5's tokenizer is Unigram");
        let theirs = tokenizers::Tokenizer::from_bytes(&json).unwrap();
        let mut texts = Vec::new();
        markdown(&root().join("testbed/corpora"), &mut texts);
        markdown(&root().join(".cache/corpora"), &mut texts);
        for e in std::fs::read_dir(root().join("testbed/suites"))
            .unwrap()
            .flatten()
        {
            if e.path().extension().is_some_and(|x| x == "json") {
                let suite: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(e.path()).unwrap()).unwrap();
                for q in suite["queries"].as_array().unwrap() {
                    texts.push(q["text"].as_str().unwrap().to_owned());
                }
            }
        }
        // What tokenizers must survive besides lore: the special tokens
        // written out, scripts the corpora lack, emoji, control and
        // combining characters, runs of spaces, and nothing at all.
        for odd in [
            "<s> </s> <unk> <pad> <mask>",
            "日本語のテキスト、中文文本, 한국어, العربية, עברית, हिन्दी",
            "emoji 🐉🔥 and ZWJ 👩‍🚀",
            "e\u{301} vs é, ﬁ ligature, ｆｕｌｌ ｗｉｄｔｈ",
            "tabs\tand\nnewlines   and    spaces",
            "\u{0}\u{7}\u{1b}[0m control",
            "",
        ] {
            texts.push(odd.to_owned());
        }
        assert!(
            texts.len() > 1000,
            "only {} texts: are the suites there?",
            texts.len()
        );
        for text in &texts {
            for special in [false, true] {
                let a = ours.encode_fast(text.as_str(), special).unwrap();
                let b = theirs.encode_fast(text.as_str(), special).unwrap();
                assert_eq!(a.get_ids(), b.get_ids(), "{text:?}");
            }
        }
    }
}

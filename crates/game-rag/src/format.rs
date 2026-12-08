//! A retrieval as prompt text, under a token budget (feature `templates`).
//!
//! game-rag returns structured results, and a host that builds its prompts
//! itself needs nothing here. This is for the host that wants the common
//! case done: a [minijinja](https://docs.rs/minijinja) template over the
//! hits, a second one for what the character is trying to remember, and a
//! budget that drops the weakest hits until the text fits.
//!
//! The templates see:
//!
//! - `hits`: the hits kept, best first, each with `doc` (the id as a
//!   string), `title`, `chunk`, `text`, `score`, `linked` (true if it
//!   joined through a link rather than on its own score), and `valid_from`
//!   and `valid_to`, when it is true in the story's units, `none` where the
//!   interval is open, so a template can say "until 4E 201" in the game's
//!   own calendar (`{% if hit.valid_to %}`);
//! - `remembering`: the unreached documents kept, most similar first, each
//!   with `doc`, `title` and `similarity`;
//! - every variable the host passes to [`Format::render`], such as the
//!   character's name.
//!
//! The context template includes the remembering one by name,
//! `{% include "remembering" %}`. Printing a variable that was never set is
//! an error rather than an empty string, so a typo in a template fails the
//! first render instead of shipping a prompt with a hole in it.

use std::collections::BTreeMap;

use minijinja::syntax::SyntaxConfig;
use minijinja::{Environment, UndefinedBehavior, Value};

use crate::{DocId, Error, Rag, Retrieval, TokenCounter};

/// The context template [`Format::default`] uses: each hit under its
/// document's title, then the remembering snippet if anything is unreached.
pub const DEFAULT_TEMPLATE: &str = "\
{% for hit in hits %}
[{{ hit.title }}]
{{ hit.text }}

{% endfor %}
{% if remembering %}
{% include \"remembering\" %}
{% endif %}
";

/// The "trying to remember" snippet [`Format::default`] uses: what the
/// character would know if it had the documents loaded, named but not
/// given. English; a game in another language replaces it.
pub const DEFAULT_REMEMBERING: &str = "\
You feel you know something about {{ remembering | map(attribute=\"title\") | join(\", \") }}, \
but you cannot quite recall it.
";

/// Templates for turning a [`Retrieval`] into prompt text.
#[derive(Debug)]
pub struct Format {
    env: Environment<'static>,
}

impl Default for Format {
    fn default() -> Self {
        Self::new(DEFAULT_TEMPLATE, DEFAULT_REMEMBERING).expect("the default templates compile")
    }
}

/// A rendered context, and what it kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Prompt {
    /// The text.
    pub text: String,
    /// Its tokens, by the counter the render was given.
    pub tokens: usize,
    /// The hits kept, as `(document, chunk)`, best first: what to pass to
    /// [`Rag::mark_used`] once the prompt is sent.
    pub used: Vec<(DocId, u32)>,
    /// The unreached documents kept, most similar first.
    pub remembering: Vec<DocId>,
}

impl Format {
    /// Compiles a context template and a remembering snippet; a syntax
    /// error in either is [`Error::Template`].
    ///
    /// Blocks swallow the newline after them and the indentation before
    /// them (Jinja's `trim_blocks` and `lstrip_blocks`), so a template can
    /// be laid out one tag per line without that layout showing in the
    /// prompt. Nothing is HTML-escaped: a prompt is not a web page.
    pub fn new(context: &str, remembering: &str) -> Result<Self, Error> {
        let mut env = Environment::new();
        env.set_syntax(
            SyntaxConfig::builder()
                .trim_blocks(true)
                .lstrip_blocks(true)
                .build()
                .expect("the default delimiters are valid"),
        );
        env.set_undefined_behavior(UndefinedBehavior::SemiStrict);
        env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        env.add_template_owned("context", context.to_owned())
            .map_err(|e| template_error(&e))?;
        env.add_template_owned("remembering", remembering.to_owned())
            .map_err(|e| template_error(&e))?;
        Ok(Self { env })
    }

    /// Renders `retrieval` for `rag`'s documents with the host's `vars`, in
    /// at most `budget` tokens by `counter`.
    ///
    /// While the text is over budget, the lowest-scored hit is dropped and
    /// it is rendered again; once no hit is left, the least similar
    /// unreached document goes. If even the template alone is over,
    /// [`Error::TokenBudget`] says by how much. Renders are cheap next to
    /// the generation they feed, and a budget set to fit the usual case
    /// rarely needs more than one.
    pub fn render(
        &self,
        rag: &Rag,
        retrieval: &Retrieval<'_>,
        vars: &[(&str, &str)],
        budget: usize,
        counter: &dyn TokenCounter,
    ) -> Result<Prompt, Error> {
        let title = |doc: DocId| {
            rag.document(doc)
                .map(|m| m.title.clone())
                .ok_or(Error::UnknownDocument(doc))
        };
        let hits = retrieval
            .hits
            .iter()
            .map(|h| {
                Ok((
                    h.score,
                    entry([
                        ("doc", Value::from(h.doc.to_string())),
                        ("title", Value::from(title(h.doc)?)),
                        ("chunk", Value::from(h.chunk)),
                        ("text", Value::from(h.text)),
                        ("score", Value::from(h.score)),
                        ("linked", Value::from(h.explanation.linked_from.is_some())),
                        ("valid_from", Value::from(h.valid.from)),
                        ("valid_to", Value::from(h.valid.to)),
                    ]),
                ))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        let remembering = retrieval
            .unreached
            .iter()
            .map(|u| {
                Ok(entry([
                    ("doc", Value::from(u.doc.to_string())),
                    ("title", Value::from(title(u.doc)?)),
                    ("similarity", Value::from(u.similarity)),
                ]))
            })
            .collect::<Result<Vec<_>, Error>>()?;

        // Which hits and unreached documents are still in: hits keep their
        // rank order when one is dropped, so the template never sees a
        // reshuffle, only a shorter list.
        let mut kept: Vec<usize> = (0..hits.len()).collect();
        let mut remembered = remembering.len();
        let template = self
            .env
            .get_template("context")
            .map_err(|e| template_error(&e))?;
        loop {
            let mut ctx: BTreeMap<&str, Value> = vars
                .iter()
                .map(|&(k, v)| (k, Value::from(v.to_owned())))
                .collect();
            ctx.insert(
                "hits",
                kept.iter().map(|&i| hits[i].1.clone()).collect::<Value>(),
            );
            ctx.insert(
                "remembering",
                remembering[..remembered].iter().cloned().collect::<Value>(),
            );
            let text = template
                .render(Value::from(ctx))
                .map_err(|e| template_error(&e))?;
            let tokens = counter.count(&text)?;
            if tokens <= budget {
                return Ok(Prompt {
                    text,
                    tokens,
                    used: kept
                        .iter()
                        .map(|&i| (retrieval.hits[i].doc, retrieval.hits[i].chunk))
                        .collect(),
                    remembering: retrieval.unreached[..remembered]
                        .iter()
                        .map(|u| u.doc)
                        .collect(),
                });
            }
            // The weakest hit by score, not the last in the list, and the
            // later of a tie: a host may pass a retrieval it reordered.
            if let Some(weakest) = (0..kept.len())
                .min_by(|&a, &b| hits[kept[a]].0.total_cmp(&hits[kept[b]].0).then(b.cmp(&a)))
            {
                kept.remove(weakest);
            } else if remembered > 0 {
                remembered -= 1;
            } else {
                return Err(Error::TokenBudget {
                    needed: tokens,
                    budget,
                });
            }
        }
    }
}

fn entry<const N: usize>(fields: [(&'static str, Value); N]) -> Value {
    Value::from(BTreeMap::from(fields))
}

fn template_error(e: &minijinja::Error) -> Error {
    Error::Template(e.to_string())
}

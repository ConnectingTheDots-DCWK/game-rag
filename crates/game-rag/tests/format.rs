//! Prompt formatting: what the default templates say, what a budget drops
//! and in which order, and that a broken template fails loudly.
#![cfg(feature = "templates")]

mod common;

use common::{id, meta, model};
use game_rag::{
    ChunkInput, DEFAULT_TEMPLATE, Error, Estimate, Explanation, Format, Pack, PackWriter, Rag,
    Retrieval, Scored, TokenCounter, Unreached, Valid,
};

/// A runtime with documents 1–5 open, titled "doc n". Formatting reads
/// only titles, so no scope is needed.
fn rag() -> Rag {
    let mut w = PackWriter::new(model(2), "en-US");
    for n in 1..=5 {
        w.add(
            meta(n),
            vec![ChunkInput {
                text: format!("text {n}"),
                vector: vec![1.0, 0.0],
                valid: Valid::default(),
            }],
        )
        .unwrap();
    }
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(w.finish()).unwrap())
        .unwrap();
    rag
}

fn hit(n: u128, text: &'static str, score: f32) -> Scored<'static> {
    Scored {
        doc: id(n),
        chunk: 0,
        text,
        valid: Valid::default(),
        score,
        explanation: Explanation::default(),
    }
}

fn unreached(n: u128, similarity: f32) -> Unreached {
    Unreached {
        doc: id(n),
        similarity,
    }
}

/// Counts words: budgets in tests are then easy to read.
struct Words;
impl TokenCounter for Words {
    fn count(&self, text: &str) -> Result<usize, Error> {
        Ok(text.split_whitespace().count())
    }
}

#[test]
fn the_default_template_gives_each_hit_under_its_title() {
    let rag = rag();
    let r = Retrieval {
        hits: vec![hit(2, "The mill grinds.", 0.9), hit(1, "The gate.", 0.5)],
        unreached: vec![],
    };
    let p = Format::default()
        .render(&rag, &r, &[], 1000, &Estimate)
        .unwrap();
    assert_eq!(
        p.text,
        "[doc 2]\nThe mill grinds.\n\n[doc 1]\nThe gate.\n\n"
    );
    assert_eq!(p.used, vec![(id(2), 0), (id(1), 0)]);
    assert_eq!(p.tokens, Estimate.count(&p.text).unwrap());
}

#[test]
fn what_is_unreached_is_named_but_not_given() {
    let rag = rag();
    let r = Retrieval {
        hits: vec![hit(1, "The gate.", 0.5)],
        unreached: vec![unreached(3, 0.9), unreached(4, 0.85)],
    };
    let p = Format::default()
        .render(&rag, &r, &[], 1000, &Estimate)
        .unwrap();
    assert!(
        p.text.ends_with(
            "You feel you know something about doc 3, doc 4, but you cannot quite recall it."
        ),
        "{:?}",
        p.text
    );
    assert_eq!(p.remembering, vec![id(3), id(4)]);
    // Nothing unreached: no snippet at all.
    let none = Retrieval {
        unreached: vec![],
        ..r
    };
    let p = Format::default()
        .render(&rag, &none, &[], 1000, &Estimate)
        .unwrap();
    assert!(!p.text.contains("recall"));
}

#[test]
fn a_budget_drops_the_lowest_scored_hits_first_then_the_unreached() {
    let rag = rag();
    let f = Format::new(
        "{% for h in hits %}{{ h.text }} {% endfor %}|{% include 'remembering' %}",
        "{% for r in remembering %}{{ r.title }} {% endfor %}",
    )
    .unwrap();
    // Not sorted by score: the weakest goes first wherever it is.
    let r = Retrieval {
        hits: vec![
            hit(1, "one one", 0.9),
            hit(2, "two two", 0.2),
            hit(3, "three three", 0.5),
        ],
        unreached: vec![unreached(4, 0.9), unreached(5, 0.8)],
    };
    let render = |budget| f.render(&rag, &r, &[], budget, &Words);
    // Everything: 6 words of hits, "|doc", "4", "doc", "5".
    let all = render(100).unwrap();
    assert_eq!(all.tokens, 10);
    assert_eq!(all.used.len(), 3);
    let p = render(8).unwrap();
    assert_eq!(p.used, vec![(id(1), 0), (id(3), 0)]);
    assert_eq!(p.text, "one one three three |doc 4 doc 5 ");
    let p = render(4).unwrap();
    assert!(p.used.is_empty());
    assert_eq!(p.remembering, vec![id(4), id(5)]);
    let p = render(2).unwrap();
    assert_eq!(p.remembering, vec![id(4)]);
    assert_eq!(
        render(0),
        Err(Error::TokenBudget {
            needed: 1,
            budget: 0
        })
    );
}

#[test]
fn a_host_passes_its_own_variables() {
    let rag = rag();
    let f = Format::new(
        "{{ name }} knows: {% for h in hits %}{{ h.text }}{% endfor %}",
        "",
    )
    .unwrap();
    let r = Retrieval {
        hits: vec![hit(1, "the gate", 0.5)],
        unreached: vec![],
    };
    let p = f
        .render(&rag, &r, &[("name", "Orsa")], 100, &Estimate)
        .unwrap();
    assert_eq!(p.text, "Orsa knows: the gate");
}

#[test]
fn a_broken_template_fails_instead_of_leaving_a_hole() {
    let rag = rag();
    assert!(matches!(
        Format::new("{% for h in hits %}", ""),
        Err(Error::Template(_))
    ));
    assert!(matches!(
        Format::new(DEFAULT_TEMPLATE, "{{ "),
        Err(Error::Template(_))
    ));
    // A typo compiles, and fails the first render rather than printing "".
    let typo = Format::new("{{ nmae }}", "").unwrap();
    assert!(matches!(
        typo.render(
            &rag,
            &Retrieval::default(),
            &[("name", "Orsa")],
            100,
            &Estimate
        ),
        Err(Error::Template(_))
    ));
}

#[test]
fn a_hit_from_a_document_no_pack_has_is_refused() {
    let r = Retrieval {
        hits: vec![hit(9, "stray", 0.5)],
        unreached: vec![],
    };
    assert_eq!(
        Format::default().render(&rag(), &r, &[], 100, &Estimate),
        Err(Error::UnknownDocument(id(9)))
    );
}

#[test]
fn the_estimate_is_a_token_per_three_bytes_rounded_up() {
    assert_eq!(Estimate.count("").unwrap(), 0);
    assert_eq!(Estimate.count("abc").unwrap(), 1);
    assert_eq!(Estimate.count("abcd").unwrap(), 2);
    // A CJK character is three bytes: about a token each.
    assert_eq!(Estimate.count("鍛冶屋").unwrap(), 3);
}

#[test]
fn a_template_sees_when_a_hit_is_true_and_none_where_it_is_open() {
    let rag = rag();
    let mut ended = hit(1, "The old king.", 0.9);
    ended.valid = Valid {
        from: Some(10),
        to: Some(100),
    };
    let mut current = hit(2, "The land.", 0.5);
    current.valid = Valid {
        from: None,
        to: Some(7),
    };
    let r = Retrieval {
        hits: vec![ended, current],
        unreached: vec![],
    };
    let f = Format::new(
        "{% for h in hits %}{{ h.valid_from }}-{{ h.valid_to }};{% endfor %}",
        "",
    )
    .unwrap();
    let p = f.render(&rag, &r, &[], 1000, &Estimate).unwrap();
    assert_eq!(p.text, "10-100;None-7;");
}

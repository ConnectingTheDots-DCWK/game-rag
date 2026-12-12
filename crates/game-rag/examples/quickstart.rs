//! The whole path, small: bake a few lore entries into a pack, give two
//! characters different knowledge of them, ask both the same question, and
//! print the context each would hand its language model.
//!
//! ```sh
//! bash tool/fetch_model.sh
//! cargo run -p game-rag --example quickstart --features onnx,templates
//! ```
//!
//! A real game bakes with `game-rag-bake`, which chunks documents with
//! docling and is the same embedder underneath; this does it by hand, one
//! chunk per paragraph, so every step is on the page.
#![allow(clippy::print_stdout)]

use std::error::Error;
use std::fs;
use std::path::PathBuf;

use game_rag::{
    ChunkInput, DocId, DocumentMeta, Embedder, Estimate, Format, Kind, ModelSpec, OnnxEmbedder,
    Pack, PackWriter, Rag, Valid,
};

/// The world: a marsh town, its smith, a guild, and a way into a mine
/// that few remember.
const LORE: [(&str, &str); 5] = [
    (
        "Orsa, the blacksmith",
        "Orsa keeps the forge at the east gate of Fenmoor. She repairs armour \
         for coin, but tempers a blade only for someone who brings her \
         starsilver from the Hollow Mine.\n\n\
         She distrusts the Lantern Guild since they closed the mine road.",
    ),
    (
        "Fenmoor",
        "A marsh town built on stilts. The east gate leads to the mine road; \
         the mill sits on the western channel.\n\n\
         The tavern, the Drowned Lamp, is where travellers hear rumours.",
    ),
    (
        "The Lantern Guild",
        "A merchant guild that controls lamp oil and the night watch across \
         the marshes. It sells passage permits for the mine road at a steep \
         price.",
    ),
    (
        "The collapse of the Hollow Mine",
        "Last winter the upper galleries of the Hollow Mine fell in. The \
         Lantern Guild closed the mine road the next morning and has kept it \
         closed since.",
    ),
    (
        "The drainage tunnel",
        "Under the mill on the western channel, an old drainage tunnel runs \
         north to the Hollow Mine's lower galleries. The miners used it \
         before the road was built; few remember it now.",
    ),
];

const QUESTION: &str = "Is there another way into the Hollow Mine?";

fn main() -> Result<(), Box<dyn Error>> {
    let dir = std::env::args().nth(1).map_or_else(
        || {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../.cache/models/multilingual-e5-small-int8")
        },
        PathBuf::from,
    );
    let read = |file: &str| {
        fs::read(dir.join(file)).map_err(|e| {
            format!(
                "{}: {e}; fetch the model with bash tool/fetch_model.sh",
                dir.join(file).display()
            )
        })
    };
    // ONNX Runtime reads the model file itself. A shipped game would load
    // `model.ort` in place instead (`game-rag-bake convert`, then
    // `OnnxEmbedder::from_ort`), holding even less.
    let mut embedder = OnnxEmbedder::from_file(
        &dir.join("model.onnx"),
        &read("tokenizer.json")?,
        ModelSpec {
            id: "intfloat/multilingual-e5-small/int8".into(),
            dim: 384,
            max_tokens: 512,
            query_prefix: "query: ".into(),
            passage_prefix: "passage: ".into(),
        },
        0,
    )?;

    // Bake. Ids are the editor's to assign; here, 1 to 5.
    let ids: Vec<DocId> = (1..=LORE.len() as u128).map(DocId::from_u128).collect();
    let mut writer = PackWriter::new(embedder.model().clone(), "en-US");
    for (&id, (title, text)) in ids.iter().zip(LORE) {
        let paragraphs: Vec<&str> = text.split("\n\n").collect();
        let vectors = embedder.embed(Kind::Passage, &paragraphs)?;
        let chunks = paragraphs
            .iter()
            .zip(vectors)
            .map(|(p, vector)| ChunkInput {
                text: (*p).to_owned(),
                vector,
                valid: Valid::default(),
            })
            .collect();
        let meta = DocumentMeta {
            id,
            title: title.into(),
            importance: 0.0,
            story_time: None,
            links: vec![],
            aliases: vec![],
        };
        writer.add(meta, chunks)?;
    }
    let bytes = writer.finish();

    // Run: the game opens the pack from bytes it read however it likes.
    let mut rag = Rag::new();
    rag.open_pack(Pack::from_bytes(bytes)?)?;
    let [orsa, fenmoor, guild, collapse, tunnel] = ids[..] else {
        unreachable!("five documents")
    };

    // Orsa knows the tunnel and has it in mind.
    let smith = rag.create_scope();
    rag.grant(smith, &[orsa, fenmoor, tunnel])?;
    rag.load(smith, &[orsa, fenmoor, tunnel])?;

    // A Guild clerk could know of it too, but has not loaded it: asked, she
    // is trying to remember.
    let clerk = rag.create_scope();
    rag.grant(clerk, &[fenmoor, guild, collapse, tunnel])?;
    rag.load(clerk, &[fenmoor, guild, collapse])?;

    let format = Format::default();
    println!("Q: {QUESTION}\n");
    for (name, scope) in [("Orsa", smith), ("The Guild clerk", clerk)] {
        let retrieval = rag.retrieve_text(&mut embedder, scope, QUESTION, 2)?;
        let prompt = format.render(&rag, &retrieval, &[], 200, &Estimate)?;
        println!("── {name} ({} tokens) ──\n{}\n", prompt.tokens, prompt.text);
        // What went into the prompt ranks lower next time, so a character
        // does not repeat itself.
        rag.mark_used(scope, &prompt.used)?;
    }
    Ok(())
}

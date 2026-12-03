//! The smallest complete use of the crate: `cargo run -p game-rag --example quickstart`.
//!
//! A placeholder until the public API exists. It will become: build an index
//! from a handful of lore entries, ask it a question, print what it retrieved.
#![allow(clippy::print_stdout)]

fn main() {
    println!("game-rag {}", game_rag::VERSION);
}

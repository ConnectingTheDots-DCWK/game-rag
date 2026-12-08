//! `game-rag-bake`: a manifest in, a pack out.
//!
//! ```sh
//! bash tool/fetch_model.sh
//! cargo run --release -p game-rag-bake -- testbed/corpora/sample/manifest.json \
//!     --model .cache/models/multilingual-e5-small-int8 -o sample.pack
//! ```
//!
//! `convert --model <dir>` writes the model in ONNX Runtime's own format
//! beside it, `model.ort` and `model.ort.json`, for a game to load in
//! place (`OnnxEmbedder::from_ort`).
// A command-line tool reports to its terminal and sets its exit status.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use game_rag_bake::{Options, bake, convert_model, load_model, read_manifest};

const USAGE: &str = "usage: game-rag-bake <manifest.json> --model <dir> -o <out.pack> \
                     [--chunk-tokens N] [--threads N]\n       \
                     game-rag-bake convert --model <dir>";

struct Args {
    manifest: PathBuf,
    model: PathBuf,
    out: PathBuf,
    options: Options,
    threads: usize,
}

fn parse(args: &[String]) -> Option<Args> {
    let (mut manifest, mut model, mut out) = (None, None, None);
    let mut options = Options::default();
    let mut threads = 0;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" => model = Some(PathBuf::from(it.next()?)),
            "-o" | "--out" => out = Some(PathBuf::from(it.next()?)),
            "--chunk-tokens" => options.chunk_tokens = it.next()?.parse().ok()?,
            "--threads" => threads = it.next()?.parse().ok()?,
            s if !s.starts_with('-') && manifest.is_none() => manifest = Some(PathBuf::from(s)),
            _ => return None,
        }
    }
    Some(Args {
        manifest: manifest?,
        model: model?,
        out: out?,
        options,
        threads,
    })
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [command, flag, dir] = args.as_slice()
        && command == "convert"
        && flag == "--model"
    {
        return match convert_model(Path::new(dir)) {
            Ok(c) => {
                println!(
                    "{dir}/model.ort: converted from the ONNX model {}",
                    c.source
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let Some(args) = parse(&args) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &Args) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    let manifest = read_manifest(&args.manifest)?;
    let mut model = load_model(&args.model, args.threads)?;
    let base = args.manifest.parent().unwrap_or(Path::new("."));
    let baked = bake(&manifest, base, &mut model, args.options)?;
    std::fs::write(&args.out, &baked.pack)
        .map_err(|e| format!("cannot write {}: {e}", args.out.display()))?;
    println!(
        "{}: {} documents, {} chunks, {} bytes, {} ({:.1} s)",
        args.out.display(),
        baked.documents,
        baked.chunks,
        baked.pack.len(),
        manifest.locale,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

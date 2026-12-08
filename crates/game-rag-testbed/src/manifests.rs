//! Bake manifests for the committed corpora, written next to them.
//!
//! Each corpus is kept as its authors keep it; this is the small adapter a
//! game's own tools would be, so the bake sees only manifests. The output is
//! committed and must not change unless the corpus does: ids are derived,
//! never random, and documents are sorted.

use std::path::Path;

use serde_json::{Value, json};
use uuid::Uuid;

/// Writes every corpus's manifests under `testbed/corpora`, returning the
/// files written.
pub(crate) fn write_all(corpora: &Path) -> Result<Vec<String>, String> {
    let mut written = Vec::new();
    for (file, manifest) in sample(&corpora.join("sample"))?
        .into_iter()
        .chain(elsenmar(&corpora.join("elsenmar"))?)
        .chain(srd(&corpora.join("srd"))?)
    {
        let text = serde_json::to_string_pretty(&manifest).expect("a manifest serialises") + "\n";
        std::fs::write(&file, text).map_err(|e| format!("cannot write {file}: {e}"))?;
        written.push(file);
    }
    Ok(written)
}

fn sorted_dir(dir: &Path) -> Result<Vec<std::path::PathBuf>, String> {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    Ok(entries)
}

/// One Markdown file per document; the id is a name-based UUID of the file
/// stem, so it is stable without being stored anywhere; the title is the
/// first heading.
fn sample(dir: &Path) -> Result<Vec<(String, Value)>, String> {
    let documents = markdown_dir(dir, "", "sample")?;
    Ok(vec![(
        dir.join("manifest.json").display().to_string(),
        json!({ "locale": "en-US", "documents": documents }),
    )])
}

/// The SRD's spells, written by `srd/extract.py`: a folder per locale, the
/// same file stems in each, so the same ids; titles are each language's own.
fn srd(dir: &Path) -> Result<Vec<(String, Value)>, String> {
    let mut out = Vec::new();
    for locale in ["en-US", "it-IT"] {
        let documents = markdown_dir(&dir.join(locale), &format!("{locale}/"), "srd")?;
        out.push((
            dir.join(format!("manifest.{locale}.json"))
                .display()
                .to_string(),
            json!({ "locale": locale, "documents": documents }),
        ));
    }
    Ok(out)
}

/// The `*.md` files of `dir`, sorted, as manifest documents with paths
/// prefixed by `prefix` and ids derived from `corpus` and the file stem.
fn markdown_dir(dir: &Path, prefix: &str, corpus: &str) -> Result<Vec<Value>, String> {
    let mut documents = Vec::new();
    for path in sorted_dir(dir)? {
        if path.extension().is_none_or(|e| e != "md") {
            continue;
        }
        let key = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or("a non-UTF-8 file name")?;
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let title = text
            .lines()
            .find_map(|l| l.strip_prefix("# "))
            .ok_or_else(|| format!("{} has no `# ` title", path.display()))?;
        let id = Uuid::new_v5(
            &Uuid::NAMESPACE_URL,
            format!("game-rag:testbed/{corpus}/{key}").as_bytes(),
        );
        documents.push(
            json!({ "id": id, "key": key, "title": title, "path": format!("{prefix}{key}.md") }),
        );
    }
    Ok(documents)
}

/// A Ripple Effect project: each narration bundle is a document with one
/// Markdown file per locale, and its id is the one Ripple's registry already
/// gave it, as a Ripple exporter would. One manifest per locale, the same ids
/// in each.
///
/// Titles are the bundle names made readable, in English for both locales:
/// Ripple keeps no localised passage titles. They are metadata only; the bake
/// embeds the text and its headings, not the title.
fn elsenmar(dir: &Path) -> Result<Vec<(String, Value)>, String> {
    let registry_path = dir.join(".ripple/registry.json");
    let registry: Value = serde_json::from_str(
        &std::fs::read_to_string(&registry_path)
            .map_err(|e| format!("cannot read {}: {e}", registry_path.display()))?,
    )
    .map_err(|e| format!("{} is not valid: {e}", registry_path.display()))?;
    let mut bundles: Vec<(String, Uuid, String)> = Vec::new();
    find_bundles(&registry, &mut bundles);
    // An editor duplicate left in the project: a heading and no text, which
    // the bake rightly refuses as a document with nothing to retrieve.
    bundles.retain(|(name, ..)| !name.ends_with(" copy"));
    bundles.sort();
    if bundles.is_empty() {
        return Err(format!(
            "{} lists no narration bundles",
            registry_path.display()
        ));
    }
    let mut out = Vec::new();
    for locale in ["en-US", "it-IT"] {
        let mut documents = Vec::new();
        for (name, id, path) in &bundles {
            let file = format!("{path}/{locale}.md");
            if !dir.join(&file).is_file() {
                return Err(format!("{name} has no {locale} text"));
            }
            documents.push(json!({ "id": id, "key": name, "title": readable(name), "path": file }));
        }
        out.push((
            dir.join(format!("manifest.{locale}.json"))
                .display()
                .to_string(),
            json!({ "locale": locale, "documents": documents }),
        ));
    }
    Ok(out)
}

fn find_bundles(v: &Value, out: &mut Vec<(String, Uuid, String)>) {
    match v {
        Value::Object(o) if o.get("kind").and_then(Value::as_str) == Some("narrationBundle") => {
            if let (Some(name), Some(id), Some(path)) = (
                o.get("name").and_then(Value::as_str),
                o.get("id")
                    .and_then(Value::as_str)
                    .and_then(|s| Uuid::try_parse(s).ok()),
                o.get("path").and_then(Value::as_str),
            ) {
                out.push((name.to_owned(), id, path.to_owned()));
            }
        }
        Value::Object(o) => o.values().for_each(|v| find_bundles(v, out)),
        Value::Array(a) => a.iter().for_each(|v| find_bundles(v, out)),
        _ => {}
    }
}

/// `at-elsenmars-gates-the-captain-first` → `At elsenmars gates the captain
/// first`. Good enough for a label; not a title an author would write.
fn readable(name: &str) -> String {
    let s = name.replace('-', " ");
    let mut c = s.chars();
    c.next()
        .map(|f| f.to_uppercase().chain(c).collect())
        .unwrap_or_default()
}

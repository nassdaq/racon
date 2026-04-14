mod exploration;
mod io;
mod memory;
mod reasoning;

use anyhow::{Context, Result};
use tracing::info;
use tracing_subscriber::EnvFilter;

use crate::exploration::engine as exploration_engine;
use crate::io::{input, output};
use crate::memory::embeddings::Embedder;
use crate::memory::vector_store::{Config as StoreConfig, InsertOutcome, VectorStore};
use crate::reasoning::confidence::{score as score_confidence, Label, Thresholds};

const MODEL_REPO: &str = "sentence-transformers/all-MiniLM-L6-v2";

fn data_dir() -> std::path::PathBuf {
    if let Some(home) = dirs::home_dir() {
        home.join(".racon")
    } else {
        std::path::PathBuf::from(".racon")
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| {
            EnvFilter::new("info,hnsw_rs=warn,hf_hub=warn")
        }))
        .init();

    output::banner();

    info!("loading embedder ({MODEL_REPO})");
    println!("racon> loading embedder (first run downloads ~80MB)...");
    let embedder = Embedder::load(MODEL_REPO).context("load embedder")?;
    println!("racon> embedder ready.");

    let store_cfg = StoreConfig {
        data_dir: data_dir(),
        max_elements: 100_000,
        max_nb_connection: 16,
        ef_construction: 200,
        ef_search: 48,
        recall_k: 3,
    };
    let mut store = VectorStore::open(store_cfg).context("open vector store")?;
    println!("racon> memory loaded: {} episode(s).", store.len());
    let thresholds = Thresholds::default();
    println!(
        "racon> thresholds: confident>={:.2} uncertain>={:.2}",
        thresholds.confident, thresholds.uncertain
    );
    println!();

    loop {
        let Some(line) = input::prompt("you> ")? else {
            println!();
            break;
        };
        if line.is_empty() {
            continue;
        }
        match line.as_str() {
            "/quit" | "/exit" | "exit" | "quit" => break,
            "/forget" => {
                let path = data_dir().join("episodic.jsonl");
                if path.exists() {
                    std::fs::remove_file(&path).context("remove episodic log")?;
                }
                println!("racon> wiped {}. restart to reload empty memory.", path.display());
                break;
            }
            "/stats" => {
                let (pos, neg, neu) = store.feedback_counts();
                println!(
                    "racon> episodes={} feedback +{} -{} ~{}",
                    store.len(),
                    pos,
                    neg,
                    neu
                );
                continue;
            }
            _ => {}
        }

        let vector = embedder.embed(&line).context("embed input")?;
        let recalls = store.search(&vector);
        let conf = score_confidence(&recalls, &thresholds);
        output::render_response(&line, &recalls, &conf);

        if matches!(conf.label, Label::Unknown) {
            println!("racon>   exploring wikipedia...");
            match exploration_engine::explore(&line, 2) {
                Ok(exp) if !exp.facts.is_empty() => {
                    println!("racon>   learned {} fact(s):", exp.facts.len());
                    for (i, fact) in exp.facts.iter().enumerate() {
                        println!("    {}. {} — {}", i + 1, fact.title, truncate(&fact.extract, 200));
                        println!("       {}", fact.source_url);
                        let fact_text =
                            format!("{}. {}", fact.title, fact.extract);
                        match embedder.embed(&fact_text) {
                            Ok(v) => {
                                let _ = store
                                    .insert_explored(fact_text, v, Some(fact.source_url.clone()))
                                    .context("store explored fact")?;
                            }
                            Err(e) => tracing::warn!("embed fact failed: {e}"),
                        }
                    }
                }
                Ok(_) => println!("racon>   wikipedia returned nothing useful."),
                Err(e) => println!("racon>   exploration failed: {e}"),
            }
        }

        let feedback = input::feedback_prompt().context("read feedback")?;
        let outcome = store
            .insert(
                line,
                vector,
                Some(conf.value),
                Some(conf.label.to_string()),
                Some(feedback),
            )
            .context("store episode")?;
        if let InsertOutcome::Duplicate { existing_id } = outcome {
            println!("racon> (skipped storing — duplicate of episode #{existing_id})");
        }
    }

    println!("racon> bye. {} episode(s) persisted.", store.len());
    Ok(())
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}

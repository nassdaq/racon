use anyhow::Result;
use tracing::info;

use super::wikipedia::{self, Fact};

pub struct Exploration {
    #[allow(dead_code)]
    pub query: String,
    pub facts: Vec<Fact>,
}

pub fn explore(query: &str, max_results: usize) -> Result<Exploration> {
    info!("exploration: looking up {query:?} on wikipedia");
    let facts = wikipedia::lookup(query, max_results)?;
    Ok(Exploration {
        query: query.to_string(),
        facts,
    })
}

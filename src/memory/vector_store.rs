use anyhow::{Context, Result};
use hnsw_rs::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum Feedback {
    Positive,
    Negative,
    Neutral,
}

#[derive(Debug, Clone, Copy)]
pub enum InsertOutcome {
    Inserted(#[allow(dead_code)] usize),
    Duplicate { existing_id: usize },
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum Origin {
    User,
    Explored,
}

impl Default for Origin {
    fn default() -> Self {
        Origin::User
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct Episode {
    pub id: usize,
    pub text: String,
    pub vector: Vec<f32>,
    #[serde(default)]
    pub confidence: Option<f32>,
    #[serde(default)]
    pub confidence_label: Option<String>,
    #[serde(default)]
    pub feedback: Option<Feedback>,
    #[serde(default)]
    pub origin: Origin,
    #[serde(default)]
    pub source: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Recall {
    #[allow(dead_code)]
    pub id: usize,
    pub text: String,
    pub score: f32,
    pub origin: Origin,
    #[allow(dead_code)]
    pub source: Option<String>,
}

pub struct VectorStore {
    hnsw: Hnsw<'static, f32, DistCosine>,
    episodes: Vec<Episode>,
    log_path: PathBuf,
    ef_search: usize,
    recall_k: usize,
}

pub struct Config {
    pub data_dir: PathBuf,
    pub max_elements: usize,
    pub max_nb_connection: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    pub recall_k: usize,
}

impl VectorStore {
    pub fn open(cfg: Config) -> Result<Self> {
        std::fs::create_dir_all(&cfg.data_dir)
            .with_context(|| format!("create data dir {:?}", cfg.data_dir))?;
        let log_path = cfg.data_dir.join("episodic.jsonl");

        let hnsw = Hnsw::<f32, DistCosine>::new(
            cfg.max_nb_connection,
            cfg.max_elements,
            16,
            cfg.ef_construction,
            DistCosine {},
        );

        let mut store = Self {
            hnsw,
            episodes: Vec::new(),
            log_path,
            ef_search: cfg.ef_search,
            recall_k: cfg.recall_k,
        };
        store.replay()?;
        Ok(store)
    }

    fn replay(&mut self) -> Result<()> {
        if !self.log_path.exists() {
            return Ok(());
        }
        let file = File::open(&self.log_path)?;
        let reader = BufReader::new(file);
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let ep: Episode = serde_json::from_str(&line)?;
            self.hnsw.insert((ep.vector.as_slice(), ep.id));
            self.episodes.push(ep);
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.episodes.len()
    }

    pub fn insert(
        &mut self,
        text: String,
        vector: Vec<f32>,
        confidence: Option<f32>,
        confidence_label: Option<String>,
        feedback: Option<Feedback>,
    ) -> Result<InsertOutcome> {
        self.insert_inner(Episode {
            id: 0,
            text,
            vector,
            confidence,
            confidence_label,
            feedback,
            origin: Origin::User,
            source: None,
        })
    }

    pub fn insert_explored(
        &mut self,
        text: String,
        vector: Vec<f32>,
        source: Option<String>,
    ) -> Result<InsertOutcome> {
        self.insert_inner(Episode {
            id: 0,
            text,
            vector,
            confidence: None,
            confidence_label: None,
            feedback: None,
            origin: Origin::Explored,
            source,
        })
    }

    fn insert_inner(&mut self, mut ep: Episode) -> Result<InsertOutcome> {
        if !self.episodes.is_empty() {
            let dup_check = self.hnsw.search(ep.vector.as_slice(), 1, self.ef_search);
            if let Some(top) = dup_check.first() {
                let sim = 1.0 - top.distance;
                if sim >= 0.99 {
                    return Ok(InsertOutcome::Duplicate {
                        existing_id: top.d_id,
                    });
                }
            }
        }

        let id = self.episodes.len();
        ep.id = id;
        self.hnsw.insert((ep.vector.as_slice(), ep.id));
        append_jsonl(&self.log_path, &ep)?;
        self.episodes.push(ep);
        Ok(InsertOutcome::Inserted(id))
    }

    pub fn feedback_counts(&self) -> (usize, usize, usize) {
        let mut pos = 0;
        let mut neg = 0;
        let mut neu = 0;
        for e in &self.episodes {
            match e.feedback {
                Some(Feedback::Positive) => pos += 1,
                Some(Feedback::Negative) => neg += 1,
                Some(Feedback::Neutral) => neu += 1,
                None => {}
            }
        }
        (pos, neg, neu)
    }

    pub fn search(&self, query: &[f32]) -> Vec<Recall> {
        if self.episodes.is_empty() {
            return Vec::new();
        }
        let neighbours = self.hnsw.search(query, self.recall_k, self.ef_search);
        neighbours
            .into_iter()
            .filter_map(|n| {
                self.episodes.get(n.d_id).map(|ep| Recall {
                    id: ep.id,
                    text: ep.text.clone(),
                    score: 1.0 - n.distance,
                    origin: ep.origin,
                    source: ep.source.clone(),
                })
            })
            .collect()
    }
}

fn append_jsonl(path: &Path, ep: &Episode) -> Result<()> {
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    let line = serde_json::to_string(ep)?;
    f.write_all(line.as_bytes())?;
    f.write_all(b"\n")?;
    Ok(())
}

use crate::memory::vector_store::{Origin, Recall};
use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum Label {
    Confident,
    Uncertain,
    Unknown,
}

impl fmt::Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Label::Confident => write!(f, "confident"),
            Label::Uncertain => write!(f, "uncertain"),
            Label::Unknown => write!(f, "unknown"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConfidenceScore {
    pub value: f32,
    pub label: Label,
    pub max_score: f32,
    #[allow(dead_code)]
    pub strong_hits: usize,
}

pub struct Thresholds {
    pub confident: f32,
    pub uncertain: f32,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            confident: 0.65,
            uncertain: 0.40,
        }
    }
}

pub fn score(recalls: &[Recall], t: &Thresholds) -> ConfidenceScore {
    let knowledge: Vec<&Recall> = recalls
        .iter()
        .filter(|r| matches!(r.origin, Origin::Explored))
        .collect();

    if knowledge.is_empty() {
        return ConfidenceScore {
            value: 0.0,
            label: Label::Unknown,
            max_score: 0.0,
            strong_hits: 0,
        };
    }

    let max_score = knowledge
        .iter()
        .map(|r| r.score)
        .fold(f32::NEG_INFINITY, f32::max)
        .max(0.0);

    let strong_hits = knowledge.iter().filter(|r| r.score >= t.confident).count();

    let label = if max_score >= t.confident {
        Label::Confident
    } else if max_score >= t.uncertain {
        Label::Uncertain
    } else {
        Label::Unknown
    };

    ConfidenceScore {
        value: max_score.clamp(0.0, 1.0),
        label,
        max_score,
        strong_hits,
    }
}

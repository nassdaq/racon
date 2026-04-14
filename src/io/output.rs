use crate::memory::vector_store::{Origin, Recall};
use crate::reasoning::confidence::{ConfidenceScore, Label};

pub fn render_response(current: &str, recalls: &[Recall], score: &ConfidenceScore) {
    let tag = match score.label {
        Label::Confident => "confident",
        Label::Uncertain => "uncertain",
        Label::Unknown => "unknown",
    };
    println!(
        "racon> [{}|{:.3}] you said: {current}",
        tag, score.max_score
    );

    if recalls.is_empty() {
        println!("racon>   no prior memory. would explore if exploration engine existed.");
        return;
    }

    println!("racon>   recalled {} fragment(s):", recalls.len());
    for (i, r) in recalls.iter().enumerate() {
        let tag = match r.origin {
            Origin::Explored => "fact",
            Origin::User => "self ",
        };
        println!("    {}. [{}|{:.3}] {}", i + 1, tag, r.score, r.text);
    }

    match score.label {
        Label::Confident => {
            println!("racon>   answer grounded in memory.");
        }
        Label::Uncertain => {
            println!("racon>   partial match only. would normally explore.");
        }
        Label::Unknown => {
            println!("racon>   nothing close enough. would explore.");
        }
    }
}

pub fn banner() {
    println!("racon · curious-ai · phase 3a (memory + confidence + wikipedia)");
    println!("type text and press enter. commands: /stats /forget /quit");
    println!();
}

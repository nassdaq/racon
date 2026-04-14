use crate::memory::vector_store::Feedback;
use std::io::{self, BufRead, Write};

pub fn prompt(prefix: &str) -> io::Result<Option<String>> {
    print!("{prefix}");
    io::stdout().flush()?;
    let stdin = io::stdin();
    let mut line = String::new();
    let n = stdin.lock().read_line(&mut line)?;
    if n == 0 {
        return Ok(None);
    }
    let trimmed = line.trim().to_string();
    if trimmed.is_empty() {
        return Ok(Some(String::new()));
    }
    Ok(Some(trimmed))
}

pub fn feedback_prompt() -> io::Result<Feedback> {
    print!("feedback> helpful? [y]es / [n]o / [enter] skip: ");
    io::stdout().flush()?;
    let stdin = io::stdin();
    let mut line = String::new();
    let n = stdin.lock().read_line(&mut line)?;
    if n == 0 {
        return Ok(Feedback::Neutral);
    }
    Ok(match line.trim().to_lowercase().as_str() {
        "y" | "yes" | "+" => Feedback::Positive,
        "n" | "no" | "-" => Feedback::Negative,
        _ => Feedback::Neutral,
    })
}

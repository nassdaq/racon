use anyhow::{Context, Result};
use serde::Deserialize;
use std::time::Duration;

const USER_AGENT: &str = "racon/0.1 (curious-ai blueprint; local self-learning agent)";
const TIMEOUT_SECS: u64 = 8;

const STRIP_PREFIXES: &[&str] = &[
    "tell me about ",
    "tell me ",
    "what is a ",
    "what is an ",
    "what is ",
    "what's ",
    "what are ",
    "who is ",
    "who was ",
    "who are ",
    "explain ",
    "describe ",
    "define ",
    "how does ",
    "how do ",
    "why is ",
    "why was ",
    "where is ",
    "when was ",
];

fn clean_query(q: &str) -> String {
    let mut s = q.trim().trim_end_matches('?').trim().to_lowercase();
    loop {
        let before = s.clone();
        for p in STRIP_PREFIXES {
            if let Some(rest) = s.strip_prefix(p) {
                s = rest.trim().to_string();
                break;
            }
        }
        if s == before {
            break;
        }
    }
    s
}

#[derive(Debug, Clone)]
pub struct Fact {
    pub title: String,
    pub extract: String,
    pub source_url: String,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)]
struct OpenSearch(
    String,
    Vec<String>,
    Vec<String>,
    #[serde(default)] Vec<String>,
);

#[derive(Debug, Deserialize)]
struct QuerySearchResponse {
    query: QuerySearchInner,
}

#[derive(Debug, Deserialize)]
struct QuerySearchInner {
    search: Vec<QuerySearchHit>,
}

#[derive(Debug, Deserialize)]
struct QuerySearchHit {
    title: String,
}

#[derive(Debug, Deserialize)]
struct Summary {
    title: String,
    #[serde(default)]
    extract: String,
    #[serde(default)]
    content_urls: Option<ContentUrls>,
}

#[derive(Debug, Deserialize)]
struct ContentUrls {
    #[serde(default)]
    desktop: Option<UrlBundle>,
}

#[derive(Debug, Deserialize)]
struct UrlBundle {
    #[serde(default)]
    page: Option<String>,
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(TIMEOUT_SECS))
        .user_agent(USER_AGENT)
        .build()
}

pub fn lookup(query: &str, max_results: usize) -> Result<Vec<Fact>> {
    let agent = agent();
    let cleaned = clean_query(query);
    if cleaned.is_empty() {
        return Ok(Vec::new());
    }
    tracing::info!("wikipedia query (cleaned): {cleaned:?}");

    let mut titles = opensearch(&agent, &cleaned, max_results).unwrap_or_default();
    if titles.is_empty() {
        titles = fulltext_search(&agent, &cleaned, max_results).unwrap_or_default();
    }
    if titles.is_empty() {
        // last resort: try the cleaned query as a direct title
        titles.push(cleaned.clone());
    }

    let mut facts = Vec::new();
    for title in titles.into_iter().take(max_results) {
        match summary(&agent, &title) {
            Ok(Some(fact)) => facts.push(fact),
            Ok(None) => {}
            Err(e) => tracing::warn!("wikipedia summary failed for {title:?}: {e}"),
        }
    }
    Ok(facts)
}

fn fulltext_search(agent: &ureq::Agent, query: &str, limit: usize) -> Result<Vec<String>> {
    let url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&srlimit={}&format=json",
        urlencoding::encode(query),
        limit
    );
    let resp: QuerySearchResponse = agent
        .get(&url)
        .call()
        .context("wikipedia fulltext call")?
        .into_json()
        .context("wikipedia fulltext decode")?;
    Ok(resp.query.search.into_iter().map(|h| h.title).collect())
}

fn opensearch(agent: &ureq::Agent, query: &str, limit: usize) -> Result<Vec<String>> {
    let url = format!(
        "https://en.wikipedia.org/w/api.php?action=opensearch&search={}&limit={}&namespace=0&format=json",
        urlencoding::encode(query),
        limit
    );
    let resp: OpenSearch = agent
        .get(&url)
        .call()
        .context("wikipedia opensearch call")?
        .into_json()
        .context("wikipedia opensearch decode")?;
    Ok(resp.1)
}

fn summary(agent: &ureq::Agent, title: &str) -> Result<Option<Fact>> {
    let url = format!(
        "https://en.wikipedia.org/api/rest_v1/page/summary/{}",
        urlencoding::encode(title)
    );
    let resp = agent.get(&url).call();
    let body = match resp {
        Ok(r) => r,
        Err(ureq::Error::Status(404, _)) => return Ok(None),
        Err(e) => return Err(anyhow::anyhow!(e)),
    };
    let s: Summary = body.into_json().context("wikipedia summary decode")?;
    if s.extract.trim().is_empty() {
        return Ok(None);
    }
    let source_url = s
        .content_urls
        .and_then(|c| c.desktop)
        .and_then(|d| d.page)
        .unwrap_or_else(|| {
            format!(
                "https://en.wikipedia.org/wiki/{}",
                urlencoding::encode(&s.title)
            )
        });
    Ok(Some(Fact {
        title: s.title,
        extract: s.extract,
        source_url,
    }))
}

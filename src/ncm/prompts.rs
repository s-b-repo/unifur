//! Read a local prompts.chat CSV export and render its text templates.

use anyhow::{bail, ensure, Context as _, Result};
use clap::{Args, Subcommand};
use serde::Serialize;
use sha2::{Digest as _, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Args, Debug, Clone)]
pub struct PromptsArgs {
    #[arg(long)]
    pub catalog: PathBuf,
    #[command(subcommand)]
    pub action: PromptAction,
}

#[derive(Subcommand, Debug, Clone)]
pub enum PromptAction {
    /// Search titles and contents.
    List {
        #[arg(long, default_value = "")]
        query: String,
        #[arg(long)]
        limit: Option<usize>,
    },
    /// Resolve variables and render a template.
    Render {
        #[arg(long)]
        template: String,
        #[arg(long = "var", value_name = "NAME=VALUE")]
        variables: Vec<String>,
    },
}

#[derive(Clone, Debug, Serialize)]
struct Variable<'a> {
    name: &'a str,
    required: bool,
}

#[derive(Clone, Debug)]
struct Template {
    id: String,
    title: String,
    text: String,
    kind: String,
    contributor: String,
}

#[derive(Serialize)]
struct Summary<'a> {
    id: &'a str,
    title: &'a str,
    #[serde(rename = "type")]
    kind: &'a str,
    contributor: &'a str,
    variables: Vec<Variable<'a>>,
}

impl Template {
    fn placeholders(&self) -> impl Iterator<Item = (std::ops::Range<usize>, &str, Option<&str>)> {
        self.text.match_indices("${").filter_map(|(start, _)| {
            let tail = &self.text[start + 2..];
            let end = tail.find('}')?;
            let (name, default) = tail[..end]
                .split_once(':')
                .map_or((&tail[..end], None), |(a, b)| (a, Some(b.trim())));
            let name = name.trim_end();
            let mut chars = name.chars();
            let first = chars.next()?;
            ((first.is_ascii_alphabetic() || first == '_')
                && chars
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch.is_ascii_whitespace()))
            .then_some((start..start + 3 + end, name, default))
        })
    }

    fn summary(&self) -> Summary<'_> {
        let mut variables = BTreeMap::new();
        for (_, name, default) in self.placeholders() {
            let required = variables.entry(name).or_insert(false);
            *required |= default.is_none();
        }
        Summary {
            id: &self.id,
            title: &self.title,
            kind: &self.kind,
            contributor: &self.contributor,
            variables: variables
                .into_iter()
                .map(|(name, required)| Variable { name, required })
                .collect(),
        }
    }

    fn render(&self, assignments: &[String]) -> Result<String> {
        let mut values = BTreeMap::new();
        for assignment in assignments {
            let (name, value) = assignment
                .split_once('=')
                .context("template variables need NAME=VALUE")?;
            let name = name.trim();
            ensure!(
                !name.is_empty() && values.insert(name, value).is_none(),
                "template variables must have distinct names"
            );
        }
        let summary = self.summary();
        for key in values.keys() {
            ensure!(
                summary
                    .variables
                    .iter()
                    .any(|variable| variable.name == *key),
                "unknown template variable {key}"
            );
        }
        let mut end = 0;
        let mut rendered = String::new();
        for (range, name, default) in self.placeholders() {
            if range.start < end {
                continue;
            }
            let value = values
                .get(name)
                .copied()
                .or(default)
                .with_context(|| format!("missing template variable {name}"))?;
            rendered.push_str(&self.text[end..range.start]);
            rendered.push_str(value);
            end = range.end;
        }
        rendered.push_str(&self.text[end..]);
        Ok(rendered)
    }
}

struct Catalog {
    digest: String,
    rows: Vec<Template>,
}

impl Catalog {
    fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("read prompt catalog {}", path.display()))?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let text = std::str::from_utf8(&bytes)?.trim_start_matches('\u{feff}');
        let mut records = csv_records(text)?.into_iter();
        let headers = records.next().context("empty prompt catalog")?;
        let index = |name| headers.iter().position(|field| field == name);
        let title = index("act").context("prompt catalog needs an act column")?;
        let text = index("prompt").context("prompt catalog needs a prompt column")?;
        let kind = index("type");
        let contributor = index("contributor");
        let mut seen = BTreeSet::new();
        let mut rows = Vec::new();
        for record in records {
            ensure!(
                record.len() <= headers.len(),
                "too many columns in prompt catalog row"
            );
            let title = record.get(title).map_or("", |value| value.trim());
            let prompt = record.get(text).map_or("", String::as_str);
            ensure!(
                !title.is_empty() && !prompt.trim().is_empty(),
                "prompt catalog row needs a title and text"
            );
            let kind = kind
                .and_then(|i| record.get(i))
                .map(|value| value.trim())
                .filter(|value| !value.is_empty())
                .unwrap_or("TEXT")
                .to_uppercase();
            let identity = format!("{title}\0{kind}\0{prompt}");
            let id: String = format!("{:x}", Sha256::digest(identity))
                .chars()
                .take(16)
                .collect();
            if seen.insert(id.clone()) {
                rows.push(Template {
                    id,
                    title: title.to_string(),
                    text: prompt.to_string(),
                    kind,
                    contributor: contributor
                        .and_then(|i| record.get(i))
                        .map_or("", |value| value.trim())
                        .to_string(),
                });
            }
        }
        Ok(Self { digest, rows })
    }

    fn select(&self, name: &str) -> Result<&Template> {
        if let Some(template) = self.rows.iter().find(|row| row.id == name) {
            return Ok(template);
        }
        let needle = name.to_lowercase();
        let mut matches = self
            .rows
            .iter()
            .filter(|row| row.title.to_lowercase() == needle);
        let template = matches
            .next()
            .with_context(|| format!("unknown prompt template {name:?}"))?;
        ensure!(
            matches.next().is_none(),
            "ambiguous prompt title {name:?}; use its catalog ID"
        );
        Ok(template)
    }
}

fn csv_records(text: &str) -> Result<Vec<Vec<String>>> {
    let mut input = text.chars().peekable();
    let (mut rows, mut row, mut field) = (Vec::new(), Vec::new(), String::new());
    let (mut quoted, mut closed) = (false, false);
    while let Some(ch) = input.next() {
        if quoted {
            if ch == '"' {
                if input.next_if_eq(&'"').is_some() {
                    field.push(ch);
                } else {
                    quoted = false;
                    closed = true;
                }
            } else {
                field.push(ch);
            }
            continue;
        }
        match ch {
            '"' if field.is_empty() && !closed => quoted = true,
            ',' => {
                row.push(std::mem::take(&mut field));
                closed = false;
            }
            '\n' | '\r' => {
                if ch == '\r' && input.peek() == Some(&'\n') {
                    input
                        .next()
                        .context("missing line feed after carriage return")?;
                }
                if !row.is_empty() || !field.is_empty() || closed {
                    row.push(std::mem::take(&mut field));
                    rows.push(std::mem::take(&mut row));
                }
                closed = false;
            }
            '"' => bail!("unexpected quote in prompt catalog CSV"),
            _ if closed => bail!("unexpected text after closing quote in prompt catalog CSV"),
            _ => field.push(ch),
        }
    }
    ensure!(!quoted, "unclosed quoted field in prompt catalog CSV");
    if !row.is_empty() || !field.is_empty() || closed {
        row.push(field);
        rows.push(row);
    }
    Ok(rows)
}

pub(super) fn render_text(path: &Path, name: &str, values: &[String]) -> Result<String> {
    let catalog = Catalog::load(path)?;
    let template = catalog.select(name)?;
    ensure!(
        template.kind == "TEXT",
        "generation requires a TEXT template"
    );
    template.render(values)
}

pub(super) fn run(args: &PromptsArgs) -> Result<String> {
    let catalog = Catalog::load(&args.catalog)?;
    let result = match &args.action {
        PromptAction::List { query, limit } => {
            ensure!(*limit != Some(0), "catalog limit must be positive");
            let query = query.to_lowercase();
            let templates: Vec<_> = catalog
                .rows
                .iter()
                .filter(|row| {
                    row.title.to_lowercase().contains(&query)
                        || row.text.to_lowercase().contains(&query)
                })
                .take(limit.unwrap_or(usize::MAX))
                .map(Template::summary)
                .collect();
            serde_json::json!({"catalog_sha256": catalog.digest, "templates": templates})
        }
        PromptAction::Render {
            template,
            variables,
        } => {
            let template = catalog.select(template)?;
            serde_json::json!({"catalog_sha256": catalog.digest, "template": template.summary(), "prompt": template.render(variables)?})
        }
    };
    Ok(serde_json::to_string_pretty(&result)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_and_template_support_multiline_text_quotes_and_defaults() -> Result<()> {
        let rows = csv_records("act,prompt,type\r\n\"Explain\",\"Explain ${Topic Name} in ${length: one paragraph}.\nSay \"\"hello\"\".\",TEXT\r\n")?;
        let row = rows.get(1).context("no prompt record")?;
        let template = Template {
            id: "example".into(),
            title: row[0].clone(),
            text: row[1].clone(),
            kind: row[2].clone(),
            contributor: String::new(),
        };
        assert_eq!(
            template.render(&["Topic Name=rainbows".into()])?,
            "Explain rainbows in one paragraph.\nSay \"hello\"."
        );
        assert!(template.render(&[]).is_err());
        assert!(template
            .render(&["Topic Name=rainbows".into(), "unused=1".into()])
            .is_err());
        assert!(csv_records("act,prompt\nTitle,\"unclosed").is_err());
        Ok(())
    }
}

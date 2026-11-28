//! The NINA web dashboard: `dblocks nina serve` (PLAN-NINA.md §8).
//!
//! A localhost HTTP/1.1 server, std-only (a hand-rolled parser on
//! [`TcpListener`]; no new dependencies), that shows what the model is doing
//! while training — and shows it straight from the tamper-evident history:
//!
//! - `/` — the registry read model (`registry.json`) as a table, plus the
//!   chain state of every log under `<root>/logs/`, **re-verified per
//!   request**, so an after-the-fact edit renders red instead of passing
//!   silently;
//! - `/live` — the tail of every chained JSONL log (queue, registry, chat);
//! - `/thinking?prompt=…` — the vecread thought trace ([`crate::vecread`]) of
//!   the newest student checkpoint, with its `APPROXIMATION` header intact;
//!   without a checkpoint the page says so loudly instead of faking a trace;
//! - `POST /chat` — one chat turn: the prompt is routed through the same
//!   [`crate::nina::route_prompt`] the MCP server uses, the student's greedy
//!   seeded answer is generated when a checkpoint exists (and "pending" is
//!   said out loud when none does), and the turn is appended to
//!   `<root>/logs/chat.jsonl` as a chained record;
//! - `/data` — the corpus manifests (`<root>/*/dataset/manifest.json`) found
//!   under the root.
//!
//! # Honesty rules
//!
//! Every page header carries the chain-verification state of the log it reads:
//! `chain ok · lines=N · head=…` or `TAMPERED: line k: …`. A missing root,
//! registry or log renders an explicit empty state, never a panic. A malformed
//! request gets a `400` and its connection closes; the server keeps serving.
//! Nothing here unwraps a client request.

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::nina::{ChainedLog, NinaPaths, RegistryFile};
use crate::tokenizer::{ByteTokenizer, Special};

/// The inference backend the thinking and chat pages run the student on.
type Eval = burn::backend::NdArray<f32>;

/// Longest accepted request line; longer gets a `400`, not a bigger buffer.
const MAX_REQUEST_LINE: usize = 8192;
/// Longest accepted single header line.
const MAX_HEADER_LINE: usize = 4096;
/// Total header bytes accepted per request.
const MAX_HEADER_BYTES: usize = 16384;
const MAX_CHAT_BODY: usize = 8192;
/// How long a connection may stall before its thread lets go of it.
const IO_TIMEOUT: Duration = Duration::from_secs(10);
/// Default number of tail lines `/live` shows per log.
const DEFAULT_TAIL: usize = 20;
/// The most tail lines a `?n=` query may ask for.
const MAX_TAIL: usize = 200;
/// `/live` and history views read at most this much of a log's tail.
const TAIL_READ_CAP: u64 = 256 * 1024;
/// Greedy generation cap for a chat answer (bounded so a turn stays cheap).
const GENERATE_MAX_NEW: usize = 48;
/// The depth sweep the thinking page asks the lens for (same as the CLI's).
const THINK_DEPTHS: [usize; 4] = [1, 2, 4, 8];

// ---------------------------------------------------------------------------
// The server
// ---------------------------------------------------------------------------

/// Everything a request handler needs, shared across connection threads.
struct GuiState {
    root: PathBuf,
    csrf_token: String,
    /// Serializes chat-log appends. Each connection runs on its own thread,
    /// and `ChainedLog::append` is open-head-then-append: two concurrent turns
    /// would both chain onto the same head with the same `seq`, forking the
    /// log so it never verifies again.
    chat_lock: std::sync::Mutex<()>,
    /// `--modules`: chat turns are answered by base + the selected expert of
    /// this store instead of the approved checkpoint.
    modules: Option<GuiModules>,
}

/// The module store the chat page serves from, and how it selects experts.
struct GuiModules {
    serving: crate::routing_experts::ModuleServing,
    choice: crate::routing_experts::DomainChoice,
    threshold: f64,
}

impl GuiState {
    fn paths(&self) -> NinaPaths {
        NinaPaths::new(self.root.clone())
    }

    /// `<root>/logs` — where every chained JSONL lives.
    fn logs_dir(&self) -> PathBuf {
        self.root.join("logs")
    }

    /// `<root>/logs/chat.jsonl` — the chat history, itself a chained log.
    fn chat_log(&self) -> PathBuf {
        self.logs_dir().join("chat.jsonl")
    }
}

/// The bound dashboard server. [`GuiServer::bind`] reserves the port (pass 0
/// for an ephemeral one, then read [`GuiServer::local_addr`]);
/// [`GuiServer::serve`] runs the accept loop and never returns on its own.
pub struct GuiServer {
    listener: TcpListener,
    state: Arc<GuiState>,
}

impl GuiServer {
    /// Bind the dashboard on loopback. Localhost only: this is an operator's
    /// window onto one machine's training run, not a service.
    pub fn bind(root: impl Into<PathBuf>, port: u16) -> Result<Self> {
        let root = root.into();
        let listener = TcpListener::bind(("127.0.0.1", port))
            .with_context(|| format!("bind the nina dashboard on 127.0.0.1:{port}"))?;
        Ok(Self {
            listener,
            state: Arc::new(GuiState {
                root,
                csrf_token: format!("{:032x}", rand::random::<u128>()),
                chat_lock: std::sync::Mutex::new(()),
                modules: None,
            }),
        })
    }

    /// Answer chat turns from a layered expert-module store: base + the
    /// expert `domain` selects (`box/key[,...]` or `auto`), minimal layout.
    /// The store is opened and its manifest checked here, before serving.
    pub fn with_modules(mut self, store: &Path, domain: &str, threshold: f64) -> Result<Self> {
        let serving = crate::routing_experts::ModuleServing::open(store)?;
        let choice = crate::routing_experts::DomainChoice::parse(domain)?;
        ensure!(
            threshold.is_finite() && (0.0..=1.0).contains(&threshold),
            "the routing threshold must be in [0, 1], got {threshold}"
        );
        let state = Arc::get_mut(&mut self.state)
            .context("the dashboard state is already shared; configure it before serving")?;
        state.modules = Some(GuiModules {
            serving,
            choice,
            threshold,
        });
        Ok(self)
    }

    /// The address the socket actually bound (the reason `--port 0` is
    /// testable: the kernel picks the port and this reports it).
    pub fn local_addr(&self) -> Result<SocketAddr> {
        self.listener
            .local_addr()
            .context("read the dashboard's bound address")
    }

    /// Serve forever: one thread per accepted connection, so a stalled client
    /// never blocks the dashboard. Connection handlers catch their own
    /// errors; a panic-free handler plus an accept loop that propagates only
    /// listener-level failures is what keeps the server up after a malformed
    /// request.
    pub fn serve(self) -> Result<()> {
        loop {
            let (stream, _peer) = self
                .listener
                .accept()
                .context("accept a dashboard connection")?;
            let state = Arc::clone(&self.state);
            // The JoinHandle is deliberately dropped: the handler owns the
            // connection for its whole life and reports its own failures on
            // the wire; nobody would join it.
            drop(std::thread::spawn(move || handle_connection(state, stream)));
        }
    }
}

/// Serve one connection, then close it (`Connection: close` — the parser is
/// strict and tiny, and keep-alive is not worth a state machine at this
/// scale).
fn handle_connection(state: Arc<GuiState>, stream: TcpStream) {
    if let Err(err) = try_handle(&state, &stream) {
        // Best effort: the client deserves to hear why, but a dead socket
        // must not take the server with it.
        drop(write_response(
            &stream,
            500,
            &format!("internal error: {}\n", esc(&format!("{err:#}"))),
        ));
    }
}

fn try_handle(state: &GuiState, stream: &TcpStream) -> Result<()> {
    stream
        .set_read_timeout(Some(IO_TIMEOUT))
        .context("set the read timeout")?;
    stream
        .set_write_timeout(Some(IO_TIMEOUT))
        .context("set the write timeout")?;
    let mut reader = BufReader::new(stream);
    let Some(line) = read_line_limited(&mut reader, MAX_REQUEST_LINE)? else {
        return Ok(()); // connected and hung up without a word: nothing to answer
    };
    let request = match parse_request_line(&line) {
        Ok(request) => request,
        Err(err) => {
            return write_response(
                stream,
                400,
                &format!("bad request: {}\n", esc(&format!("{err:#}"))),
            )
        }
    };
    let headers = match read_headers(&mut reader) {
        Ok(headers) => headers,
        Err(err) => {
            return write_response(
                stream,
                400,
                &format!("bad request: {}\n", esc(&format!("{err:#}"))),
            )
        }
    };
    let addr = stream.local_addr().context("read the dashboard address")?;
    let Some(host) = headers.get("host").map(|host| host.to_ascii_lowercase()) else {
        return write_response(stream, 400, "bad request: Host is required\n");
    };
    let local_name = format!("localhost:{}", addr.port());
    if host != addr.to_string()
        && host != local_name
        && !(addr.port() == 80 && matches!(host.as_str(), "localhost" | "127.0.0.1"))
    {
        return write_response(
            stream,
            403,
            "the dashboard accepts its loopback host only\n",
        );
    }
    match (request.method.as_str(), request.target.as_str()) {
        ("GET", target) => {
            let (status, body) = route(state, target)?;
            write_response(stream, status, &body)
        }
        ("POST", "/chat") => {
            let origin = format!("http://{host}");
            if headers.get("origin") != Some(&origin) {
                return write_response(
                    stream,
                    403,
                    "chat submissions require the dashboard origin\n",
                );
            }
            if headers.contains_key("transfer-encoding")
                || headers.get("content-type").map(String::as_str)
                    != Some("application/x-www-form-urlencoded")
            {
                return write_response(stream, 400, "expected a URL-encoded form body\n");
            }
            let Some(length) = headers
                .get("content-length")
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|length| *length <= MAX_CHAT_BODY)
            else {
                return write_response(stream, 400, "missing or invalid chat body length\n");
            };
            let mut body = vec![0; length];
            reader.read_exact(&mut body).context("read chat form")?;
            let Ok(body) = std::str::from_utf8(&body) else {
                return write_response(stream, 400, "chat form must be UTF-8\n");
            };
            let params = parse_query(body);
            if query_param(&params, "csrf") != Some(state.csrf_token.as_str()) {
                return write_response(stream, 403, "invalid chat form token\n");
            }
            write_response(
                stream,
                200,
                &page_chat(state, query_param(&params, "prompt")),
            )
        }
        _ => write_response(stream, 405, "method not allowed\n"),
    }
}

// ---------------------------------------------------------------------------
// The strict, tiny HTTP parser
// ---------------------------------------------------------------------------

/// Method and target of one request.
struct Request {
    method: String,
    /// Path plus query, exactly as sent (`/chat?prompt=…`).
    target: String,
}

/// Read one CRLF-terminated line, refusing anything over `limit` bytes. EOF
/// before any byte is `None` (a client that connected and left); EOF or a
/// buffer-full mid-line is an error, because a truncated request is a
/// malformed one.
fn read_line_limited<R: BufRead>(reader: &mut R, limit: usize) -> Result<Option<String>> {
    let mut buf = Vec::new();
    let cap = u64::try_from(limit + 1).context("the line limit fits a u64")?;
    let read = reader
        .by_ref()
        .take(cap)
        .read_until(b'\n', &mut buf)
        .context("read a request line")?;
    if read == 0 {
        return Ok(None);
    }
    ensure!(
        buf.len() <= limit && buf.last() == Some(&b'\n'),
        "the request line exceeds {limit} bytes or is unterminated"
    );
    // The terminating \n was just checked; a preceding \r goes with it.
    buf.truncate(buf.len() - 1);
    if buf.last() == Some(&b'\r') {
        buf.truncate(buf.len() - 1);
    }
    let text = String::from_utf8(buf).context("the request line is not UTF-8")?;
    Ok(Some(text))
}

/// Parse `METHOD SP target SP version` — exactly three space-separated,
/// non-empty parts (a doubled space is a malformed request, not a wide one),
/// an uppercase method, an absolute path, HTTP/1.0 or 1.1.
fn parse_request_line(line: &str) -> Result<Request> {
    let parts: Vec<&str> = line.split(' ').collect();
    let [method, target, version] = parts.as_slice() else {
        anyhow::bail!(
            "the request line must be 'METHOD /path HTTP/1.x' (three space-separated parts); \
             received '{line}'"
        );
    };
    ensure!(
        !method.is_empty() && method.chars().all(|c| c.is_ascii_uppercase()),
        "the method '{method}' is not an uppercase token"
    );
    ensure!(
        target.starts_with('/'),
        "the request target '{target}' is not an absolute path"
    );
    ensure!(
        *version == "HTTP/1.0" || *version == "HTTP/1.1",
        "unsupported HTTP version '{version}' (the dashboard speaks HTTP/1.0 and 1.1)"
    );
    Ok(Request {
        method: (*method).to_string(),
        target: (*target).to_string(),
    })
}

/// Read bounded request headers. Reject duplicate fields used for routing or
/// body framing so each has one unambiguous value.
fn read_headers<R: BufRead>(reader: &mut R) -> Result<HashMap<String, String>> {
    let mut total = 0usize;
    let mut headers = HashMap::new();
    loop {
        let line = read_line_limited(reader, MAX_HEADER_LINE)?
            .ok_or_else(|| anyhow::anyhow!("the connection closed mid-headers"))?;
        ensure!(!line.contains('\0'), "a header line carries a NUL byte");
        total += line.len();
        ensure!(
            total <= MAX_HEADER_BYTES,
            "the headers exceed {MAX_HEADER_BYTES} bytes in total"
        );
        if line.is_empty() {
            return Ok(headers);
        }
        let (key, value) = line
            .split_once(':')
            .context("header has no field separator")?;
        let key = key.to_ascii_lowercase();
        if matches!(
            key.as_str(),
            "host" | "origin" | "content-type" | "content-length" | "transfer-encoding"
        ) {
            ensure!(!headers.contains_key(&key), "duplicate {key} header");
            headers.insert(key, value.trim().to_owned());
        }
    }
}

fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Internal Server Error",
    }
}

fn write_response(stream: &TcpStream, status: u16, body: &str) -> Result<()> {
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        status,
        status_text(status),
        body.len()
    );
    let mut writer = stream;
    writer
        .write_all(head.as_bytes())
        .and_then(|()| writer.write_all(body.as_bytes()))
        .and_then(|()| writer.flush())
        .with_context(|| format!("write the {status} response"))
}

// ---------------------------------------------------------------------------
// Query strings
// ---------------------------------------------------------------------------

/// Decode one query component: `+` is a space, `%XX` a byte, a malformed `%`
/// stays literal (a dashboard query is not an attack surface worth 400ing).
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes.get(i) {
            Some(b'+') => out.push(b' '),
            Some(b'%') => {
                let hex = i + 1;
                let digit = |k: usize| {
                    bytes
                        .get(k)
                        .and_then(|b| char::from(*b).to_digit(16))
                        .and_then(|d| u8::try_from(d).ok())
                };
                match (digit(hex), digit(hex + 1)) {
                    (Some(hi), Some(lo)) => {
                        out.push(hi * 16 + lo);
                        i += 2;
                    }
                    _ => out.push(b'%'),
                }
            }
            Some(b) => out.push(*b),
            None => {}
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Parse `a=1&b=two` into decoded pairs. Empty segments are skipped.
fn parse_query(query: &str) -> Vec<(String, String)> {
    query
        .split('&')
        .filter(|part| !part.is_empty())
        .map(|part| match part.split_once('=') {
            Some((key, value)) => (percent_decode(key), percent_decode(value)),
            None => (percent_decode(part), String::new()),
        })
        .collect()
}

/// The first value of a query parameter, when present and non-blank.
fn query_param<'a>(params: &'a [(String, String)], key: &str) -> Option<&'a str> {
    params
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
        .filter(|v| !v.trim().is_empty())
}

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

fn route(state: &GuiState, target: &str) -> Result<(u16, String)> {
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let params = parse_query(query);
    match path {
        "/" => Ok((200, page_overview(state))),
        "/live" => Ok((200, page_live(state, &params))),
        "/thinking" => Ok((200, page_thinking(state, &params))),
        "/chat" => Ok((200, page_chat(state, None))),
        "/data" => Ok((200, page_data(state))),
        _ => Ok((404, page_not_found(path))),
    }
}

// ---------------------------------------------------------------------------
// HTML scaffolding
// ---------------------------------------------------------------------------

/// Escape text that came from a log, a client or a model before it goes
/// anywhere near markup.
fn esc(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
    out
}

/// The page frame every route renders through: nav, then the chain-status
/// line (the "saved in a way AI can't edit" surface), then the body.
fn page(title: &str, badge: &str, head_extra: &str, body: &str) -> String {
    format!(
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\
         <title>nina · {title}</title>{head_extra}<style>{CSS}</style></head><body>\
         <header><h1>nina <small>from cybersec.org.za</small></h1><nav>\
         <a href=\"/\">overview</a> · <a href=\"/live\">live</a> · \
         <a href=\"/thinking\">thinking</a> · <a href=\"/chat\">chat</a> · \
         <a href=\"/data\">data</a></nav>\
         <div class=\"chain\">{badge}</div></header>\
         <main>{body}</main></body></html>\n",
        title = esc(title),
    )
}

const CSS: &str = "body{font-family:ui-monospace,Menlo,Consolas,monospace;margin:2em;\
    max-width:1100px;color:#1a1a1a}h1{margin:0}h1 small{font-weight:normal;color:#666}\
    nav{margin:.4em 0}.chain{margin:.6em 0;padding:.4em .6em;border:1px solid #ccc}\
    .chain-ok{color:#146c2e;font-weight:bold}.chain-bad{color:#b00020;font-weight:bold}\
    .chain-none{color:#666}.error,.empty{border:1px solid #b00020;color:#b00020;\
    padding:.6em .8em;margin:.8em 0;font-weight:bold}\
    .empty{color:#555;border-color:#999}\
    table{border-collapse:collapse;margin:.8em 0}\
    td,th{border:1px solid #bbb;padding:.25em .7em;text-align:left}\
    th{background:#eee}pre{background:#f5f5f5;border:1px solid #ddd;padding:.8em;\
    overflow-x:auto}input[name=prompt]{width:36em;font-family:inherit}\
    .turn{border-top:2px solid #999;margin-top:1.2em;padding-top:.6em}\
    .meta{color:#666;font-size:.9em}";

/// The chain-verification line for one log, re-derived at request time: this
/// is the check that makes an edited history *show* red.
fn chain_badge(path: &Path) -> String {
    if !path.exists() {
        return format!(
            "<span class=\"chain-none\">no log yet: <code>{}</code></span>",
            esc(&path.display().to_string())
        );
    }
    match ChainedLog::verify(path) {
        Ok(report) => {
            let head: String = report.head_hash.chars().take(12).collect();
            format!(
                "<span class=\"chain-ok\">chain ok · lines={} · head={}…</span> \
                 <code>{}</code>",
                report.lines,
                esc(&head),
                esc(&path.display().to_string())
            )
        }
        // Escaped: the verifier's message quotes `prev` / `hash` values read
        // straight out of the (by definition untrusted) tampered file.
        Err(err) => format!(
            "<span class=\"chain-bad\">TAMPERED: {}</span> <code>{}</code>",
            esc(&format!("{err}")),
            esc(&path.display().to_string())
        ),
    }
}

/// The last `n` lines of a file, reading at most [`TAIL_READ_CAP`] bytes of
/// its tail so a big log cannot make the dashboard slow.
fn tail_lines(path: &Path, n: usize) -> Result<Vec<String>> {
    use std::io::{Seek, SeekFrom};
    // Seek, don't slurp: reading the whole file and skipping its head (what
    // this used to do) cost the full log size per request, which is exactly
    // what the cap promises not to.
    let mut file = std::fs::File::open(path).with_context(|| format!("read {}", path.display()))?;
    let len = file
        .metadata()
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    let cut = len.saturating_sub(TAIL_READ_CAP);
    // One byte before the cut is read too, to tell whether the cut already
    // falls on a line start (then no line is dropped).
    let read_from = cut.saturating_sub(1);
    file.seek(SeekFrom::Start(read_from))
        .with_context(|| format!("seek {}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(len - read_from)
        .read_to_end(&mut bytes)
        .with_context(|| format!("read {}", path.display()))?;
    let start = if cut == 0 {
        0
    } else if bytes.first() == Some(&b'\n') {
        1
    } else {
        // Start after the next newline so the first shown line is whole.
        bytes.iter().position(|b| *b == b'\n').map_or(1, |p| p + 1)
    };
    let text = String::from_utf8_lossy(bytes.get(start..).unwrap_or(&[]));
    let lines: Vec<&str> = text.lines().collect();
    let skip = lines.len().saturating_sub(n);
    Ok(lines.iter().skip(skip).map(|s| (*s).to_string()).collect())
}

fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64; // audit-allow: display-only; sub-unit rounding is fine
    let mut unit = 0usize;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    let name = UNITS.get(unit).copied().unwrap_or("TiB");
    if unit == 0 {
        format!("{bytes} {name}")
    } else {
        format!("{value:.1} {name}")
    }
}

fn opt_f64(value: Option<f64>) -> String {
    value.map_or("—".to_string(), |v| format!("{v:.4}"))
}

// ---------------------------------------------------------------------------
// / — overview: the model map + the chain states
// ---------------------------------------------------------------------------

fn page_overview(state: &GuiState) -> String {
    let paths = state.paths();
    let badge = chain_badge(&paths.registry_log());
    let mut body = String::from("<h2>model registry</h2>");
    let registry_path = paths.registry_json();
    if !registry_path.exists() {
        body.push_str(&format!(
            "<div class=\"empty\">no registry at <code>{}</code> yet — register a model with \
             `dblocks nina mcp-serve` (tool `nina.register`) and it appears here.</div>",
            esc(&registry_path.display().to_string())
        ));
    } else {
        match RegistryFile::load(&registry_path) {
            Ok(file) if file.models.is_empty() => body.push_str(
                "<div class=\"empty\">the registry exists but holds no models yet.</div>",
            ),
            Ok(file) => {
                body.push_str(
                    "<table><tr><th>name</th><th>field</th><th>status</th>\
                    <th>accuracy</th><th>router top-1</th><th>eval date</th><th>bytes</th>\
                    <th>box</th><th>checkpoint</th></tr>",
                );
                for m in &file.models {
                    let hash: String = m.checkpoint_hash.chars().take(12).collect();
                    body.push_str(&format!(
                        "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td>\
                         <td>{}</td><td>{}</td><td>{}</td></tr>",
                        esc(&m.name),
                        esc(&m.field),
                        m.status.as_str(),
                        opt_f64(m.eval.accuracy),
                        opt_f64(m.eval.router_top1),
                        esc(if m.eval.date.is_empty() {
                            "—"
                        } else {
                            &m.eval.date
                        }),
                        human_bytes(m.bytes),
                        esc(if m.box_id.is_empty() {
                            "—"
                        } else {
                            &m.box_id
                        }),
                        esc(if hash.is_empty() { "—" } else { &hash }),
                    ));
                }
                body.push_str("</table>");
            }
            Err(err) => body.push_str(&format!(
                "<div class=\"error\">the registry at <code>{}</code> is unreadable: {}</div>",
                esc(&registry_path.display().to_string()),
                esc(&format!("{err:#}"))
            )),
        }
    }
    body.push_str("<h2>chained logs</h2>");
    body.push_str(&logs_section(state));
    body.push_str(
        "<p class=\"meta\">the registry above is derived state; the truth is the chained log, \
         re-verified on every request. An edited line turns the badge red and names the line.</p>",
    );
    page("overview", &badge, "", &body)
}

/// Every `*.jsonl` under `<root>/logs/`, with its chain state.
fn logs_section(state: &GuiState) -> String {
    let dir = state.logs_dir();
    if !dir.is_dir() {
        return format!(
            "<div class=\"empty\">no logs directory at <code>{}</code> yet — the first registered \
             model, queued job or chat turn creates it.</div>",
            esc(&dir.display().to_string())
        );
    }
    let mut names: Vec<PathBuf> = Vec::new();
    match std::fs::read_dir(&dir) {
        Ok(entries) => {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().is_some_and(|e| e == "jsonl") {
                    names.push(path);
                }
            }
        }
        Err(err) => {
            return format!(
                "<div class=\"error\">cannot list <code>{}</code>: {}</div>",
                esc(&dir.display().to_string()),
                esc(&err.to_string())
            )
        }
    }
    names.sort();
    if names.is_empty() {
        return "<div class=\"empty\">the logs directory holds no chained logs yet.</div>"
            .to_string();
    }
    let mut out = String::new();
    for path in &names {
        out.push_str(&format!("<div>{}</div>", chain_badge(path)));
    }
    out
}

// ---------------------------------------------------------------------------
// /live — the tails of the chained logs
// ---------------------------------------------------------------------------

fn page_live(state: &GuiState, params: &[(String, String)]) -> String {
    let n = query_param(params, "n")
        .and_then(|v| v.parse::<usize>().ok())
        .map_or(DEFAULT_TAIL, |v| v.clamp(1, MAX_TAIL));
    let dir = state.logs_dir();
    let badge = "<span class=\"chain-none\">each log below is re-verified on this request</span>";
    let mut body = format!("<h2>live tails (last {n} records per log, refreshes every 5s)</h2>");
    let mut names: Vec<PathBuf> = Vec::new();
    if dir.is_dir() {
        match std::fs::read_dir(&dir) {
            Ok(entries) => {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().is_some_and(|e| e == "jsonl") {
                        names.push(path);
                    }
                }
            }
            // An unreadable logs dir is not an empty one: say so, ahead of
            // the empty state below.
            Err(err) => body.push_str(&format!(
                "<div class=\"error\">cannot list <code>{}</code>: {}</div>",
                esc(&dir.display().to_string()),
                esc(&err.to_string())
            )),
        }
        names.sort();
    }
    if names.is_empty() {
        body.push_str(&format!(
            "<div class=\"empty\">no chained logs under <code>{}</code> yet — training queue, \
             registry and chat records appear here as they are appended.</div>",
            esc(&dir.display().to_string())
        ));
    }
    for path in &names {
        let name = path.file_name().map_or_else(
            || path.display().to_string(),
            |s| s.to_string_lossy().into_owned(),
        );
        body.push_str(&format!("<h3>{}</h3>{}", esc(&name), chain_badge(path)));
        match tail_lines(path, n) {
            Ok(lines) if lines.is_empty() => {
                body.push_str("<div class=\"empty\">the log is empty.</div>")
            }
            Ok(lines) => {
                body.push_str("<pre>");
                for line in &lines {
                    body.push_str(&esc(line));
                    body.push('\n');
                }
                body.push_str("</pre>");
            }
            Err(err) => body.push_str(&format!(
                "<div class=\"error\">{}</div>",
                esc(&format!("{err:#}"))
            )),
        }
    }
    page(
        "live",
        badge,
        "<meta http-equiv=\"refresh\" content=\"5\">",
        &body,
    )
}

// ---------------------------------------------------------------------------
// The student, when there is one
// ---------------------------------------------------------------------------

/// A loaded student plus the facts the pages need about it.
struct LoadedStudent {
    model: crate::student::GeometricStudent<Eval>,
    path: PathBuf,
    context: usize,
}

/// Use the same approved weights as native chat.
fn load_student(paths: &NinaPaths) -> Result<Option<LoadedStudent>> {
    let device: <Eval as burn::tensor::backend::BackendTypes>::Device = Default::default();
    <Eval as burn::tensor::backend::Backend>::seed(&device, 0);
    Ok(
        crate::nina::load_approved_student::<Eval>(paths, None, &device)?.map(|loaded| {
            LoadedStudent {
                model: loaded.model,
                path: loaded.path,
                context: loaded.config.context,
            }
        }),
    )
}

/// Encode a prompt for the student, truncating to the last `context` tokens
/// (rotary positions make length unbounded; the cap keeps a turn cheap). The
/// second return says the truncation happened, so the page can admit it.
fn encode_window(loaded: &LoadedStudent, prompt: &str) -> (Vec<u16>, bool) {
    let mut ids = ByteTokenizer::new().encode_document(prompt);
    let truncated = ids.len() > loaded.context;
    if truncated {
        let keep = ids.split_off(ids.len() - loaded.context);
        ids = keep;
    }
    (ids, truncated)
}

/// `encode_document` closes the text with `<eos>`. A generation prompt must
/// not: conditioned on "the document ended", the student's next token is not
/// a continuation (the CLI's serve-time `encode_prompt` omits it for the same
/// reason).
fn strip_closing_eos(ids: &mut Vec<u16>) {
    if ids.last() == Some(&Special::Eos.id()) {
        ids.pop();
    }
}

fn token_tensor(ids: &[u16]) -> Result<burn::tensor::Tensor<Eval, 2, burn::tensor::Int>> {
    use burn::tensor::{Int, Tensor};
    let device: <Eval as burn::tensor::backend::BackendTypes>::Device = Default::default();
    let raw: Vec<i64> = ids.iter().map(|t| i64::from(*t)).collect();
    let n = raw.len();
    Ok(Tensor::<Eval, 1, Int>::from_ints(raw.as_slice(), &device).reshape([1, n]))
}

/// Plain greedy, seeded generation: `≤ GENERATE_MAX_NEW` tokens, stopping at
/// `<eos>`. This is the cheapest honest answer the student can give — no
/// sampler, no temperature, and the page labels it as exactly that.
fn generate_greedy(loaded: &LoadedStudent, prompt: &str, paths: &NinaPaths) -> Result<String> {
    let (mut ids, _) = encode_window(loaded, prompt);
    strip_closing_eos(&mut ids);
    let prompt_len = ids.len();
    for _ in 0..GENERATE_MAX_NEW {
        crate::nina::control::check_running(paths)?;
        let window_start = ids.len().saturating_sub(loaded.context);
        let window: Vec<u16> = ids.iter().skip(window_start).copied().collect();
        let out = loaded.model.forward(token_tensor(&window)?)?;
        let [_, n, vocab] = out.logits.dims();
        let last = out
            .logits
            .slice([0..1, (n - 1)..n, 0..vocab])
            .reshape([vocab]);
        let data = last.argmax(0).into_data();
        let raw = data
            .convert::<i64>()
            .iter::<i64>()
            .next()
            .ok_or_else(|| anyhow::anyhow!("greedy decode: the argmax row was empty"))?;
        let id = u16::try_from(raw).map_err(|_| {
            anyhow::anyhow!("greedy decode: token id {raw} is outside the byte vocabulary")
        })?;
        if id == Special::Eos.id() {
            break;
        }
        ids.push(id);
    }
    let new_ids: Vec<u16> = ids.iter().skip(prompt_len).copied().collect();
    Ok(ByteTokenizer::new().decode_lossy(&new_ids))
}

// ---------------------------------------------------------------------------
// /thinking — the vecread thought trace
// ---------------------------------------------------------------------------

fn page_thinking(state: &GuiState, params: &[(String, String)]) -> String {
    let paths = state.paths();
    let badge = format!(
        "<span class=\"chain-none\">loads an approved specialist recorded in <code>{}</code></span>",
        esc(&paths.registry_json().display().to_string())
    );
    let mut body = String::from(
        "<h2>what the model is thinking</h2>\
         <form action=\"/thinking\" method=\"get\">\
         <input name=\"prompt\" placeholder=\"a prompt to read the trace of\">\
         <button>think</button></form>",
    );
    if let Some(prompt) = query_param(params, "prompt") {
        match think_inner(state, prompt) {
            Ok(html) => body.push_str(&html),
            Err(err) => body.push_str(&format!(
                "<div class=\"error\">the thought trace failed: {}</div>",
                esc(&format!("{err:#}"))
            )),
        }
    }
    page("thinking", &badge, "", &body)
}

fn think_inner(state: &GuiState, prompt: &str) -> Result<String> {
    let paths = state.paths();
    let Some(loaded) = load_student(&paths)? else {
        return Ok(format!(
            "<div class=\"empty\">no student checkpoint under <code>{}</code> — the thinking \
             view needs a trained student (`dblocks student train` writes one there). Nothing \
             is rendered in its place: an invented trace would be a lie with styling.</div>",
            esc(&paths.student_dir().display().to_string())
        ));
    };
    let (ids, truncated) = encode_window(&loaded, prompt);
    let trace = crate::vecread::VecReader::default().read_student_thinking(
        &loaded.model,
        token_tensor(&ids)?,
        &THINK_DEPTHS,
    )?;
    let mut out = format!(
        "<p class=\"meta\">checkpoint: <code>{}</code> · prompt: <code>{}</code>{}</p>",
        esc(&loaded.path.display().to_string()),
        esc(prompt),
        if truncated {
            " · prompt truncated to the student's context window"
        } else {
            ""
        },
    );
    out.push_str(&format!("<pre>{}</pre>", esc(&trace.render())));
    Ok(out)
}

// ---------------------------------------------------------------------------
// /chat — routed, answered, and logged into the chain
// ---------------------------------------------------------------------------

fn page_chat(state: &GuiState, prompt: Option<&str>) -> String {
    let chat_log = state.chat_log();
    let badge = chain_badge(&chat_log);
    let mut body = format!(
        "<h2>chat</h2>\
         <form action=\"/chat\" method=\"post\">\
         <input type=\"hidden\" name=\"csrf\" value=\"{}\">\
         <input name=\"prompt\" placeholder=\"ask nina…\"><button>send</button></form>",
        esc(&state.csrf_token),
    );
    if let Some(prompt) = prompt {
        body.push_str(&chat_turn(state, prompt));
    }
    body.push_str(&chat_history(&chat_log, 10));
    page("chat", &badge, "", &body)
}

/// One chat turn. Failures render as loud red boxes *inside* the page — a
/// dashboard that 500s on a bad turn hides exactly what it exists to show.
fn chat_turn(state: &GuiState, prompt: &str) -> String {
    match chat_turn_inner(state, prompt) {
        Ok(html) => html,
        Err(err) => format!(
            "<div class=\"turn\"><div class=\"error\">the chat turn failed before it could be \
             logged: {}</div></div>",
            esc(&format!("{err:#}"))
        ),
    }
}

fn chat_turn_inner(state: &GuiState, prompt: &str) -> Result<String> {
    let paths = state.paths();
    let (fields, registry_note) = match RegistryFile::load(&paths.registry_json()) {
        Ok(file) => (file.fields(), None),
        Err(err) => (
            Vec::new(),
            Some(format!(
                "the registry is unreadable ({err:#}); the field list is empty"
            )),
        ),
    };
    crate::nina::control::check_running(&paths)?;
    let routed = crate::nina::route_prompt(prompt, None, &fields)?;
    let mut served_by: Option<crate::routing_experts::ServedBy> = None;
    let loaded = match &state.modules {
        Some(modules) => {
            let selection =
                modules
                    .serving
                    .select(&modules.choice, prompt, &[], modules.threshold)?;
            served_by = Some(modules.serving.served_by(&selection)?);
            let device: <Eval as burn::tensor::backend::BackendTypes>::Device = Default::default();
            <Eval as burn::tensor::backend::Backend>::seed(&device, 0);
            let (model, config) = modules.serving.compose::<Eval>(&selection, &device)?;
            Some(LoadedStudent {
                model,
                path: modules.serving.root().to_path_buf(),
                context: config.context,
            })
        }
        None => load_student(&paths)?,
    };
    let (answer, generation_note) = match loaded {
        Some(loaded) => (
            Some(generate_greedy(&loaded, prompt, &paths)?),
            format!(
                "greedy, seeded, at most {GENERATE_MAX_NEW} new tokens, checkpoint {}",
                loaded.path.display()
            ),
        ),
        None => (
            None,
            "pending: approve a specialist checkpoint for serving".to_string(),
        ),
    };
    crate::nina::control::check_running(&paths)?;

    // The turn is history: append it to the chained chat log *before*
    // rendering, so what the page shows and what the chain holds cannot drift.
    // Open + append happen under the lock so concurrent turns chain in order.
    let (log, record) = {
        let _guard = state
            .chat_lock
            .lock()
            .map_err(|_| anyhow::anyhow!("the chat-log lock is poisoned by a failed turn"))?;
        let mut log = ChainedLog::open(state.chat_log())?;
        let record = log.append(&json!({
            "event": "chat",
            "prompt_bytes": prompt.len(),
            "router": routed.get("router").cloned().unwrap_or(Value::Null),
            "top": routed.get("top").cloned().unwrap_or(Value::Null),
            "answer_bytes": answer.as_ref().map(String::len),
            "generation": generation_note,
            "registry_note": registry_note,
            "served_by": served_by,
        }))?;
        (log, record)
    };

    let mut out = String::from("<div class=\"turn\">");
    out.push_str(&format!("<p><b>you:</b> {}</p>", esc(prompt)));
    out.push_str(&render_route(&routed));
    if let Some(served) = &served_by {
        let experts: Vec<&str> = served
            .experts
            .iter()
            .map(|e| e.contract_domain.as_str())
            .collect();
        out.push_str(&format!(
            "<p><b>served by:</b> {} <span class=\"meta\">({}; store manifest sha256 {})</span></p>",
            esc(&if experts.is_empty() {
                "base only".to_string()
            } else {
                experts.join(", ")
            }),
            esc(&served.selection.reason),
            esc(&served.manifest_sha256),
        ));
    }
    match &answer {
        Some(text) => out.push_str(&format!(
            "<p><b>nina:</b> <span class=\"meta\">({})</span></p><pre>{}</pre>",
            esc(&generation_note),
            esc(text)
        )),
        None => out.push_str(&format!(
            "<div class=\"empty\">generation {} — the routing above is the whole honest answer \
             so far; no reply was fabricated.</div>",
            esc(&generation_note)
        )),
    }
    let hash: String = record.hash.chars().take(12).collect();
    out.push_str(&format!(
        "<p class=\"meta\">logged to <code>{}</code> as record seq={} hash={}… — append-only, \
         chain-verified on the next request.</p></div>",
        esc(&log.path().display().to_string()),
        record.seq,
        esc(&hash),
    ));
    Ok(out)
}

/// Render what `route_prompt` returned: either the probe router's box-traffic
/// table or its honest no-router note plus the registry's field list.
fn render_route(routed: &Value) -> String {
    let mut out = String::new();
    let router = routed.get("router").cloned().unwrap_or(Value::Null);
    if router.is_null() {
        let note = routed
            .get("note")
            .and_then(Value::as_str)
            .unwrap_or("no routing note");
        out.push_str(&format!("<div class=\"empty\">{}</div>", esc(note)));
        if let Some(fields) = routed.get("fields").and_then(Value::as_array) {
            let names: Vec<String> = fields
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
            if !names.is_empty() {
                out.push_str(&format!(
                    "<p class=\"meta\">known fields: {}</p>",
                    esc(&names.join(", "))
                ));
            }
        }
        return out;
    }
    let top = routed
        .get("top")
        .and_then(Value::as_str)
        .unwrap_or("(none above the rest)");
    out.push_str(&format!(
        "<p><b>routed to:</b> {} <span class=\"meta\">(probe router)</span></p>",
        esc(top)
    ));
    if let Some(traffic) = routed.get("traffic").and_then(Value::as_array) {
        // `route_prompt` emits `box_id`, `traffic` and `top1_tokens` per row;
        // `top` is a box id. (This used to read a `language` key that is never
        // emitted, so every row showed "?" and the top box was never marked.)
        out.push_str(
            "<table><tr><th>box</th><th>traffic</th>\
                      <th>top-1 tokens</th></tr>",
        );
        for row in traffic {
            let box_id = row.get("box_id").and_then(Value::as_str).unwrap_or("?");
            let gate = row.get("traffic").and_then(Value::as_f64).unwrap_or(0.0);
            let top1 = row.get("top1_tokens").and_then(Value::as_u64).unwrap_or(0);
            let (open, close) = if box_id == top {
                ("<b>", "</b>")
            } else {
                ("", "")
            };
            out.push_str(&format!(
                "<tr><td>{open}{}{close}</td><td>{gate:.4}</td><td>{top1}</td></tr>",
                esc(box_id),
            ));
        }
        out.push_str("</table>");
    }
    out
}

/// The recent chat history, read back out of the chained log — the page shows
/// the chain's contents, not a side cache.
fn chat_history(chat_log: &Path, n: usize) -> String {
    let mut out = String::from("<h3>recent turns</h3>");
    if !chat_log.exists() {
        out.push_str(
            "<div class=\"empty\">no chat history yet — the first turn above creates \
             <code>logs/chat.jsonl</code>.</div>",
        );
        return out;
    }
    let lines = match tail_lines(chat_log, n) {
        Ok(lines) => lines,
        Err(err) => {
            out.push_str(&format!(
                "<div class=\"error\">cannot read the chat log: {}</div>",
                esc(&format!("{err:#}"))
            ));
            return out;
        }
    };
    if lines.is_empty() {
        out.push_str("<div class=\"empty\">the chat log is empty.</div>");
        return out;
    }
    for line in lines.iter().rev() {
        match serde_json::from_str::<Value>(line) {
            Ok(record) => {
                let payload = record.get("payload").cloned().unwrap_or(Value::Null);
                let seq = record.get("seq").and_then(Value::as_u64).unwrap_or(0);
                let prompt_bytes = payload.get("prompt_bytes").and_then(Value::as_u64);
                let answer_bytes = payload.get("answer_bytes").and_then(Value::as_u64);
                out.push_str(&format!(
                    "<div class=\"turn\"><p class=\"meta\">seq={seq}</p>"
                ));
                if let Some(count) = prompt_bytes {
                    out.push_str(&format!("<p>Prompt encoded as {count} bytes.</p>"));
                }
                if let Some(count) = answer_bytes {
                    out.push_str(&format!("<p>Answer generated in {count} bytes.</p>"));
                }
                out.push_str("</div>");
            }
            Err(_) => out.push_str("<p class=\"error\">Invalid audit record.</p>"),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// /data — corpus manifests under the root
// ---------------------------------------------------------------------------

fn page_data(state: &GuiState) -> String {
    let badge = "<span class=\"chain-none\">reads corpus manifests (<code>*/dataset/manifest.json</code>), \
                 not a chained log</span>";
    let mut body = String::from("<h2>corpora</h2>");
    let mut manifests: Vec<(String, PathBuf)> = Vec::new();
    if state.root.is_dir() {
        match std::fs::read_dir(&state.root) {
            Ok(entries) => {
                for entry in entries.flatten() {
                    let manifest = entry.path().join("dataset").join("manifest.json");
                    if manifest.is_file() {
                        let name = entry.file_name().to_string_lossy().into_owned();
                        manifests.push((name, manifest));
                    }
                }
            }
            Err(err) => body.push_str(&format!(
                "<div class=\"error\">cannot list <code>{}</code>: {}</div>",
                esc(&state.root.display().to_string()),
                esc(&err.to_string())
            )),
        }
        manifests.sort();
    }
    if manifests.is_empty() {
        body.push_str(&format!(
            "<div class=\"empty\">no corpus manifests under <code>{}</code> — a corpus built in \
             the cybercorpus layout (<code>&lt;field&gt;corpus/dataset/manifest.json</code>) \
             appears here with its per-source document and character counts.</div>",
            esc(&state.root.display().to_string())
        ));
    }
    for (name, manifest) in &manifests {
        body.push_str(&format!("<h3>{}</h3>", esc(name)));
        match std::fs::read_to_string(manifest)
            .with_context(|| format!("read {}", manifest.display()))
            .and_then(|text| {
                serde_json::from_str::<Value>(&text)
                    .with_context(|| format!("parse {}", manifest.display()))
            }) {
            Ok(value) => body.push_str(&render_manifest(&value)),
            Err(err) => body.push_str(&format!(
                "<div class=\"error\">{}</div>",
                esc(&format!("{err:#}"))
            )),
        }
    }
    page("data", badge, "", &body)
}

/// Render one manifest: a per-source table over the union of its numeric
/// fields (documents, chars, and any drop/reject counts a builder recorded),
/// with a totals row. A manifest of any other shape is shown verbatim — the
/// page reports what is there, not what it wishes were there.
fn render_manifest(manifest: &Value) -> String {
    let Some(entries) = manifest.as_object() else {
        return format!("<pre>{}</pre>", esc(&manifest.to_string()));
    };
    let mut keys: Vec<String> = Vec::new();
    for value in entries.values() {
        if let Some(object) = value.as_object() {
            for (key, value) in object {
                if value.is_number() && !keys.contains(key) {
                    keys.push(key.clone());
                }
            }
        }
    }
    if keys.is_empty() {
        return format!("<pre>{}</pre>", esc(&manifest.to_string()));
    }
    keys.sort();
    let mut out = String::from("<table><tr><th>source</th>");
    for key in &keys {
        out.push_str(&format!("<th>{}</th>", esc(key)));
    }
    out.push_str("</tr>");
    let mut totals = vec![0u64; keys.len()];
    let mut rows: Vec<(&String, &Value)> = entries.iter().collect();
    rows.sort_by_key(|(name, _)| (*name).clone());
    for (source, value) in rows {
        out.push_str(&format!("<tr><td>{}</td>", esc(source)));
        for (i, key) in keys.iter().enumerate() {
            let number = value.get(key).and_then(Value::as_u64);
            if let (Some(slot), Some(number)) = (totals.get_mut(i), number) {
                *slot = slot.saturating_add(number);
            }
            out.push_str(&format!(
                "<td>{}</td>",
                number.map_or("—".to_string(), |v| v.to_string())
            ));
        }
        out.push_str("</tr>");
    }
    out.push_str("<tr><th>total</th>");
    for total in &totals {
        out.push_str(&format!("<th>{total}</th>"));
    }
    out.push_str("</tr></table>");
    out
}

fn page_not_found(path: &str) -> String {
    let body = format!(
        "<div class=\"error\">unknown path <code>{}</code> — the dashboard serves \
         <a href=\"/\">/</a>, <a href=\"/live\">/live</a>, <a href=\"/thinking\">/thinking</a>, \
         <a href=\"/chat\">/chat</a> and <a href=\"/data\">/data</a>.</div>",
        esc(path)
    );
    page("not found", "", "", &body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nina::{ModelEntry, Registry};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static SCRATCH: AtomicUsize = AtomicUsize::new(0);

    fn scratch(stem: &str) -> anyhow::Result<PathBuf> {
        let n = SCRATCH.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("dblocks-ninagui-{stem}-{}-{n}", std::process::id()));
        crate::ignore_missing_test_path(std::fs::remove_dir_all(&dir))?;
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// Bind on an ephemeral port and serve on a thread that outlives the
    /// test; the test process reaps it at exit.
    fn start(root: &Path) -> anyhow::Result<SocketAddr> {
        let server = GuiServer::bind(root, 0)?;
        let addr = server.local_addr()?;
        std::thread::spawn(move || server.serve());
        Ok(addr)
    }

    /// Send a raw request and read the whole response (Connection: close).
    fn raw_exchange(addr: SocketAddr, request: &[u8]) -> anyhow::Result<String> {
        let mut stream = TcpStream::connect(addr)?;
        stream.set_read_timeout(Some(Duration::from_secs(15)))?;
        stream.write_all(request)?;
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn http_get(addr: SocketAddr, target: &str) -> anyhow::Result<(u16, String)> {
        let response = raw_exchange(
            addr,
            format!("GET {target} HTTP/1.1\r\nHost: {addr}\r\n\r\n").as_bytes(),
        )?;
        response_status(response)
    }

    fn response_status(response: String) -> anyhow::Result<(u16, String)> {
        let status: u16 = response
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .context("expected the requested item")?;
        Ok((status, response))
    }

    fn chat_form_token(addr: SocketAddr) -> anyhow::Result<String> {
        let (_, page) = http_get(addr, "/chat")?;
        let (_, value) = page
            .split_once("name=\"csrf\" value=\"")
            .context("chat form token")?;
        let (token, _) = value
            .split_once('"')
            .context("chat form token terminator")?;
        Ok(token.to_string())
    }

    fn http_chat(
        addr: SocketAddr,
        origin: &str,
        token: &str,
        prompt: &str,
    ) -> anyhow::Result<(u16, String)> {
        let body = format!("csrf={token}&prompt={prompt}");
        let request = format!(
            "POST /chat HTTP/1.1\r\nHost: {addr}\r\nOrigin: {origin}\r\nContent-Type: application/x-www-form-urlencoded\r\nContent-Length: {}\r\n\r\n{body}",
            body.len(),
        );
        response_status(raw_exchange(addr, request.as_bytes())?)
    }

    fn seed_registry(root: &Path) -> anyhow::Result<PathBuf> {
        let mut registry =
            Registry::open(root.join("registry.json"), root.join("logs/registry.jsonl"))?;
        registry.register(ModelEntry {
            name: "coding/rust".into(),
            field: "coding".into(),
            subfield: "rust".into(),
            box_id: "coding:rust".into(),
            bytes: 12_884_901_888,
            eval: crate::nina::EvalEvidence {
                accuracy: Some(0.91),
                router_top1: Some(1.0),
                date: "2026-10-10".into(),
            },
            ..ModelEntry::default()
        })?;
        Ok(root.join("logs/registry.jsonl"))
    }

    #[test]
    fn overview_on_an_empty_root_is_200_html_with_empty_states() -> anyhow::Result<()> {
        let dir = scratch("empty")?;
        let addr = start(&dir)?;
        let (status, response) = http_get(addr, "/")?;
        assert_eq!(status, 200, "{response}");
        assert!(response.contains("Content-Type: text/html"), "{response}");
        assert!(response.contains("no registry at"), "{response}");
        assert!(response.contains("no logs directory"), "{response}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn overview_renders_the_registry_and_the_chain_state() -> anyhow::Result<()> {
        let dir = scratch("seeded")?;
        seed_registry(&dir)?;
        let addr = start(&dir)?;
        let (status, body) = http_get(addr, "/")?;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("coding/rust"), "{body}");
        assert!(body.contains("0.9100"), "{body}");
        assert!(body.contains("12.0 GiB"), "{body}");
        assert!(body.contains("chain ok · lines=1 · head="), "{body}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn a_tampered_log_turns_the_overview_red() -> anyhow::Result<()> {
        let dir = scratch("tampered")?;
        let log_path = seed_registry(&dir)?;
        let text = std::fs::read_to_string(&log_path)?;
        let edited = text.replacen("coding/rust", "coding/ruby", 1);
        assert_ne!(edited, text);
        std::fs::write(&log_path, edited)?;
        let addr = start(&dir)?;
        let (status, body) = http_get(addr, "/")?;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("TAMPERED"), "{body}");
        assert!(body.contains("line 1"), "{body}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn live_tails_the_chained_logs() -> anyhow::Result<()> {
        let dir = scratch("live")?;
        let mut queue = ChainedLog::open(dir.join("logs/queue.jsonl"))?;
        queue.append(&json!({"event": "queue.add", "name": "pentest/recon"}))?;
        let addr = start(&dir)?;
        let (status, body) = http_get(addr, "/live")?;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("pentest/recon"), "{body}");
        assert!(body.contains("chain ok · lines=1"), "{body}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn a_chat_turn_appends_a_record_that_verifies() -> anyhow::Result<()> {
        let dir = scratch("chat")?;
        let addr = start(&dir)?;
        let (status, body) = http_get(addr, "/chat?prompt=hello%20nina")?;
        assert_eq!(status, 200, "{body}");
        assert!(!dir.join("logs/chat.jsonl").exists());
        let token = chat_form_token(addr)?;
        let origin = format!("http://{addr}");
        assert_eq!(
            http_chat(addr, "https://example.invalid", &token, "test")?.0,
            403
        );
        assert_eq!(http_chat(addr, &origin, "invalid", "test")?.0, 403);
        assert!(!dir.join("logs/chat.jsonl").exists());
        let (status, body) = http_chat(addr, &origin, &token, "hello%20nina")?;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("hello nina"), "{body}");
        // No checkpoint under the root: the router's honest fallback and a
        // pending generation, not a fabricated reply.
        assert!(body.contains("no trained router is loaded"), "{body}");
        assert!(
            body.contains("pending: approve a specialist checkpoint"),
            "{body}"
        );
        // The turn landed in the chained log and the chain verifies.
        let report = ChainedLog::verify(&dir.join("logs/chat.jsonl"))?;
        assert_eq!(report.lines, 1);
        let line = std::fs::read_to_string(dir.join("logs/chat.jsonl"))?;
        assert!(line.contains("\"event\":\"chat\""), "{line}");
        assert!(line.contains("\"prompt_bytes\":10"), "{line}");
        // And the history section renders it back out of the log.
        let (_, body) = http_get(addr, "/chat")?;
        assert!(body.contains("recent turns"), "{body}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn a_chat_turn_from_a_module_store_records_the_expert() -> anyhow::Result<()> {
        let dir = scratch("chat-modules")?;
        let store = dir.join("store");
        let modules = vec![
            crate::modules::ModuleId::parse("coding/python")?,
            crate::modules::ModuleId::parse("cybersecurity/hardening")?,
        ];
        crate::routing_experts::write_fixture_store(&store, &modules, 96, 2)?;
        let server = GuiServer::bind(&dir, 0)?.with_modules(&store, "auto", 0.55)?;
        let addr = server.local_addr()?;
        std::thread::spawn(move || server.serve());
        let token = chat_form_token(addr)?;
        let origin = format!("http://{addr}");
        let (status, body) = http_chat(addr, &origin, &token, "harden%20sshd_config%20please")?;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("served by:"), "{body}");
        assert!(body.contains("cybersecurity/hardening"), "{body}");
        let (status, body) = http_chat(addr, &origin, &token, "good%20morning")?;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("base only"), "{body}");
        let log = std::fs::read_to_string(dir.join("logs/chat.jsonl"))?;
        assert!(log.contains("manifest_sha256"), "{log}");
        assert!(log.contains("\"base_only\":true"), "{log}");
        assert_eq!(ChainedLog::verify(&dir.join("logs/chat.jsonl"))?.lines, 2);
        // A malformed domain is refused before serving.
        assert!(GuiServer::bind(&dir, 0)?
            .with_modules(&store, "coding/cobol", 0.55)
            .is_err());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn thinking_without_a_checkpoint_is_a_loud_note() -> anyhow::Result<()> {
        let dir = scratch("thinking")?;
        let addr = start(&dir)?;
        let (status, body) = http_get(addr, "/thinking?prompt=fn%20main")?;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("no student checkpoint"), "{body}");
        assert!(body.contains("dblocks student train"), "{body}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn data_page_lists_manifests_and_empty_states() -> anyhow::Result<()> {
        let dir = scratch("data")?;
        let addr = start(&dir)?;
        let (status, body) = http_get(addr, "/data")?;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("no corpus manifests"), "{body}");

        let dataset = dir.join("pentestcorpus/dataset");
        std::fs::create_dir_all(&dataset)?;
        std::fs::write(
            dataset.join("manifest.json"),
            r#"{"seclists": {"documents": 10, "chars": 1234}, "cve": {"documents": 3, "chars": 99}}"#,
        )?;
        let (status, body) = http_get(addr, "/data")?;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("pentestcorpus"), "{body}");
        assert!(body.contains("seclists"), "{body}");
        assert!(body.contains("<th>13</th>"), "{body}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn unknown_path_is_a_404_naming_the_routes() -> anyhow::Result<()> {
        let dir = scratch("404")?;
        let addr = start(&dir)?;
        let (status, body) = http_get(addr, "/nope")?;
        assert_eq!(status, 404, "{body}");
        assert!(body.contains("unknown path"), "{body}");
        assert!(body.contains("/chat"), "{body}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn a_malformed_request_is_400_and_the_server_stays_up() -> anyhow::Result<()> {
        let dir = scratch("400")?;
        let addr = start(&dir)?;
        let response = raw_exchange(addr, b"GARBAGE\r\n\r\n")?;
        assert!(response.starts_with("HTTP/1.1 400"), "{response}");
        assert!(response.contains("bad request"), "{response}");
        let response = raw_exchange(addr, b"GET / HTTP/1.9\r\n\r\n")?;
        assert!(response.starts_with("HTTP/1.1 400"), "{response}");
        // The server survived both: a valid request still gets its page.
        let (status, body) = http_get(addr, "/")?;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("nina"), "{body}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn query_decoding_handles_spaces_percent_and_malformed() {
        let params = parse_query("prompt=hello+world%21&empty=&flag");
        assert_eq!(query_param(&params, "prompt"), Some("hello world!"));
        assert_eq!(query_param(&params, "empty"), None);
        assert_eq!(query_param(&params, "flag"), None); // blank values are absent
        let params = parse_query("x=100%zz%");
        assert_eq!(query_param(&params, "x"), Some("100%zz%"));
    }

    #[test]
    fn the_request_line_parser_is_strict() -> anyhow::Result<()> {
        let request = parse_request_line("GET /chat?prompt=x HTTP/1.1")?;
        assert_eq!(request.method, "GET");
        assert_eq!(request.target, "/chat?prompt=x");
        assert!(parse_request_line("GET / HTTP/1.1").is_ok());
        assert!(parse_request_line("GET  / HTTP/1.1").is_err()); // doubled space
        assert!(parse_request_line("get / HTTP/1.1").is_err());
        assert!(parse_request_line("GET / HTTP/2").is_err());
        assert!(parse_request_line("GET http://x/ HTTP/1.1").is_err());
        assert!(parse_request_line("GET /").is_err());
        Ok(())
    }

    #[test]
    fn concurrent_chat_turns_keep_the_chain_verifiable() -> anyhow::Result<()> {
        // One thread per connection: unserialized open+append let two turns
        // chain onto the same head, and the log never verified again.
        let dir = scratch("chat-race")?;
        let addr = start(&dir)?;
        let token = chat_form_token(addr)?;
        let origin = format!("http://{addr}");
        std::thread::scope(|scope| -> anyhow::Result<()> {
            let mut workers = Vec::new();
            for i in 0..8 {
                let (origin, token) = (&origin, &token);
                workers.push(scope.spawn(move || -> anyhow::Result<()> {
                    let (status, body) = http_chat(addr, origin, token, &format!("turn{i}"))?;
                    assert_eq!(status, 200, "{body}");
                    Ok(())
                }));
            }
            for worker in workers {
                worker
                    .join()
                    .map_err(|err| anyhow::anyhow!("chat worker panicked: {err:?}"))??;
            }
            Ok(())
        })?;
        let report = ChainedLog::verify(&dir.join("logs/chat.jsonl"))?;
        assert_eq!(report.lines, 8);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn a_tampered_badge_escapes_what_it_quotes_from_the_log() -> anyhow::Result<()> {
        let dir = scratch("badge-xss")?;
        let path = dir.join("evil.jsonl");
        std::fs::write(
            &path,
            "{\"seq\":0,\"ts\":1,\"prev\":\"<script>alert(1)</script>\",\"hash\":\"h\",\"payload\":{}}\n",
        )?;
        let badge = chain_badge(&path);
        assert!(badge.contains("TAMPERED"), "{badge}");
        assert!(!badge.contains("<script>"), "{badge}");
        assert!(badge.contains("&lt;script&gt;"), "{badge}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn the_route_table_marks_the_top_box() {
        let routed = json!({
            "router": "probe",
            "top": "coding:rust",
            "traffic": [
                {"box_id": "coding:python", "traffic": 0.25, "top1_tokens": 1},
                {"box_id": "coding:rust", "traffic": 0.75, "top1_tokens": 3},
            ],
        });
        let html = render_route(&routed);
        assert!(html.contains("<b>coding:rust</b>"), "{html}");
        assert!(!html.contains("<b>coding:python</b>"), "{html}");
        assert!(
            !html.contains(">?<"),
            "a column reads a key route_prompt never emits: {html}"
        );
        assert!(html.contains("0.7500"), "{html}");
    }

    #[test]
    fn a_generation_prompt_does_not_end_the_document() {
        let mut ids = ByteTokenizer::new().encode_document("fn main");
        assert_eq!(ids.last(), Some(&Special::Eos.id()));
        strip_closing_eos(&mut ids);
        assert_eq!(ids.first(), Some(&Special::Bos.id()));
        assert_eq!(ids.last(), Some(&u16::from(b'n')));
        assert_eq!(ids.len(), "fn main".len() + 1);
        // Idempotent on an already-open prompt.
        strip_closing_eos(&mut ids);
        assert_eq!(ids.len(), "fn main".len() + 1);
    }

    #[test]
    fn tail_lines_keeps_a_line_that_starts_exactly_at_the_cap() -> anyhow::Result<()> {
        // 16-byte lines; the cap cut lands exactly on the start of line 10,
        // which must be shown whole rather than skipped.
        let dir = scratch("tail-boundary")?;
        let path = dir.join("big.jsonl");
        let width = 16u64;
        let count = TAIL_READ_CAP / width + 10;
        let text: String = (0..count).map(|i| format!("{i:015}\n")).collect();
        std::fs::write(&path, text)?;
        let lines = tail_lines(&path, usize::MAX)?;
        assert_eq!(
            lines.first().map(String::as_str),
            Some(format!("{:015}", 10).as_str())
        );
        assert_eq!(
            lines.last().map(String::as_str),
            Some(format!("{:015}", count - 1).as_str())
        );
        assert_eq!(u64::try_from(lines.len())?, TAIL_READ_CAP / width);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn tail_lines_caps_and_takes_the_last_n() -> anyhow::Result<()> {
        let dir = scratch("tail")?;
        let path = dir.join("l.jsonl");
        let text: String = (0..50).map(|i| format!("line {i}\n")).collect();
        std::fs::write(&path, text)?;
        let lines = tail_lines(&path, 3)?;
        assert_eq!(lines, ["line 47", "line 48", "line 49"]);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}

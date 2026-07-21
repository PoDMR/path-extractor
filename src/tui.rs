//! Text user interface for running queries interactively.
//!
//! The generic [`run_tui_mode`] function works for any [`QueryBackend`] — it
//! uses [`QueryBackend::language_name`] for the prompt prefix and
//! [`QueryBackend::history_file_name`] for the history file.
//!
//! Results are printed to stdout as ASCII tables via [`ResultFormatter`], which
//! decodes every `UInt64` column through the backend's [`NodeConverter`] so
//! that raw node IDs appear as human-readable
//! [`DataValue`] strings.

use crate::arrow_display::cell_str;
use crate::storage::data_types::DataValue;
use crate::storage::node::{Node, NodeConverter};
use crate::storage::property_graph::PropertyGraph;
use crate::storage::query_engine::{DebugOptions, Engine, QueryBackend};
use arrow::array::{Array, UInt64Array};
use arrow::record_batch::RecordBatch;
use futures::StreamExt;
use rustyline::completion::{Completer, FilenameCompleter, Pair};
use rustyline::error::ReadlineError;
use rustyline::highlight::Highlighter;
use rustyline::hint::Hinter;
use rustyline::history::DefaultHistory;
use rustyline::validate::Validator;
use rustyline::{CompletionType, Config, Context, Editor, Helper};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// ─────────────────────────────────────────────────────────────────────────────
// Line-editor helper (filename completion for `:file`)
// ─────────────────────────────────────────────────────────────────────────────

/// rustyline helper that offers filesystem path completion, but only for the
/// `:file <path>` command. All other input (queries, continuation lines) gets no
/// completions.
struct TuiHelper {
    /// Delegate that performs the actual path completion.
    completer: FilenameCompleter,
}

impl Completer for TuiHelper {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        ctx: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let is_file_cmd = line
            .strip_prefix(":file")
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(char::is_whitespace));
        if is_file_cmd {
            // FilenameCompleter isolates the path token after the space itself.
            self.completer.complete(line, pos, ctx)
        } else {
            Ok((pos, Vec::new()))
        }
    }
}

impl Hinter for TuiHelper {
    type Hint = String;
}
impl Highlighter for TuiHelper {}
impl Validator for TuiHelper {}
impl Helper for TuiHelper {}

// ─────────────────────────────────────────────────────────────────────────────
// Custom result formatter
// ─────────────────────────────────────────────────────────────────────────────

/// Formats a slice of [`RecordBatch`]es as a plain-text ASCII table.
///
/// Cells are rendered by [`cell_str`]: `UInt64` columns hold internal [`Node`]
/// IDs and are decoded to their `Debug` representation (`wd:Q42`, `"some
/// string"`, …), list columns render as `[v1, v2, …]`, and everything else falls
/// back to Arrow's built-in display formatting.
///
/// The type parameter `C` can be any [`NodeConverter`]; [`PropertyGraph`]
/// implements the trait.
pub struct ResultFormatter<C> {
    /// Node converter used to decode `UInt64` column values into [`DataValue`] strings.
    converter: Arc<C>,
}

/// Type alias for a [`ResultFormatter`] backed by a property graph.
pub type PgResultFormatter = ResultFormatter<PropertyGraph>;

impl<C: NodeConverter> ResultFormatter<C> {
    /// Create a formatter backed by the given node converter.
    pub fn new(converter: Arc<C>) -> Self {
        Self { converter }
    }

    /// Render at most `limit` rows from `batches` as a MySQL-style ASCII table.
    ///
    /// Returns `"(no results)"` when `batches` is empty or every batch has zero
    /// rows.  If the total row count exceeds `limit`, only the first `limit`
    /// rows are shown.
    pub fn format_batches(&self, batches: &[RecordBatch], limit: usize) -> String {
        let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
        if batches.is_empty() || total_rows == 0 {
            return "(no results)".to_string();
        }

        let schema = batches[0].schema();
        let num_cols = schema.fields().len();
        let col_names: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();

        // Materialise up to `limit` rows.
        let mut cell_rows: Vec<Vec<String>> = Vec::with_capacity(limit.min(total_rows));
        'outer: for batch in batches {
            for row in 0..batch.num_rows() {
                if cell_rows.len() >= limit {
                    break 'outer;
                }
                let cells = (0..num_cols)
                    .map(|col| self.cell_str(batch.column(col).as_ref(), row))
                    .collect();
                cell_rows.push(cells);
            }
        }

        // Compute each column's display width (at least as wide as the header).
        let mut widths: Vec<usize> = col_names.iter().map(|n| n.len()).collect();
        for row in &cell_rows {
            for (col, val) in row.iter().enumerate() {
                widths[col] = widths[col].max(val.len());
            }
        }

        let separator = make_separator(&widths);
        let mut out = String::new();

        out.push_str(&separator);
        out.push('\n');
        out.push_str(&make_data_row(&col_names, &widths));
        out.push('\n');
        out.push_str(&separator);
        out.push('\n');
        for row in &cell_rows {
            out.push_str(&make_data_row(row, &widths));
            out.push('\n');
        }
        out.push_str(&separator);

        out
    }

    /// Convert a single array cell to a display string.
    fn cell_str(&self, array: &dyn Array, row: usize) -> String {
        cell_str(self.converter.as_ref(), array, row)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Table rendering helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Build a `+---+---+` separator row from column widths.
fn make_separator(widths: &[usize]) -> String {
    let mut s = String::from("+");
    for &w in widths {
        s.push_str(&"-".repeat(w + 2));
        s.push('+');
    }
    s
}

/// Build a `| val | val |` data row, padding each cell to its column width.
fn make_data_row(values: &[String], widths: &[usize]) -> String {
    let mut s = String::from("|");
    for (val, &w) in values.iter().zip(widths.iter()) {
        s.push(' ');
        s.push_str(val);
        for _ in val.len()..w {
            s.push(' ');
        }
        s.push(' ');
        s.push('|');
    }
    s
}

// ─────────────────────────────────────────────────────────────────────────────
// Diagnostics helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Format a duration with an automatically chosen unit.
///
/// - < 10 ms  → microseconds
/// - < 10 s   → milliseconds
/// - otherwise → seconds (two decimal places)
fn format_duration(d: std::time::Duration) -> String {
    let micros = d.as_micros();
    if micros < 10_000 {
        format!("{micros} µs")
    } else if d.as_millis() < 10_000 {
        format!("{} ms", d.as_millis())
    } else {
        format!("{:.2} s", d.as_secs_f64())
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// TUI entry point
// ─────────────────────────────────────────────────────────────────────────────

/// Maximum number of result rows displayed per query in the TUI.
const DEFAULT_ROW_LIMIT: usize = 20;

/// Execute `query` against `engine` and print the result table (or an error).
///
/// Shared by typed queries and the `:file <path>` command so both render
/// identically.
async fn execute_and_print<B: QueryBackend>(
    engine: &Engine<B>,
    query: &str,
    debug: &DebugOptions,
    row_limit: usize,
) {
    println!("\n=================\nQuery:\n=================\n{query}");

    if debug.safety {
        match engine.backend().analysis_report(query) {
            Some(Ok(report)) => println!("\n=== Safety analysis ===\n{report}"),
            Some(Err(error)) => println!("\n=== Safety analysis ===\nError: {error}"),
            None => println!(
                "\n=== Safety analysis ===\nnot available for {}",
                B::language_name()
            ),
        }
    }

    let start = std::time::Instant::now();
    match engine.execute_debug(query, debug).await {
        Ok((stream, temp)) => {
            let batches: Vec<RecordBatch> = stream
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .filter_map(|b| b.ok())
                .collect();
            let elapsed = start.elapsed();

            let num_batches = batches.len();
            let total: usize = batches.iter().map(|b| b.num_rows()).sum();
            let avg_batch_size = total.checked_div(num_batches).unwrap_or(0);

            // Build the formatter per query so the per-query temporary string
            // store (holding any interned literals) is consulted when decoding
            // node ids, then dropped with `temp` at the end of this scope.
            let formatter = ResultFormatter::new(B::render_converter(engine.backend(), temp));
            println!("{}", formatter.format_batches(&batches, row_limit));
            println!(
                "{total} row(s) | {num_batches} batch(es), avg {avg_batch_size} row(s) | {}",
                format_duration(elapsed)
            );
        }
        Err(error) => println!("Error: {error}"),
    }
}

/// Execute `query` against `engine` and write its result as a new on-disk
/// database at `path` instead of printing a table.
///
/// For a triple-oriented backend: with `predicate_iri = None` the query must
/// bind three node columns (`?s ?p ?o`); with `Some(iri)` the query binds two
/// (`?s ?o`) and every triple uses `iri` as its predicate.
///
/// For the GQL/property-graph backend `predicate_iri` is unused: the induced
/// subgraph over every node/edge id in the result is written, and
/// `include_properties` controls whether node/edge properties are exported.
///
/// The actual work (schema validation, string re-interning, serialisation) is
/// delegated to [`QueryBackend::save_query_as_database`].
async fn execute_and_save<B: QueryBackend>(
    engine: &Engine<B>,
    query: &str,
    debug: &DebugOptions,
    predicate_iri: Option<&str>,
    include_properties: bool,
    path: &Path,
) {
    // Resolve the predicate IRI to a value via a pure `VALUES` query, which lets
    // the engine apply all standard prefixes (wdt:, wd:, …) for us.
    let predicate = match predicate_iri {
        Some(iri) => match resolve_predicate(engine, iri).await {
            Ok(p) => Some(p),
            Err(e) => {
                println!("Error: {e}");
                return;
            }
        },
        None => None,
    };

    println!("\n=================\nQuery (save):\n=================\n{query}");

    let start = std::time::Instant::now();
    match engine.execute_debug(query, debug).await {
        Ok((stream, temp)) => {
            let batches: Vec<RecordBatch> = stream
                .collect::<Vec<_>>()
                .await
                .into_iter()
                .filter_map(|b| b.ok())
                .collect();
            match B::save_query_as_database(
                engine.backend(),
                temp,
                &batches,
                predicate,
                include_properties,
                path,
            ) {
                Ok(n) => println!(
                    "Wrote {n} record(s) to {} | {}",
                    path.display(),
                    format_duration(start.elapsed())
                ),
                Err(e) => println!("Error: {e}"),
            }
        }
        Err(error) => println!("Error: {error}"),
    }
}

/// Resolve a predicate IRI (e.g. `wdt:P31`) to a [`DataValue`] by evaluating
/// `SELECT ?p WHERE { VALUES ?p { <iri> } }`, reusing the engine's prefix
/// handling and overlay string interning.
async fn resolve_predicate<B: QueryBackend>(
    engine: &Engine<B>,
    iri: &str,
) -> Result<DataValue, String> {
    let query = format!("SELECT ?p WHERE {{ VALUES ?p {{ {iri} }} }}");
    let (stream, temp) = engine.execute(&query).await.map_err(|e| e.to_string())?;
    let batches: Vec<RecordBatch> = stream
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .filter_map(|b| b.ok())
        .collect();
    let converter = B::render_converter(engine.backend(), temp);
    let node = batches
        .iter()
        .find(|b| b.num_rows() > 0)
        .and_then(|b| b.column(0).as_any().downcast_ref::<UInt64Array>())
        .filter(|c| !c.is_null(0))
        .map(|c| Node { id: c.value(0) })
        .ok_or_else(|| format!("could not resolve predicate '{iri}'"))?;
    match converter.node_to_datavalue(node) {
        DataValue::Error(msg) => Err(format!("invalid predicate '{iri}': {msg}")),
        value => Ok(value),
    }
}

/// Run the interactive TUI loop for any [`QueryBackend`].
///
/// The loop:
/// 1. Displays a prompt (`<LANG> [ast=… logical=… physical=… limit=…]> `) and
///    reads the first line via rustyline.
/// 2. Continues reading with a `   ...> ` continuation prompt until a blank
///    line is entered or EOF/Ctrl-C is received.
/// 3. If the input is `"exit"`, stops.
/// 4. If the input is one of `:ast`, `:logical`, or `:physical`, toggles the
///    corresponding debug print and shows the new state.
/// 5. If the input is `:limit <n>`, sets the display row limit to `n`.
/// 6. Otherwise executes the text as a query, prints the first `limit` rows
///    as a table with node IDs decoded to human-readable values, prints the
///    total row count, and adds the query to history.
///
/// History is loaded from disk on startup and saved on exit.
pub async fn run_tui_mode<B: QueryBackend>(engine: Engine<B>) {
    let lang = B::language_name();
    let history_file = B::history_file_name();
    let mut debug = DebugOptions::default();
    let mut row_limit = DEFAULT_ROW_LIMIT;

    let config = Config::builder()
        .completion_type(CompletionType::List)
        .build();
    let mut rl: Editor<TuiHelper, DefaultHistory> = match Editor::with_config(config) {
        Ok(mut rl) => {
            rl.set_helper(Some(TuiHelper {
                completer: FilenameCompleter::new(),
            }));
            rl
        }
        Err(e) => {
            eprintln!("Failed to initialise line editor: {e}");
            return;
        }
    };

    let path: PathBuf = std::env::var("HOME")
        .map(|h| PathBuf::from(h).join(history_file))
        .unwrap_or_else(|_| PathBuf::from(history_file));

    if let Err(e) = rl.load_history(&path)
        && !matches!(e, ReadlineError::Io(_))
    {
        eprintln!(
            "Warning: could not load history from {}: {e}",
            path.display()
        );
    }

    println!("{lang} TUI mode started. Enter 'exit' or Ctrl-D to quit; blank line to execute.");
    println!("Debug toggles: ':ast'  ':logical'  ':physical'  ':safety'  (each flips on/off)");
    println!("UFA dump:      ':ufa-dir <path>'  ':no-ufa-dir'  (GQL only)");
    println!("Row limit:     ':limit <n>'  (currently {DEFAULT_ROW_LIMIT})");
    println!("Run file:      ':file <path>'  (Tab completes paths; runs the file as a query)");
    println!(
        "Save sub-db:   ':save <dir> [predicate|--no-properties]'  (then enter a query)"
    );
    println!(
        "                 GQL: writes the induced subgraph; '--no-properties' omits properties"
    );

    'outer: loop {
        let ufa_state = match &debug.ufa_dir {
            Some(p) => p.display().to_string(),
            None => "off".to_string(),
        };
        let prompt = format!(
            "{lang} [ast={} logical={} physical={} safety={} ufa={ufa_state} limit={row_limit}]> ",
            debug.ast, debug.logical_plan, debug.physical_plan, debug.safety
        );

        let first = match rl.readline(&prompt) {
            Ok(line) => line,
            Err(ReadlineError::Eof | ReadlineError::Interrupted) => break,
            Err(e) => {
                eprintln!("Input error: {e}");
                break;
            }
        };

        let first = first.trim().to_string();

        // When set by `:save <dir> [predicate|--no-properties]`, the next query's
        // result is written as a new database instead of being printed. The
        // optional string is an explicit predicate IRI (RDF, 2-column ?s ?o mode);
        // the bool is whether to export properties (GQL/property-graph).
        let mut save_target: Option<(PathBuf, Option<String>, bool)> = None;

        if first == "exit" {
            break;
        } else if first == ":ast" {
            debug.ast = !debug.ast;
            println!("AST debug print: {}", debug.ast);
            continue;
        } else if first == ":logical" {
            debug.logical_plan = !debug.logical_plan;
            println!("Logical plan debug print: {}", debug.logical_plan);
            continue;
        } else if first == ":physical" {
            debug.physical_plan = !debug.physical_plan;
            println!("Physical plan debug print: {}", debug.physical_plan);
            continue;
        } else if first == ":safety" {
            debug.safety = !debug.safety;
            println!("Safety analysis report: {}", debug.safety);
            continue;
        } else if first == ":no-ufa-dir" {
            debug.ufa_dir = None;
            println!("UFA dump disabled");
            continue;
        } else if let Some(rest) = first.strip_prefix(":ufa-dir") {
            let path = rest.trim();
            if path.is_empty() {
                println!("Usage: :ufa-dir <path>  (or ':no-ufa-dir' to disable)");
            } else {
                let dir = PathBuf::from(path);
                match std::fs::create_dir_all(&dir) {
                    Ok(()) => {
                        println!("UFA dump enabled, writing to {}", dir.display());
                        debug.ufa_dir = Some(dir);
                    }
                    Err(e) => println!("Failed to create {}: {e}", dir.display()),
                }
            }
            continue;
        } else if let Some(rest) = first.strip_prefix(":limit") {
            match rest.trim().parse::<usize>() {
                Ok(n) => {
                    row_limit = n;
                    println!("Row limit set to {row_limit}");
                }
                Err(_) => println!("Usage: :limit <n>  (e.g. :limit 50)"),
            }
            continue;
        } else if let Some(rest) = first.strip_prefix(":file") {
            let path = rest.trim();
            if path.is_empty() {
                println!("Usage: :file <path>  (execute the file's contents as a query)");
            } else {
                match std::fs::read_to_string(path) {
                    Ok(query) => {
                        if let Err(e) = rl.add_history_entry(first.as_str()) {
                            eprintln!("Warning: could not add history entry: {e}");
                        }
                        execute_and_print(&engine, &query, &debug, row_limit).await;
                    }
                    Err(e) => println!("Failed to read {path}: {e}"),
                }
            }
            continue;
        } else if let Some(rest) = first.strip_prefix(":save") {
            let rest = rest.trim();
            let mut parts = rest.splitn(2, char::is_whitespace);
            let dir = parts.next().unwrap_or("");
            let arg = parts
                .next()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            if dir.is_empty() {
                println!("Usage: :save <dir> [predicate|--no-properties]");
                println!(
                    "  GQL: writes the induced subgraph of the matched nodes/edges; pass '--no-properties' to omit properties"
                );
                continue;
            }
            // A trailing `--no-properties` / `nodes-only` token is a GQL flag;
            // any other token is treated as an RDF predicate IRI.
            let (pred, include_properties) = match arg.as_deref() {
                Some("--no-properties") | Some("nodes-only") => (None, false),
                other => (other.map(str::to_string), true),
            };
            match (&pred, include_properties) {
                (Some(p), _) => println!(
                    "Enter a query binding ?s ?o; blank line to run and save (predicate {p}) to {dir}"
                ),
                (None, true) => println!(
                    "Enter a query; blank line to run and save to {dir} (GQL: induced subgraph)"
                ),
                (None, false) => println!(
                    "Enter a query; blank line to run and save the induced subgraph (no properties) to {dir}"
                ),
            }
            save_target = Some((PathBuf::from(dir), pred, include_properties));
            // Fall through to the accumulation loop with an empty initial query.
        } else if first.is_empty() {
            continue;
        }

        // Accumulate continuation lines until the user enters a blank line.
        // For `:save`, the query starts empty (the command line is not part of it).
        let mut lines = if save_target.is_some() {
            Vec::new()
        } else {
            vec![first]
        };
        loop {
            match rl.readline("   ...> ") {
                Ok(line) if line.trim().is_empty() => break,
                Ok(line) => lines.push(line),
                Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
                    lines.clear();
                    break 'outer;
                }
                Err(e) => {
                    eprintln!("Input error: {e}");
                    lines.clear();
                    break 'outer;
                }
            }
        }

        if lines.is_empty() {
            // An empty `:save` query is a no-op, not a request to quit.
            if save_target.is_some() {
                println!("No query entered; nothing saved.");
                continue;
            }
            break;
        }

        let query = lines.join("\n");

        if let Err(e) = rl.add_history_entry(&query) {
            eprintln!("Warning: could not add history entry: {e}");
        }

        match &save_target {
            Some((path, pred, include_properties)) => {
                execute_and_save(
                    &engine,
                    &query,
                    &debug,
                    pred.as_deref(),
                    *include_properties,
                    path,
                )
                .await
            }
            None => execute_and_print(&engine, &query, &debug, row_limit).await,
        }
    }

    if let Err(e) = rl.save_history(&path) {
        eprintln!("Warning: could not save history to {}: {e}", path.display());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ext_string::StringStorage;
    use crate::storage::data_types::DataValue;
    use crate::storage::node::NullStringStorage;
    use arrow::array::{ArrayRef, ListArray};
    use arrow::datatypes::{Field, Schema, UInt64Type};

    /// Minimal [`NodeConverter`] that uses the default `node_to_datavalue`
    /// (so Wikidata Q-ids decode to `wd:Q…`) and never touches string storage.
    struct TestConverter;

    impl NodeConverter for TestConverter {
        fn get_string_storage(&self) -> &impl StringStorage {
            &NullStringStorage {}
        }
    }

    #[test]
    fn renders_list_uint64_as_node_id_list() {
        let conv = Arc::new(TestConverter);
        let q1 = conv.datavalue_to_node(&DataValue::WikidataidQ(1)).id;
        let q2 = conv.datavalue_to_node(&DataValue::WikidataidQ(2)).id;

        // Row 0: a two-element group; row 1: an empty group.
        let list = ListArray::from_iter_primitive::<UInt64Type, _, _>(vec![
            Some(vec![Some(q1), Some(q2)]),
            Some(vec![]),
        ]);
        let array: ArrayRef = Arc::new(list);
        let schema = Arc::new(Schema::new(vec![Field::new(
            "g",
            array.data_type().clone(),
            true,
        )]));
        let batch = RecordBatch::try_new(schema, vec![array]).unwrap();

        let out = ResultFormatter::new(conv).format_batches(&[batch], 100);

        assert!(out.contains("[wd:Q1, wd:Q2]"), "missing id list in:\n{out}");
        assert!(out.contains("[]"), "missing empty list in:\n{out}");
    }
}

#![warn(clippy::missing_docs_in_private_items)]
#![warn(missing_docs)]
//! A graph database engine that is built on top of Apache Datafusion.

extern crate alloc;
extern crate core;

use crate::actix_server::run_server;
use crate::cli::{PathExtractorArgs, RunMode};
use crate::imdb::import_imdb_property_graph;
use crate::storage::property_graph::builder::ParallelPropertyGraphBuilder;
use crate::tui::run_tui_mode;
use clap::Parser;
use wikidata::json_import::{ParserConfig, import_property_graph_parallel};

pub mod actix_server;
pub mod arrow_display;
pub mod cli;
pub mod constants;
pub mod datafusion;
pub mod error;
pub mod ext_string;
pub mod file_vec;
pub mod gql;
pub mod imdb;
pub mod pmr;
pub mod storage;
pub mod tui;
pub mod wikidata;

/// Main program file.
#[tokio::main(flavor = "multi_thread")]
async fn main() {
    let args = PathExtractorArgs::parse();
    match args.run_mode.unwrap() {
        RunMode::GqlServer(server_args) => {
            let pg = storage::property_graph::PropertyGraph::load_database(&args.database_dir);
            let engine = pg.into();
            let debug = storage::query_engine::DebugOptions {
                ast: server_args.ast,
                logical_plan: server_args.logical_plan,
                physical_plan: server_args.physical_plan,
                safety: false,
                ufa_dir: None,
            };
            run_server(
                server_args.port,
                engine,
                debug,
                std::time::Duration::from_secs(server_args.timeout),
            )
            .await;
        }
        RunMode::GqlTui => {
            let pg = storage::property_graph::PropertyGraph::load_database(&args.database_dir);
            let engine = pg.into();
            run_tui_mode(engine).await;
        }
        RunMode::CreatePropertyGraph(parser_args) => {
            let factory = ParallelPropertyGraphBuilder::new(&args.database_dir);
            let parser_config = if parser_args.no_qualifiers {
                ParserConfig::NoWds
            } else {
                ParserConfig::WdsWithQualifiers
            };
            let languages = parser_args
                .lang
                .unwrap_or_else(|| vec!["en".to_owned()]);

            let graph = import_property_graph_parallel(
                &parser_args.file,
                factory,
                parser_config,
                &languages,
                !parser_args.all_edges,
            );
            let file = std::fs::File::create(args.database_dir.join("metadata.json")).unwrap();
            let writer = std::io::BufWriter::new(file);
            serde_json::to_writer(writer, &graph).unwrap();
        }
        RunMode::CreateImdbPropertyGraph(imdb_args) => {
            let factory = ParallelPropertyGraphBuilder::new(&args.database_dir);
            let graph = import_imdb_property_graph(&imdb_args.dir, factory);
            let file = std::fs::File::create(args.database_dir.join("metadata.json")).unwrap();
            let writer = std::io::BufWriter::new(file);
            serde_json::to_writer(writer, &graph).unwrap();
        }
        RunMode::AddNodeLabels(label_args) => {
            let pairs = parse_name_id_pairs(label_args.file.as_deref(), &label_args.label)
                .unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                });
            let mut pg = storage::property_graph::PropertyGraph::load_database(&args.database_dir);
            if let Err(e) = pg.add_reachability_labels(&pairs, &args.database_dir) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
            let file = std::fs::File::create(args.database_dir.join("metadata.json")).unwrap();
            serde_json::to_writer(std::io::BufWriter::new(file), &pg).unwrap();
        }
        RunMode::AddNodeProperties(property_args) => {
            let pairs = parse_name_id_pairs(property_args.file.as_deref(), &property_args.property)
                .unwrap_or_else(|e| {
                    eprintln!("Error: {e}");
                    std::process::exit(1);
                });
            let mut pg = storage::property_graph::PropertyGraph::load_database(&args.database_dir);
            if let Err(e) = pg.add_edge_derived_properties(&pairs, &args.database_dir) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
            let file = std::fs::File::create(args.database_dir.join("metadata.json")).unwrap();
            serde_json::to_writer(std::io::BufWriter::new(file), &pg).unwrap();
        }
    }
}

/// Parses `(name, id)` pairs from an optional file and repeated `name=id`
/// flags, unioning both sources.
///
/// Used by both `add-node-labels` (`label=Qid`) and `add-node-properties`
/// (`name=Pid`). File lines are `name,id` or `name id`; blank lines and `#`
/// comments are skipped. Flag entries are `name=id`. Returns `(name, id)`
/// string pairs; the `id` is resolved to a node later by the property graph.
fn parse_name_id_pairs(
    file: Option<&std::path::Path>,
    flags: &[String],
) -> Result<Vec<(String, String)>, String> {
    let mut pairs = Vec::new();

    if let Some(path) = file {
        let contents = std::fs::read_to_string(path)
            .map_err(|e| format!("could not read pair file {path:?}: {e}"))?;
        for line in contents.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (name, id) = line
                .split_once(|c: char| c == ',' || c.is_whitespace())
                .ok_or_else(|| format!("malformed line (expected `name,id`): {line:?}"))?;
            pairs.push((name.trim().to_owned(), id.trim().to_owned()));
        }
    }

    for entry in flags {
        let (name, id) = entry
            .split_once('=')
            .ok_or_else(|| format!("malformed flag (expected `name=id`): {entry:?}"))?;
        pairs.push((name.trim().to_owned(), id.trim().to_owned()));
    }

    if pairs.is_empty() {
        return Err("no pairs given; provide --file and/or the inline flag".to_owned());
    }

    Ok(pairs)
}

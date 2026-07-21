//! Command line interface using clap.
//!

use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};

#[derive(Debug, Parser)]
#[clap(author, version, about)]
#[command(arg_required_else_help = true)]
/// Main structure representing the CLI.
pub struct PathExtractorArgs {
    ///Folder for database. This is used to store the DB by CreateDB and to load the DB by other modes.
    #[arg(short, long, default_value = "wikidata")]
    pub database_dir: PathBuf,

    /// Command
    #[clap(subcommand)]
    pub run_mode: Option<RunMode>,
}

#[derive(Debug, Subcommand)]
/// This enum distinguishes the different commands.
pub enum RunMode {
    ///Start a GQL webserver with actix on given port (default: 8005).
    GqlServer(ServerArgs),

    ///Run GQL interactive mode against a property graph database.
    GqlTui,

    ///Creates a property graph database from a wikidata json export file.
    CreatePropertyGraph(PropertyGraphArgs),

    ///Creates a property graph database from the IMDB non-commercial TSV files.
    CreateImdbPropertyGraph(ImdbArgs),

    ///Add reachability-based node labels to an existing property graph.
    ///Each `label=Qid` pair labels every node reaching the target along one
    ///`P31` edge followed by zero or more `P279` edges.
    AddNodeLabels(AddNodeLabelsArgs),

    ///Add edge-derived node properties to an existing property graph.
    ///Each `name=Pid` pair gives every node with an outgoing `Pid` edge a
    ///property `name` whose value is that edge's target (multi-valued when a
    ///node has several such edges).
    AddNodeProperties(AddNodePropertiesArgs),
}
#[derive(Debug, Args)]
/// Arguments to the parser that creates a property graph database from a json file.
pub struct PropertyGraphArgs {
    ///overwrite file path to load JSON data from
    #[arg(short, long, default_value = "./tests/data/test-data.json")]
    pub file: PathBuf,

    ///if flag is set qualifiers are not stored
    #[arg(short('q'), long)]
    pub no_qualifiers: bool,

    ///Include ALL statements as edges (every rank, including deprecated).
    ///By default only truthy statements (best-rank, non-deprecated) become edges.
    #[arg(long)]
    pub all_edges: bool,

    ///Language priority list for the `label` node property, highest priority
    ///first. Each Wikidata id gets a `label` property set to the label in the
    ///first listed language that exists; if none of the listed languages match,
    ///any available label is used; if the item has no labels at all, the id
    ///itself (e.g. Q42) is used. If the flag is omitted, defaults to `en`.
    #[arg(short, long, num_args = 0..)]
    pub lang: Option<Vec<String>>,
}

#[derive(Debug, Args)]
/// Arguments to the IMDB property-graph importer.
pub struct ImdbArgs {
    /// Directory containing the uncompressed IMDB `.tsv` files
    /// (`title.basics.tsv`, `name.basics.tsv`, …). Download the `.tsv.gz`
    /// files from <https://datasets.imdbws.com/> and gunzip them first.
    #[arg(short, long, default_value = "./imdb")]
    pub dir: PathBuf,
}

#[derive(Debug, Args)]
/// Arguments to the server.
pub struct ServerArgs {
    ///overwrite the port the server is running on
    #[arg(short, long, default_value = "8005")]
    pub port: u16,

    ///print the parsed query AST for every query
    #[arg(long)]
    pub ast: bool,

    ///print the DataFusion logical plan for every query
    #[arg(long)]
    pub logical_plan: bool,

    ///print the DataFusion physical plan for every query
    #[arg(long)]
    pub physical_plan: bool,

    /// Per-query timeout in seconds. A query exceeding this returns an error
    /// response (note: synchronous path-query compute may keep running in the
    /// background until it finishes — see the streaming rewrite TODO).
    #[arg(long, default_value = "60")]
    pub timeout: u64,
}
#[derive(Debug, Args)]
/// Arguments for the `add-node-labels` subcommand.
pub struct AddNodeLabelsArgs {
    /// File with one `label,Qid` pair per line (whitespace also accepted as the
    /// separator). Blank lines and lines starting with `#` are ignored.
    #[arg(short, long)]
    pub file: Option<PathBuf>,

    /// Inline `label=Qid` pair (repeatable). Unioned with `--file`.
    #[arg(short, long, num_args = 1..)]
    pub label: Vec<String>,
}

#[derive(Debug, Args)]
/// Arguments for the `add-node-properties` subcommand.
pub struct AddNodePropertiesArgs {
    /// File with one `name,Pid` pair per line (whitespace also accepted as the
    /// separator). Blank lines and lines starting with `#` are ignored.
    #[arg(short, long)]
    pub file: Option<PathBuf>,

    /// Inline `name=Pid` pair (repeatable). Unioned with `--file`.
    #[arg(short, long, num_args = 1..)]
    pub property: Vec<String>,
}

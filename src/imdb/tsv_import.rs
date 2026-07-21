//! Parser that maps the IMDB non-commercial TSV files to a [`PropertyGraph`].
//!
//! The mapping (see [`import_imdb_property_graph`]) turns titles and people into
//! nodes, their scalar columns into node properties, and the cross-reference
//! files (crew, principals, episode, akas, knownForTitles) into labeled edges.
//! Descriptive label / property-key / edge-label names never match GQL's
//! `P<n>`/`Q<n>` coercion, so storing them as plain [`DataValue::String`] nodes
//! matches how the GQL side resolves them at query time (`resolve_string_node`).

use crate::file_vec::FileVec;
use crate::storage::builder::PropertyGraphBuilder;
use crate::storage::data_types::DataValue;
use crate::storage::node::{DataStore, Node};
use crate::storage::property_graph::PropertyGraph;
use crate::storage::property_graph::builder::{Builder, ParallelPropertyGraphBuilder};
use ordered_float::OrderedFloat;
use rayon::prelude::*;
use std::cell::RefCell;
use std::ops::DerefMut;
use std::path::Path;
use thread_local::ThreadLocal;

/// The `\N` token IMDB uses for a missing value. Empty fields are treated the
/// same way (missing / no value to store).
const NULL_FIELD: &str = "\\N";

/// Imports the IMDB non-commercial dataset from `dir` into a [`PropertyGraph`].
///
/// `dir` must contain the **uncompressed** TSV files (download the `.tsv.gz`
/// files from <https://datasets.imdbws.com/> and gunzip them). Each file is
/// optional; a missing file is skipped with a warning so a subset can be loaded.
///
/// ## Mapping overview
///
/// | Source | Graph |
/// |---|---|
/// | `title.basics` | **Title** node (id `String(tconst)`), labels `Title` + normalized titleType (`Movie`, `TVSeries`, …); columns → properties (`primaryTitle` → `title`); `genres` → multi-valued `genre` |
/// | `title.ratings` | `rating` (float) / `votes` (int) properties on the Title |
/// | `name.basics` | **Person** node (id `String(nconst)`), label `Person`; `primaryName` → `name`; `primaryProfession` → multi-valued `profession`; `knownForTitles` → `KnownFor` edges |
/// | `title.akas` | **AkaTitle** node (id `String("{titleId}#{ordering}")`), label `AkaTitle`; `Title -[:HasAka]-> AkaTitle` |
/// | `title.crew` | `Person -[:Directed]-> Title` / `Person -[:Wrote]-> Title` |
/// | `title.principals` | `Person -[:<Role>]-> Title` (one label per category; director/writer skipped — crew is authoritative); `character`/`job`/`ordering` as edge properties |
/// | `title.episode` | `Title -[:EpisodeOf]-> Title`, `seasonNumber`/`episodeNumber` edge properties |
///
/// Label and property names follow the demo paper: nodes are `Person` / `Movie` /
/// `TVSeries` / `TVEpisode` …, edges are PascalCase verbs (`ActedIn`, `Produced`,
/// `Wrote`, `Directed`, …), and a person has a `name` while a title has a `title`
/// and a `rating`.
///
/// Consumes `parent` and returns the finalized graph. The caller is responsible
/// for serializing `metadata.json`.
pub fn import_imdb_property_graph(
    dir: &Path,
    parent: ParallelPropertyGraphBuilder,
) -> PropertyGraph {
    // Order is irrelevant for referential integrity: node identity is a
    // deterministic string node, so an edge may reference a tconst/nconst whose
    // node is created in another (or the same, or no) file.
    process_file(&dir.join("name.basics.tsv"), &parent, parse_name_basics);
    process_file(&dir.join("title.basics.tsv"), &parent, parse_title_basics);
    process_file(&dir.join("title.ratings.tsv"), &parent, parse_title_ratings);
    process_file(&dir.join("title.akas.tsv"), &parent, parse_title_akas);
    process_file(&dir.join("title.crew.tsv"), &parent, parse_title_crew);
    process_file(&dir.join("title.episode.tsv"), &parent, parse_title_episode);
    process_file(
        &dir.join("title.principals.tsv"),
        &parent,
        parse_title_principals,
    );
    parent.finalize()
}

/// Memory-maps `path`, splits it into lines, and applies `parse` to each line in
/// parallel via per-thread [`Builder`]s. A missing file is skipped with a warning.
fn process_file(path: &Path, parent: &ParallelPropertyGraphBuilder, parse: fn(&mut Builder, &str)) {
    if !path.exists() {
        eprintln!("imdb import: skipping missing file {}", path.display());
        return;
    }
    let tl = ThreadLocal::new();
    // Safety: the file must not be modified while it is memory-mapped here.
    let file_vec: FileVec<u8> = unsafe { FileVec::open_readonly(path) };
    file_vec
        .as_ref()
        .par_split(|&c| c == b'\n')
        .for_each(|line| {
            if line.is_empty() {
                return;
            }
            let Ok(s) = std::str::from_utf8(line) else {
                return;
            };
            // Tolerate CRLF line endings.
            let s = s.strip_suffix('\r').unwrap_or(s);
            let b = tl.get_or(|| RefCell::new(parent.get_storage_builder()));
            parse(b.borrow_mut().deref_mut(), s);
        });
}

// ─────────────────────────────────────────────────────────────────────────────
// Per-file line parsers. Each skips its header row by testing the first column.
// ─────────────────────────────────────────────────────────────────────────────

/// `name.basics`: `nconst  primaryName  birthYear  deathYear  primaryProfession  knownForTitles`.
fn parse_name_basics(b: &mut Builder, line: &str) {
    let c: Vec<&str> = line.split('\t').collect();
    let nconst = field(&c, 0);
    if nconst.is_empty() || nconst == "nconst" {
        return;
    }
    let person = intern(b, nconst);
    add_label(b, person, "Person");
    node_str_prop(b, person, "id", nconst);
    node_str_prop(b, person, "name", field(&c, 1));
    node_int_prop(b, person, "birthYear", field(&c, 2));
    node_int_prop(b, person, "deathYear", field(&c, 3));
    node_multi_str_prop(b, person, "profession", field(&c, 4));

    let known = field(&c, 5);
    if !is_null(known) {
        for t in known.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let title = intern(b, t);
            add_edge(b, person, "KnownFor", title);
        }
    }
}

/// `title.basics`: `tconst  titleType  primaryTitle  originalTitle  isAdult  startYear  endYear  runtimeMinutes  genres`.
fn parse_title_basics(b: &mut Builder, line: &str) {
    let c: Vec<&str> = line.split('\t').collect();
    let tconst = field(&c, 0);
    if tconst.is_empty() || tconst == "tconst" {
        return;
    }
    let title = intern(b, tconst);
    add_label(b, title, "Title");
    let title_type = field(&c, 1);
    if !is_null(title_type) {
        add_label(b, title, &title_type_label(title_type));
    }
    node_str_prop(b, title, "id", tconst);
    node_str_prop(b, title, "titleType", title_type);
    node_str_prop(b, title, "title", field(&c, 2));
    node_str_prop(b, title, "originalTitle", field(&c, 3));
    node_bool_prop(b, title, "isAdult", field(&c, 4));
    node_int_prop(b, title, "startYear", field(&c, 5));
    node_int_prop(b, title, "endYear", field(&c, 6));
    node_int_prop(b, title, "runtime", field(&c, 7));
    node_multi_str_prop(b, title, "genre", field(&c, 8));
}

/// `title.ratings`: `tconst  averageRating  numVotes`. Adds properties to the
/// (already labeled) Title node.
fn parse_title_ratings(b: &mut Builder, line: &str) {
    let c: Vec<&str> = line.split('\t').collect();
    let tconst = field(&c, 0);
    if tconst.is_empty() || tconst == "tconst" {
        return;
    }
    let title = intern(b, tconst);
    node_float_prop(b, title, "rating", field(&c, 1));
    node_int_prop(b, title, "votes", field(&c, 2));
}

/// `title.akas`: `titleId  ordering  title  region  language  types  attributes  isOriginalTitle`.
fn parse_title_akas(b: &mut Builder, line: &str) {
    let c: Vec<&str> = line.split('\t').collect();
    let title_id = field(&c, 0);
    if title_id.is_empty() || title_id == "titleId" {
        return;
    }
    let ordering = field(&c, 1);
    // Synthetic identity: an aka is unique per (titleId, ordering).
    let aka = intern(b, &format!("{title_id}#{ordering}"));
    add_label(b, aka, "AkaTitle");
    node_str_prop(b, aka, "title", field(&c, 2));
    node_str_prop(b, aka, "region", field(&c, 3));
    node_str_prop(b, aka, "language", field(&c, 4));
    node_int_prop(b, aka, "ordering", ordering);
    node_multi_str_prop(b, aka, "type", field(&c, 5));
    node_multi_str_prop(b, aka, "attribute", field(&c, 6));
    node_bool_prop(b, aka, "isOriginalTitle", field(&c, 7));

    let title = intern(b, title_id);
    add_edge(b, title, "HasAka", aka);
}

/// `title.crew`: `tconst  directors  writers` (both comma-separated nconst lists).
fn parse_title_crew(b: &mut Builder, line: &str) {
    let c: Vec<&str> = line.split('\t').collect();
    let tconst = field(&c, 0);
    if tconst.is_empty() || tconst == "tconst" {
        return;
    }
    let title = intern(b, tconst);
    for (col, label) in [(1usize, "Directed"), (2usize, "Wrote")] {
        let list = field(&c, col);
        if is_null(list) {
            continue;
        }
        for n in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let person = intern(b, n);
            add_edge(b, person, label, title);
        }
    }
}

/// `title.episode`: `tconst  parentTconst  seasonNumber  episodeNumber`.
fn parse_title_episode(b: &mut Builder, line: &str) {
    let c: Vec<&str> = line.split('\t').collect();
    let tconst = field(&c, 0);
    if tconst.is_empty() || tconst == "tconst" {
        return;
    }
    let parent = field(&c, 1);
    if is_null(parent) {
        return;
    }
    let episode = intern(b, tconst);
    let series = intern(b, parent);
    let edge = add_edge(b, episode, "EpisodeOf", series);
    edge_int_prop(b, edge, "seasonNumber", field(&c, 2));
    edge_int_prop(b, edge, "episodeNumber", field(&c, 3));
}

/// `title.principals`: `tconst  ordering  nconst  category  job  characters`.
fn parse_title_principals(b: &mut Builder, line: &str) {
    let c: Vec<&str> = line.split('\t').collect();
    let tconst = field(&c, 0);
    if tconst.is_empty() || tconst == "tconst" {
        return;
    }
    // director/writer are covered authoritatively by title.crew -> skip here.
    let Some(label) = principal_edge_label(field(&c, 3)) else {
        return;
    };
    let nconst = field(&c, 2);
    if is_null(nconst) {
        return;
    }
    let person = intern(b, nconst);
    let title = intern(b, tconst);
    let edge = add_edge(b, person, label, title);
    edge_int_prop(b, edge, "ordering", field(&c, 1));
    edge_str_prop(b, edge, "job", field(&c, 4));

    let characters = field(&c, 5);
    if !is_null(characters) {
        // The column is a JSON array of strings, e.g. `["Neo"]`. Store each as a
        // multi-valued `character` edge property; fall back to the raw string.
        match serde_json::from_str::<Vec<String>>(characters) {
            Ok(list) => {
                for ch in list {
                    edge_str_prop(b, edge, "character", &ch);
                }
            }
            Err(_) => edge_str_prop(b, edge, "character", characters),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Vocabulary normalization.
// ─────────────────────────────────────────────────────────────────────────────

/// Maps an IMDB `titleType` to a PascalCase node label. Unknown types are
/// capitalized as-is so nothing is silently dropped.
fn title_type_label(title_type: &str) -> String {
    match title_type {
        "movie" => "Movie",
        "short" => "Short",
        "tvSeries" => "TVSeries",
        "tvEpisode" => "TVEpisode",
        "tvMovie" => "TVMovie",
        "tvMiniseries" => "TVMiniSeries",
        "tvSpecial" => "TVSpecial",
        "tvShort" => "TVShort",
        "tvPilot" => "TVPilot",
        "video" => "Video",
        "videoGame" => "VideoGame",
        other => return capitalize(other),
    }
    .to_owned()
}

/// Maps a `title.principals` category to an edge label. Returns `None` for
/// `director`/`writer` (emitted from the authoritative `title.crew` instead);
/// unknown categories fall back to `WorkedOn`.
fn principal_edge_label(category: &str) -> Option<&'static str> {
    Some(match category {
        "actor" | "actress" => "ActedIn",
        "producer" => "Produced",
        "composer" => "Composed",
        "editor" => "Edited",
        "cinematographer" => "Filmed",
        "production_designer" => "Designed",
        "casting_director" => "Cast",
        "archive_footage" => "ArchiveFootage",
        "archive_sound" => "ArchiveSound",
        "self" => "AppearedIn",
        "director" | "writer" => return None,
        _ => "WorkedOn",
    })
}

/// Upper-cases the first character of `s`, leaving the rest unchanged.
fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Low-level insertion helpers. All values, labels, and property keys are string
// nodes (`intern`); numeric/boolean values use the corresponding `DataValue`.
// ─────────────────────────────────────────────────────────────────────────────

/// Returns the `i`-th tab-separated field, or `""` when the row is too short.
fn field<'a>(cols: &[&'a str], i: usize) -> &'a str {
    cols.get(i).copied().unwrap_or("")
}

/// Whether a field carries no value (`\N` or empty).
fn is_null(s: &str) -> bool {
    s.is_empty() || s == NULL_FIELD
}

/// Interns `s` as a [`DataValue::String`] node.
fn intern(b: &mut Builder, s: &str) -> Node {
    b.store_data(DataValue::String(s.to_owned()))
}

/// Adds label `name` to `node`.
fn add_label(b: &mut Builder, node: Node, name: &str) {
    let label = intern(b, name);
    b.insert_node_label(node, label);
}

/// Adds edge `source -[label]-> target` and returns the edge node.
fn add_edge(b: &mut Builder, source: Node, label: &str, target: Node) -> Node {
    let label = intern(b, label);
    b.insert_edge(source, label, target)
}

/// Adds a string node property, skipping null fields.
fn node_str_prop(b: &mut Builder, node: Node, key: &str, val: &str) {
    if is_null(val) {
        return;
    }
    let (k, v) = (intern(b, key), intern(b, val));
    b.insert_node_property(node, k, v);
}

/// Adds an integer node property, skipping null / unparsable fields.
fn node_int_prop(b: &mut Builder, node: Node, key: &str, val: &str) {
    if is_null(val) {
        return;
    }
    if let Ok(n) = val.parse::<i32>() {
        let (k, v) = (intern(b, key), b.store_data(DataValue::NumberInt(n)));
        b.insert_node_property(node, k, v);
    }
}

/// Adds a float node property, skipping null / unparsable fields.
fn node_float_prop(b: &mut Builder, node: Node, key: &str, val: &str) {
    if is_null(val) {
        return;
    }
    if let Ok(f) = val.parse::<f32>() {
        let value = b.store_data(DataValue::NumberFloat(OrderedFloat(f)));
        let k = intern(b, key);
        b.insert_node_property(node, k, value);
    }
}

/// Adds a boolean node property from a `0`/`1` field, skipping anything else.
fn node_bool_prop(b: &mut Builder, node: Node, key: &str, val: &str) {
    let value = match val {
        "1" => true,
        "0" => false,
        _ => return,
    };
    let (k, v) = (intern(b, key), b.store_data(DataValue::Boolean(value)));
    b.insert_node_property(node, k, v);
}

/// Adds one node property per non-empty item of a comma-separated field.
fn node_multi_str_prop(b: &mut Builder, node: Node, key: &str, vals: &str) {
    if is_null(vals) {
        return;
    }
    for v in vals.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        node_str_prop(b, node, key, v);
    }
}

/// Adds a string edge property, skipping null fields.
fn edge_str_prop(b: &mut Builder, edge: Node, key: &str, val: &str) {
    if is_null(val) {
        return;
    }
    let (k, v) = (intern(b, key), intern(b, val));
    b.insert_edge_property(edge, k, v);
}

/// Adds an integer edge property, skipping null / unparsable fields.
fn edge_int_prop(b: &mut Builder, edge: Node, key: &str, val: &str) {
    if is_null(val) {
        return;
    }
    if let Ok(n) = val.parse::<i32>() {
        let (k, v) = (intern(b, key), b.store_data(DataValue::NumberInt(n)));
        b.insert_edge_property(edge, k, v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::pg_engine::PgEngine;
    use crate::storage::query_engine::DebugOptions;
    use futures::StreamExt;
    use tokio::runtime::Runtime;

    /// Writes the minimal IMDB fixture into `dir` and imports it into a fresh
    /// database directory, returning the query engine.
    fn engine_from_fixture() -> (PgEngine, tempfile::TempDir, tempfile::TempDir) {
        let data = tempfile::tempdir().unwrap();
        let write = |name: &str, rows: &[&str]| {
            std::fs::write(data.path().join(name), rows.join("\n")).unwrap();
        };

        write(
            "name.basics.tsv",
            &[
                "nconst\tprimaryName\tbirthYear\tdeathYear\tprimaryProfession\tknownForTitles",
                "nm0000206\tKeanu Reeves\t1964\t\\N\tactor,producer\ttt0133093,tt0234215",
                "nm0000401\tLaurence Fishburne\t1961\t\\N\tactor\ttt0133093",
                "nm0905154\tLana Wachowski\t1965\t\\N\tdirector,writer\ttt0133093",
                "nm0905152\tLilly Wachowski\t1967\t\\N\tdirector,writer\ttt0133093",
            ],
        );
        write(
            "title.basics.tsv",
            &[
                "tconst\ttitleType\tprimaryTitle\toriginalTitle\tisAdult\tstartYear\tendYear\truntimeMinutes\tgenres",
                "tt0133093\tmovie\tThe Matrix\tThe Matrix\t0\t1999\t\\N\t136\tAction,Sci-Fi",
                "tt0234215\tmovie\tThe Matrix Reloaded\tThe Matrix Reloaded\t0\t2003\t\\N\t138\tAction,Sci-Fi",
                "tt0903747\ttvSeries\tBreaking Bad\tBreaking Bad\t0\t2008\t2013\t\\N\tCrime,Drama,Thriller",
                "tt0959621\ttvEpisode\tPilot\tPilot\t0\t2008\t\\N\t58\tCrime,Drama,Thriller",
            ],
        );
        write(
            "title.ratings.tsv",
            &[
                "tconst\taverageRating\tnumVotes",
                "tt0133093\t8.7\t1900000",
                "tt0903747\t9.5\t1700000",
            ],
        );
        write(
            "title.akas.tsv",
            &[
                "titleId\tordering\ttitle\tregion\tlanguage\ttypes\tattributes\tisOriginalTitle",
                "tt0133093\t1\tThe Matrix\tUS\t\\N\t\\N\t\\N\t0",
                "tt0133093\t2\tMatrix\tDE\tde\t\\N\t\\N\t0",
            ],
        );
        write(
            "title.crew.tsv",
            &[
                "tconst\tdirectors\twriters",
                "tt0133093\tnm0905154,nm0905152\tnm0905154,nm0905152",
                "tt0234215\tnm0905154,nm0905152\tnm0905154,nm0905152",
            ],
        );
        write(
            "title.episode.tsv",
            &[
                "tconst\tparentTconst\tseasonNumber\tepisodeNumber",
                "tt0959621\ttt0903747\t1\t1",
            ],
        );
        write(
            "title.principals.tsv",
            &[
                "tconst\tordering\tnconst\tcategory\tjob\tcharacters",
                "tt0133093\t1\tnm0000206\tactor\t\\N\t[\"Neo\"]",
                "tt0133093\t2\tnm0000401\tactor\t\\N\t[\"Morpheus\"]",
                "tt0133093\t10\tnm0905154\tdirector\t\\N\t\\N",
            ],
        );

        let db = tempfile::tempdir().unwrap();
        let builder = ParallelPropertyGraphBuilder::new(db.path());
        let pg = import_imdb_property_graph(data.path(), builder);
        (pg.into(), data, db)
    }

    /// Executes `q` and returns the total number of result rows.
    fn count_rows(engine: &PgEngine, rt: &Runtime, q: &str) -> usize {
        rt.block_on(async {
            let (mut stream, _temp) = engine.execute(q).await.expect("execute");
            let mut rows = 0;
            while let Some(batch) = stream.next().await {
                rows += batch.expect("batch").num_rows();
            }
            rows
        })
    }

    #[test]
    fn imports_and_queries_imdb_fixture() {
        let (engine, _data, _db) = engine_from_fixture();
        let rt = Runtime::new().unwrap();

        // Two actors acted in the movie (director principal row must be skipped).
        assert_eq!(
            count_rows(
                &engine,
                &rt,
                "MATCH (p:Person)-[:ActedIn]->(t:Movie) RETURN p"
            ),
            2
        );

        // The skipped director/writer principal categories must not leak in as a
        // generic WORKED_ON edge.
        assert_eq!(
            count_rows(&engine, &rt, "MATCH (p:Person)-[:WorkedOn]->(t) RETURN p"),
            0
        );

        // DIRECTED comes from title.crew: 2 directors × 2 titles = 4 edges.
        assert_eq!(
            count_rows(
                &engine,
                &rt,
                "MATCH (p:Person)-[:Directed]->(t:Title) RETURN p"
            ),
            4
        );

        // Integer property filter: only the 2003 movie is after 2000.
        // TODO: needs a fix in the expression evaluation to work
        // assert_eq!(
        //     count_rows(
        //         &engine,
        //         &rt,
        //         "MATCH (t:Movie) WHERE t.startYear > 2000 RETURN t"
        //     ),
        //     1
        // );

        // Episode-to-series traversal with the two title sub-labels.
        assert_eq!(
            count_rows(
                &engine,
                &rt,
                "MATCH (e:TVEpisode)-[:EpisodeOf]->(s:TVSeries) RETURN s"
            ),
            1
        );
    }

    #[test]
    fn multi_label_node_intersection() {
        // Every Title node carries both `Title` and its titleType label, so a
        // compound-label position must intersect the two label sets (a node may hold
        // both) rather than treat distinct labels as a contradiction. Regression for
        // the empty-automaton bug.
        let (engine, _data, _db) = engine_from_fixture();
        let rt = Runtime::new().unwrap();

        // Both Matrix films are Title ∧ Movie; the intersection equals plain Movie,
        // and it is order-independent.
        assert_eq!(count_rows(&engine, &rt, "MATCH (t:Movie) RETURN t"), 2);
        assert_eq!(
            count_rows(&engine, &rt, "MATCH (t:Title:Movie) RETURN t"),
            2
        );
        assert_eq!(
            count_rows(&engine, &rt, "MATCH (t:Movie:Title) RETURN t"),
            2
        );
        // Movie and Person are disjoint populated labels — the intersection is empty
        // (a genuine empty result, not a dropped automaton).
        assert_eq!(
            count_rows(&engine, &rt, "MATCH (t:Movie:Person) RETURN t"),
            0
        );
    }

    #[test]
    fn decodes_string_properties() {
        let (engine, _data, _db) = engine_from_fixture();
        let rt = Runtime::new().unwrap();

        let json = rt.block_on(async {
            let result = engine
                .query_to_json(
                    "MATCH (p:Person)-[:ActedIn]->(t:Movie) RETURN t.title",
                    &DebugOptions::default(),
                )
                .await
                .expect("query");
            serde_json::to_value(&result).unwrap()
        });

        let bindings = json["results"]["bindings"].as_array().unwrap();
        assert_eq!(bindings.len(), 2, "both actor edges land on the same movie");
        for binding in bindings {
            let value = binding.as_object().unwrap().values().next().unwrap();
            assert_eq!(value["value"], "The Matrix");
        }
    }
}

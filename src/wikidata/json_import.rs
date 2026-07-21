//! A parser for wikidata dumps in json format. The parser loosely follows the wikidata rdf dump format.

use crate::file_vec::FileVec;
use crate::storage::builder::PropertyGraphBuilder;
use crate::storage::data_types::DataValue;
use crate::storage::node::{DataStore, Node, wikidataidp_to_novalue};
use crate::storage::property_graph::PropertyGraph;
use crate::storage::property_graph::builder::ParallelPropertyGraphBuilder;
use crate::wikidata::json_data;
use crate::wikidata::json_data::WikidataItem;
use rayon::iter::{ParallelBridge, ParallelIterator};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, stdin};
use std::ops::DerefMut;
use std::path::Path;
use thread_local::ThreadLocal;

/// High-level builder interface for importing Wikidata items.
///
/// Every method maps one Wikidata concept (label, claim, qualifier, …) to the
/// concrete edges or properties stored in the underlying database.
trait WikiDataBuilder: DataStore {
    /// Sets the `label` node property of `s` to the already-resolved `value` node.
    ///
    /// The value is chosen by [`select_label_value`] from the item's labels and the
    /// configured language priority list.
    fn insert_label(&mut self, s: Node, value: Node);
    /// Inserts a claim with subject `s`, predicate `p` (wdt:P…), and object `o`.
    ///
    /// If `wds_id` is `Some`, creates a wikidata statement node and inserts the
    /// reified edges (`p:P…` and `ps:P…`), returning that node. If `wds_id` is
    /// `None`, only the direct `wdt:P…` edge (when `truthy`) is inserted and
    /// `Node::NULL` is returned. If `truthy` is `true` the direct `wdt:P…` edge
    /// is always inserted regardless of `wds_id`.
    fn insert_claim(
        &mut self,
        s: Node,
        p: Node,
        o: Node,
        wds_id: Option<&str>,
        truthy: bool,
    ) -> Node;
    /// Inserts a `novalue` claim for subject `s` and predicate `p` (wdt:P…).
    ///
    /// Emits a `rdf:type wdno:P…` assertion instead of a value object. If `truthy`
    /// is `true`, the direct `s rdf:type wdno:P…` edge is inserted. If `wds_id` is
    /// `Some`, the reified statement (`p:P…` link plus `wds rdf:type wdno:P…`) is
    /// created and the statement node returned; otherwise `Node::NULL` is returned.
    fn insert_novalue(&mut self, s: Node, p: Node, wds_id: Option<&str>, truthy: bool) -> Node;
    /// Inserts a qualifier triple `(wds, p, o)` for an existing statement node.
    fn insert_qualifier(&mut self, wds: Node, p: Node, o: Node);
}

/// Wraps a [`PropertyGraphBuilder`] and adapts it to the [`WikiDataBuilder`] interface.
///
/// Use this adapter to import Wikidata items into a property graph storage backend via
/// [`import_property_graph_parallel`].
///
/// The second field is `truthy_only`: when `true`, only truthy statements
/// (best-rank, non-deprecated) are materialized as edges.
pub struct PropertyGraphWikiData<B>(pub B, pub bool);

impl<B: PropertyGraphBuilder> DataStore for PropertyGraphWikiData<B> {
    fn get_string_storage(&self) -> &impl crate::ext_string::StringStorage {
        self.0.get_string_storage()
    }
}

impl<B: PropertyGraphBuilder> WikiDataBuilder for PropertyGraphWikiData<B> {
    fn insert_label(&mut self, s: Node, value: Node) {
        let key = self.0.store_data(DataValue::String("label".to_owned()));
        self.0.insert_node_property(s, key, value);
    }

    fn insert_claim(
        &mut self,
        s: Node,
        p: Node,
        o: Node,
        _wds_id: Option<&str>,
        truthy: bool,
    ) -> Node {
        // In truthy-only mode, only best-rank non-deprecated statements become edges.
        if truthy || !self.1 {
            self.0.insert_edge(s, p, o)
        } else {
            Node::NULL
        }
    }

    fn insert_novalue(&mut self, s: Node, p: Node, _wds_id: Option<&str>, truthy: bool) -> Node {
        // A "no value" snak has no target, so represent it as a node label.
        if truthy || !self.1 {
            self.0.insert_node_label(s, wikidataidp_to_novalue(p));
        }
        Node::NULL
    }

    fn insert_qualifier(&mut self, edge: Node, p: Node, o: Node) {
        // Qualifiers become key-value properties on the edge.
        self.0.insert_edge_property(edge, p, o);
    }
}

/// Parses the wikidata json dump at `filepath` (or stdin when `filepath` is `"-"`)
/// and builds a [`PropertyGraph`].
///
/// Each per-thread builder is wrapped in [`PropertyGraphWikiData`] so that
/// [`parse_line`] can drive the import through the [`WikiDataBuilder`] interface.
pub fn import_property_graph_parallel(
    filepath: &Path,
    builder: ParallelPropertyGraphBuilder,
    parser_config: ParserConfig,
    languages: &[String],
    truthy_only: bool,
) -> PropertyGraph {
    if filepath == Path::new("-") {
        let reader = BufReader::new(stdin());
        reader.lines().par_bridge().for_each_init(
            || PropertyGraphWikiData(builder.get_storage_builder(), truthy_only),
            |b, line| parse_line(b, line.unwrap().as_bytes(), parser_config, languages),
        );
    } else {
        let tl = ThreadLocal::new();
        // Safety: The file is not allowed to be changed during processing.
        let file_vec: FileVec<u8> = unsafe { FileVec::open_readonly(filepath) };
        file_vec
            .as_ref()
            .par_split(|&c| c == b'\n')
            .for_each(|line| {
                let b = tl.get_or(|| {
                    RefCell::new(PropertyGraphWikiData(
                        builder.get_storage_builder(),
                        truthy_only,
                    ))
                });
                parse_line(b.borrow_mut().deref_mut(), line, parser_config, languages);
            });
    }

    builder.finalize()
}

/// Parses a single line of the json document describing a single wikidata item.
/// This method ignores lines with just one symbol and a trailing comm if present.
/// Thus, it can be called directly on a line of the json-dump.
fn parse_line<B: WikiDataBuilder>(
    builder: &mut B,
    line: &[u8],
    parser_config: ParserConfig,
    languages: &[String],
) {
    if line.len() <= 1 {
        return;
    }
    let new_len = if line.ends_with(b",") {
        line.len() - 1
    } else {
        line.len()
    };
    let item = match serde_json::from_slice::<WikidataItem>(&line[0..new_len]) {
        Ok(x) => x,
        Err(e) => {
            println!("Error parsing: {e}\n{}", String::from_utf8_lossy(line));
            return;
        }
    };

    let current = builder.store_data(json_data::str_to_wikidataid(item.id));

    // Every item gets a single, queryable `label` node property. Descriptions and
    // aliases are intentionally not stored: they were previously edges keyed by
    // language and could not be queried anyway.
    let label_value = select_label_value(builder, current, &item.labels, languages);
    builder.insert_label(current, label_value);

    // Statements are grouped per property so the best rank can be determined within
    // each group: only best-rank, non-deprecated statements get a truthy `wdt:` edge.
    for (_, claim_vec) in item.claims {
        let best = claim_vec
            .iter()
            .map(|c| rank_ordinal(&c.rank))
            .max()
            .unwrap_or(1);
        for claim in claim_vec {
            let truthy = rank_ordinal(&claim.rank) == best && claim.rank != "deprecated";
            let wdt = builder.store_data(json_data::str_to_wikidataid(
                claim.mainsnak.property.clone(),
            ));
            // In json there is a "$" delimiter between the entity id and the claim id. However, the
            // query service expects a "-" as delimiter.
            let claim_id = claim.id.replace('$', "-");
            // NoWds never materializes statement nodes, so no qualifiers either.
            let wds_id = match parser_config {
                ParserConfig::NoWds => None,
                _ => Some(claim_id.as_str()),
            };

            let wds = match claim.mainsnak.snaktype {
                json_data::SnakType::Value => {
                    let o = builder.store_data(json_data::get_datavalue(claim.mainsnak));
                    builder.insert_claim(current, wdt, o, wds_id, truthy)
                }
                json_data::SnakType::Somevalue => {
                    let o = builder.store_data(DataValue::Bnode(bnode_id(claim_id.as_str())));
                    builder.insert_claim(current, wdt, o, wds_id, truthy)
                }
                json_data::SnakType::Novalue => {
                    builder.insert_novalue(current, wdt, wds_id, truthy)
                }
            };

            // A skipped claim (e.g. non-truthy in truthy-only mode, or a novalue snak)
            // returns Node::NULL; don't attach its qualifiers to a NULL edge.
            if wds != Node::NULL && matches!(parser_config, ParserConfig::WdsWithQualifiers) {
                for (p_str, o_vec) in claim.qualifiers {
                    let p = builder.store_data(json_data::str_to_wikidataid(p_str));
                    for (idx, snak) in o_vec.into_iter().enumerate() {
                        match snak.snaktype {
                            json_data::SnakType::Value => {
                                let o = builder.store_data(json_data::get_datavalue(snak));
                                builder.insert_qualifier(wds, p, o);
                            }
                            json_data::SnakType::Somevalue => {
                                let o = builder.store_data(DataValue::Bnode(bnode_id((
                                    claim_id.as_str(),
                                    snak.property.as_str(),
                                    idx,
                                ))));
                                builder.insert_qualifier(wds, p, o);
                            }
                            // A novalue qualifier has no clean edge shape; skip it.
                            json_data::SnakType::Novalue => {}
                        }
                    }
                }
            }
        }
    }
}

/// Resolves the `label` property value for an item from its labels and the
/// language priority list.
///
/// The first language in `languages` for which the item has a label wins. If none
/// of the listed languages match, any available label is used (JSON order). If the
/// item has no labels at all, the id node itself is returned (it decodes to e.g.
/// `Q42`).
fn select_label_value<B: WikiDataBuilder>(
    builder: &mut B,
    id: Node,
    labels: &[(String, json_data::LabDescEntry)],
    languages: &[String],
) -> Node {
    for lang in languages {
        if let Some((_, entry)) = labels.iter().find(|(l, _)| l == lang) {
            return builder.store_data(DataValue::String(entry.value.clone()));
        }
    }
    if let Some((_, entry)) = labels.first() {
        return builder.store_data(DataValue::String(entry.value.clone()));
    }
    id
}

/// Maps a Wikidata statement rank to an ordinal used to pick the best rank
/// (`preferred` > `normal` > `deprecated`). Unknown ranks are treated as `normal`.
fn rank_ordinal(rank: &str) -> u8 {
    match rank {
        "preferred" => 2,
        "deprecated" => 0,
        _ => 1,
    }
}

/// Mints a deterministic 56-bit blank-node id from a hashable key (e.g. the statement
/// id). Determinism avoids cross-thread coordination while keeping each `somevalue`
/// snak mapped to a stable, distinct blank node.
fn bnode_id(key: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    key.hash(&mut hasher);
    hasher.finish() & Node::VALUE_MASK
}

/// Options for the json parser
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParserConfig {
    /// Completely disable the construction of wikidata statement nodes.
    /// Without these nodes it is impossible to represent qualifiers. Therefore,
    /// they are also not generated.
    NoWds,
    /// Construct wikidata statement nodes and qualifiers
    WdsWithQualifiers,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::property_graph::builder::ParallelPropertyGraphBuilder;

    fn test_data_path() -> &'static Path {
        Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/operator-test-data.json"
        ))
    }

    fn snak_data_path() -> &'static Path {
        Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/snak-test-data.json"
        ))
    }

    #[test]
    fn property_graph_builder_smoke() {
        let dir = tempfile::tempdir().unwrap();
        let builder = ParallelPropertyGraphBuilder::new(dir.path());
        import_property_graph_parallel(
            test_data_path(),
            builder,
            ParserConfig::WdsWithQualifiers,
            &["en".to_owned()],
            false,
        );
    }

    /// Builds a property graph from the controlled snak fixture with the given
    /// truthy-only setting and returns the number of edges.
    fn snak_pg_edge_count(truthy_only: bool) -> usize {
        let dir = tempfile::tempdir().unwrap();
        let builder = ParallelPropertyGraphBuilder::new(dir.path());
        let graph = import_property_graph_parallel(
            snak_data_path(),
            builder,
            ParserConfig::WdsWithQualifiers,
            &["en".to_owned()],
            truthy_only,
        );
        graph.edges().columns[0].len()
    }

    #[test]
    fn property_graph_all_edges_keeps_every_rank() {
        // P10 has preferred + normal + deprecated (3), P20 two normal (2),
        // P30 one somevalue (1); P40 novalue becomes a node label, not an edge.
        assert_eq!(
            snak_pg_edge_count(false),
            6,
            "all-edges mode materializes every statement as an edge"
        );
    }

    #[test]
    fn property_graph_truthy_only_drops_non_best_rank() {
        // Only the preferred P10 statement survives (1), both best-rank P20 (2),
        // and the P30 somevalue (1) remain truthy.
        assert_eq!(
            snak_pg_edge_count(true),
            4,
            "truthy-only mode keeps only best-rank, non-deprecated edges"
        );
    }

    #[test]
    fn label_property_uses_language_priority_and_fallbacks() {
        use crate::storage::node::NodeConverter;
        use std::io::Write;

        // Q1: has both `de` and `en` -> priority `de` wins.
        // Q2: only `fr` (not in the priority list) -> any-label fallback.
        // Q3: no labels at all -> the id node itself.
        let fixture = r#"{"id":"Q1","type":"item","datatype":null,"labels":{"de":{"value":"Hallo"},"en":{"value":"Hello"}},"descriptions":{},"aliases":{},"claims":{}}
{"id":"Q2","type":"item","datatype":null,"labels":{"fr":{"value":"Bonjour"}},"descriptions":{},"aliases":{},"claims":{}}
{"id":"Q3","type":"item","datatype":null,"labels":{},"descriptions":{},"aliases":{},"claims":{}}"#;

        let src_dir = tempfile::tempdir().unwrap();
        let json_path = src_dir.path().join("labels.json");
        let mut file = std::fs::File::create(&json_path).unwrap();
        file.write_all(fixture.as_bytes()).unwrap();
        drop(file);

        let db_dir = tempfile::tempdir().unwrap();
        let builder = ParallelPropertyGraphBuilder::new(db_dir.path());
        let graph = import_property_graph_parallel(
            &json_path,
            builder,
            ParserConfig::WdsWithQualifiers,
            &["de".to_owned(), "en".to_owned()],
            false,
        );

        // No claims in the fixture: labels must be properties, not edges.
        assert_eq!(
            graph.edges().columns[0].len(),
            0,
            "labels must not be stored as edges"
        );

        // Collect node -> value for the `label` property.
        let label_key = graph.datavalue_to_node(&DataValue::String("label".to_owned()));
        let props = graph.node_properties();
        let mut label_of = std::collections::HashMap::new();
        for i in 0..props.columns[0].len() {
            if props.columns[1].values[i] == label_key {
                label_of.insert(props.columns[0].values[i], props.columns[2].values[i]);
            }
        }

        let q1 = graph.datavalue_to_node(&DataValue::WikidataidQ(1));
        let q2 = graph.datavalue_to_node(&DataValue::WikidataidQ(2));
        let q3 = graph.datavalue_to_node(&DataValue::WikidataidQ(3));

        assert_eq!(
            label_of.get(&q1).copied(),
            Some(graph.datavalue_to_node(&DataValue::String("Hallo".to_owned()))),
            "Q1: highest-priority language `de` wins"
        );
        assert_eq!(
            label_of.get(&q2).copied(),
            Some(graph.datavalue_to_node(&DataValue::String("Bonjour".to_owned()))),
            "Q2: no listed language, so any available label is used"
        );
        assert_eq!(
            label_of.get(&q3).copied(),
            Some(q3),
            "Q3: no labels at all, so the id node itself is the label"
        );
        assert_eq!(label_of.len(), 3, "exactly one label property per item");
    }
}

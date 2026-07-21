//! This module contains the definition of all data types that can be stored in the graph.
// We do not want this, but the EnumGroup macro triggers a warning that cannot be silenced otherwise.
#![allow(missing_docs)]

use crate::error::PathExtractorError;
use crate::storage::node::Node;
use enum_group::EnumGroup;
use enum_primitive_derive::Primitive;
use num_traits::Zero;
use ordered_float::{NotNan, OrderedFloat};
use regex::Regex;
use serde::Deserialize;
use serde::Serialize;
use std::sync::LazyLock;

/// DataValue contains all datatypes that can be stored in the database.
/// Most complex datatypes are encoded as strings. WikiData identifiers are encoded
/// as u64. Primitive types are encoded by the corresponding rust types.
#[derive(Clone, EnumGroup, Hash, PartialEq, Serialize, Deserialize)]
pub enum DataValue {
    /*
        String-based data types include: (general) Strings, external identifiers, URLs, monolingual text
        commons media, geographic shape, tabular data, mathematical expressions and musical notation.
    */
    /// WikiData item (`<http://www.wikidata.org/entity/Q{n}>`)
    #[groups(wikidata_identifier)]
    WikidataidQ(u64),
    /// WikiData direct predicate (`<http://www.wikidata.org/prop/direct/P{n}>`)
    #[groups(wikidata_identifier)]
    WikidataidP(u64),
    /// WikiData predicate (`<http://www.wikidata.org/prop/P{n}>`)
    #[groups(wikidata_identifier)]
    WikidataidPstmt(u64),
    /// WikiData predicate statement (`<http://www.wikidata.org/prop/statement/P{n}>`)
    #[groups(wikidata_identifier)]
    WikidataidPS(u64),
    /// WikiData lexeme (`<http://www.wikidata.org/entity/L{n}>`)
    #[groups(wikidata_identifier)]
    WikidataidL(u64),
    /// Wikidata statement node (`<http://www.wikidata.org/entity/statement/{id}>`)
    WikidataStmt(String),
    /// String literal
    String(String),
    /// Wikidata Identifier
    Identifier(String),
    /// IRI
    Url(String),
    /// Monolingual text consisting of a string and a language tag
    MonolinText(Box<MonolinText>),
    /// WikiData Media
    Media(String),
    /// WikiData GeoShape
    GeoShape(String),
    /// WikiData Tabular
    Tabular(String),
    /// Mathematical Expression
    MathExp(String),
    /// Musical Notation
    MusicNotation(String),
    /// WikiData Quantity
    Quantity(Box<Quantity>),
    /// WikiData Time
    Time(Time),
    /// Coordinate with precision and globe
    Coord(Coord),
    /// rdfs:label, but with the language tag included
    Label(String), //store the language codes as str
    /// scheme:description, but with the language tag included
    Description(String),
    /// skos:altLabel, but with the language tag included
    Alias(String),
    /// Null data. This is used to encode unbound variables.
    Null(),
    /// xsd:integer
    #[groups(numeric)]
    NumberInt(i32),
    /// xsd:float
    #[groups(numeric)]
    NumberFloat(OrderedFloat<f32>),
    /// xsd:boolean
    Boolean(bool),
    /// Anonymous edge ID in a property graph.  The value is a 56-bit counter
    /// assigned at build time; no IRI or string representation exists for it.
    AnonymousEdge(u64),
    /// RDF blank node, used as the object of a `somevalue` snak. The value is an
    /// opaque 56-bit identifier; no IRI or string representation exists for it.
    Bnode(u64),
    /// WikiData "no value" class (`<http://www.wikidata.org/prop/novalue/P{n}>`),
    /// used as the object of the `rdf:type` assertion emitted for `novalue` snaks.
    #[groups(wikidata_identifier)]
    WikidataidNovalue(u64),
    /// WikiData qualifier predicate (`<http://www.wikidata.org/prop/qualifier/P{n}>`).
    #[groups(wikidata_identifier)]
    WikidataidPQ(u64),
    /// Sentinel for a value that could not be decoded — e.g. a corrupt node or
    /// a failed expression evaluation. The message is surfaced to the user via
    /// [`get_rdf_value`](DataValue::get_rdf_value) and the value encodes back to
    /// a [`NodeType::Err`](crate::storage::node::NodeType::Err) node.
    Error(String),
}

impl std::fmt::Debug for DataValue {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::WikidataidQ(arg0) => write!(f, "wd:Q{arg0}"),
            Self::WikidataidP(arg0) => write!(f, "wdt:P{arg0}"),
            Self::WikidataidPS(arg0) => write!(f, "ps:P{arg0}"),
            Self::WikidataidL(arg0) => write!(f, "wd:L{arg0}"),
            Self::String(arg0) => write!(f, "\"{arg0}\""),
            Self::Identifier(arg0) => write!(f, "DataValue::Identifier(\"{arg0}\")"),
            Self::Url(arg0) => write!(f, "<{arg0}>"),
            Self::MonolinText(arg0) => write!(f, "DataValue::MonolinText({arg0:?})"),
            Self::Media(arg0) => write!(f, "DataValue::Media(\"{arg0}\")"),
            Self::GeoShape(arg0) => write!(f, "DataValue::GeoShape(\"{arg0}\")"),
            Self::Tabular(arg0) => write!(f, "DataValue::Tabular(\"{arg0}\")"),
            Self::MathExp(arg0) => write!(f, "DataValue::MathExp(\"{arg0}\")"),
            Self::MusicNotation(arg0) => write!(f, "DataValue::MusicNotation(\"{arg0}\")"),
            Self::Quantity(arg0) => write!(f, "DataValue::Quantity({arg0})"),
            Self::Time(arg0) => write!(f, "DataValue::Time({arg0:?})"),
            Self::Coord(arg0) => write!(f, "DataValue::Coord({arg0:?})"),
            Self::Label(arg0) => write!(f, "DataValue::Label(\"{arg0}\")"),
            Self::Description(arg0) => write!(f, "DataValue::Description(\"{arg0}\")"),
            Self::Alias(arg0) => write!(f, "DataValue::Alias(\"{arg0}\")"),
            Self::Null() => write!(f, "DataValue::Null"),
            Self::NumberInt(arg0) => write!(f, "DataValue::NumberInt({arg0})"),
            Self::NumberFloat(arg0) => write!(f, "DataValue::NumberFloat({arg0})"),
            Self::Boolean(arg0) => write!(f, "DataValue::Boolean({arg0})"),
            Self::WikidataStmt(arg0) => write!(f, "wds:{arg0}"),
            Self::WikidataidPstmt(arg0) => write!(f, "p:P{arg0}"),
            Self::AnonymousEdge(arg0) => write!(f, "edge#{arg0}"),
            Self::Bnode(arg0) => write!(f, "_:b{arg0}"),
            Self::WikidataidNovalue(arg0) => write!(f, "wdno:P{arg0}"),
            Self::WikidataidPQ(arg0) => write!(f, "pq:P{arg0}"),
            Self::Error(arg0) => write!(f, "DataValue::Error({arg0})"),
        }
    }
}

/// Repersents an rdf type
#[derive(PartialEq)]
pub enum RDFType {
    /// IRIs
    Uri,
    /// rdf literal. This can be a string, a string with a language tag, an xsd:String, or a literal with a type annotation
    Literal,
    /// a blank node
    BNode,
}

impl From<RDFType> for &str {
    fn from(value: RDFType) -> Self {
        match value {
            RDFType::Uri => "uri",
            RDFType::Literal => "literal",
            RDFType::BNode => "bnode",
        }
    }
}

impl From<RDFType> for String {
    fn from(value: RDFType) -> Self {
        let str: &str = value.into();
        str.into()
    }
}

/// Validates that a parsed `Q`/`P` label id fits in a [`Node`]'s 56-bit value
/// field, so the later [`from_wikidata_id`](crate::storage::node::from_wikidata_id)
/// conversion cannot panic. Returns [`PathExtractorError::BadQuery`] otherwise.
fn checked_wikidata_id(id: u64, label: &str) -> Result<u64, PathExtractorError> {
    if id > Node::VALUE_MASK {
        return Err(PathExtractorError::BadQuery(format!(
            "Wikidata id in label '{label}' exceeds the maximum encodable id ({}).",
            Node::VALUE_MASK
        )));
    }
    Ok(id)
}

impl DataValue {
    /// Resolves a GQL label name to a [`DataValue`].
    ///
    /// `P{n}` / `Q{n}` map to the corresponding Wikidata property / item id;
    /// every other name becomes a plain [`String`](DataValue::String) label.
    ///
    /// Returns [`PathExtractorError::BadQuery`] when a `P`/`Q` id is too large to be
    /// encoded in a [`Node`] (it must fit in the low 56 bits).
    pub fn from_gql_label(name: &str) -> Result<DataValue, PathExtractorError> {
        if let Some(num) = name.strip_prefix('P').and_then(|s| s.parse::<u64>().ok()) {
            Ok(DataValue::WikidataidP(checked_wikidata_id(num, name)?))
        } else if let Some(num) = name.strip_prefix('Q').and_then(|s| s.parse::<u64>().ok()) {
            Ok(DataValue::WikidataidQ(checked_wikidata_id(num, name)?))
        } else {
            Ok(DataValue::String(name.to_owned()))
        }
    }

    /// Returns the [RDFType] of the data.
    pub fn get_rdf_type(&self) -> RDFType {
        match self {
            DataValue::WikidataidP { .. }
            | DataValue::WikidataidPS { .. }
            | DataValue::WikidataidPstmt { .. }
            | DataValue::WikidataidL { .. }
            | DataValue::WikidataidQ { .. }
            | DataValue::WikidataStmt { .. }
            | DataValue::WikidataidNovalue { .. }
            | DataValue::WikidataidPQ { .. }
            | DataValue::Url { .. } => RDFType::Uri,
            DataValue::AnonymousEdge(_) | DataValue::Bnode(_) => RDFType::BNode,
            _ => RDFType::Literal,
        }
    }

    /// Returns the value of the data. IRIs are returned as
    /// strings without <>. This is mainly used to convert
    /// a result to json.
    pub fn get_rdf_value(&self) -> String {
        match self {
            DataValue::WikidataidQ(number) => {
                let str_form = format!("http://www.wikidata.org/entity/Q{number}");
                str_form
            }
            DataValue::WikidataidP(number) => {
                let str_form = format!("http://www.wikidata.org/prop/direct/P{number}");
                str_form
            }
            DataValue::WikidataidPstmt(number) => {
                let str_form = format!("http://www.wikidata.org/prop/P{number}");
                str_form
            }
            DataValue::WikidataidPS(number) => {
                let str_form = format!("http://www.wikidata.org/prop/statement/P{number}");
                str_form
            }
            DataValue::WikidataidL(number) => {
                let str_form = format!("http://www.wikidata.org/entity/L{number}");
                str_form
            }
            DataValue::Coord(inputval) => {
                let str_form = format!("Point({} {})", inputval.longitude, inputval.latitude);
                str_form
            }
            DataValue::MonolinText(inputval) => inputval.text.clone().to_owned(),
            DataValue::Media(inputval) => {
                let str_form = format!(
                    "http://commons.wikimedia.org/wiki/Special:FilePath/{}",
                    inputval.as_str()
                );
                str_form
            }
            DataValue::GeoShape(inputval) => {
                let str_form = format!(
                    "http://commons.wikimedia.org/data/main/{}",
                    inputval.as_str()
                );
                str_form
            }
            DataValue::Tabular(inputval) => {
                let str_form = format!(
                    "http://commons.wikimedia.org/data/main/{}",
                    inputval.as_str()
                );
                str_form
            }
            DataValue::Quantity(inputval) => {
                let str_form = ignore_leading_plus_sign(&inputval.amount);
                str_form.to_owned()
            }
            DataValue::Time(inputval) => {
                let str_form = format!(
                    "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
                    inputval.year,
                    inputval.month,
                    inputval.day,
                    inputval.hour,
                    inputval.minute,
                    inputval.second
                );
                str_form
            }
            DataValue::MathExp(this_string) => this_string.clone().to_owned(),
            DataValue::Alias(inputval) => {
                let str_form = format!("Alias: {inputval}");
                str_form
            }
            DataValue::Label(inputval) => {
                let str_form = format!("Label: {inputval}");
                str_form
            }
            DataValue::Description(inputval) => {
                let str_form = format!("Description: {inputval}");
                str_form
            }
            DataValue::NumberInt(inputval) => {
                let str_form = format!("{inputval}");
                str_form
            }
            DataValue::NumberFloat(inputval) => {
                let str_form = format!("{inputval}");
                str_form
            }
            DataValue::Boolean(inputval) => inputval.to_string(),
            DataValue::WikidataStmt(inputval) => {
                let str_form = format!("http://www.wikidata.org/entity/statement/{inputval}");
                str_form
            }
            DataValue::String(this_string)
            | DataValue::Identifier(this_string)
            | DataValue::Url(this_string)
            | DataValue::MusicNotation(this_string) => this_string.clone().to_owned(),
            DataValue::AnonymousEdge(n) => format!("_:e{n}"),
            DataValue::Bnode(n) => format!("_:b{n}"),
            DataValue::WikidataidNovalue(number) => {
                format!("http://www.wikidata.org/prop/novalue/P{number}")
            }
            DataValue::WikidataidPQ(number) => {
                format!("http://www.wikidata.org/prop/qualifier/P{number}")
            }
            DataValue::Error(message) => message.clone(),
            _ =>
            // temporarily return Null and WikidataidPstmt's value "Not Implemented"
            {
                "Not Implemented!".into()
            }
        }
    }

    /// Returns the language tag, if available.
    pub fn get_lang(&self) -> Option<String> {
        match self {
            DataValue::MonolinText(text) => Some(text.language.clone().to_owned()),
            _ => None,
        }
    }

    /// Returns the IRI of the datatype.
    pub fn get_datatype(&self) -> Option<String> {
        match self {
            DataValue::Coord(_inputval) => {
                Some("http://www.opengis.net/ont/geosparql#wktLiteral".into())
            }
            DataValue::Quantity(_inputval) => {
                Some("http://www.w3.org/2001/XMLSchema#decimal".into())
            }
            DataValue::Time(_inputval) => Some("http://www.w3.org/2001/XMLSchema#dateTime".into()),
            DataValue::MathExp(_inputval) => Some("http://www.w3.org/1998/Math/MathML".into()),
            DataValue::NumberInt(_inputval) => {
                Some("http://www.w3.org/2001/XMLSchema#integer".into())
            }
            DataValue::NumberFloat(_inputval) => {
                Some("http://www.w3.org/2001/XMLSchema#decimal".into())
            }
            DataValue::Boolean(_inputval) => {
                Some("http://www.w3.org/2001/XMLSchema#boolean".into())
            }
            // temporarily return None as other types' datatype
            _ => None,
        }
    }

    /// Returns the effective Boolean value.
    pub fn to_effective_boolean(&self) -> Option<bool> {
        match self {
            &DataValue::Boolean(b) => Some(b),
            DataValue::String(str) => Some(!str.is_empty()),
            &DataValue::NumberInt(i) => Some(!i.is_zero()),
            &DataValue::NumberFloat(f) => Some(!(f.is_zero() || f.is_nan())),
            _ => None,
        }
    }

    /// Constructs a [DataValue] from a given IRI. [DataValue::Url] is
    /// only used as fallback.
    pub fn from_iri(input: &str) -> DataValue {
        let re_item = Regex::new(r"^http://www.wikidata.org/entity/Q(\d+)").unwrap();
        if let Some(caps) = re_item.captures(input) {
            return DataValue::WikidataidQ(
                str::parse::<u64>(caps.get(1).unwrap().as_str()).unwrap(),
            );
        }

        let re_item = Regex::new(r"^http://www.wikidata.org/entity/L(\d+)").unwrap();
        if let Some(caps) = re_item.captures(input) {
            return DataValue::WikidataidL(
                str::parse::<u64>(caps.get(1).unwrap().as_str()).unwrap(),
            );
        }

        let re_direct_prop = Regex::new(r"^http://www.wikidata.org/prop/direct/P(\d+)").unwrap();
        if let Some(caps) = re_direct_prop.captures(input) {
            return DataValue::WikidataidP(
                str::parse::<u64>(caps.get(1).unwrap().as_str()).unwrap(),
            );
        }

        let re_statement_prop =
            Regex::new(r"^http://www.wikidata.org/prop/statement/P(\d+)").unwrap();
        if let Some(caps) = re_statement_prop.captures(input) {
            return DataValue::WikidataidPS(
                str::parse::<u64>(caps.get(1).unwrap().as_str()).unwrap(),
            );
        }

        let re_novalue_prop = Regex::new(r"^http://www.wikidata.org/prop/novalue/P(\d+)").unwrap();
        if let Some(caps) = re_novalue_prop.captures(input) {
            return DataValue::WikidataidNovalue(
                str::parse::<u64>(caps.get(1).unwrap().as_str()).unwrap(),
            );
        }

        let re_qualifier_prop =
            Regex::new(r"^http://www.wikidata.org/prop/qualifier/P(\d+)").unwrap();
        if let Some(caps) = re_qualifier_prop.captures(input) {
            return DataValue::WikidataidPQ(
                str::parse::<u64>(caps.get(1).unwrap().as_str()).unwrap(),
            );
        }

        let re_stat_prop = Regex::new(r"http://www.wikidata.org/prop/P(\d+)").unwrap();
        if let Some(caps) = re_stat_prop.captures(input) {
            return DataValue::WikidataidPstmt(
                str::parse::<u64>(caps.get(1).unwrap().as_str()).unwrap(),
            );
        }

        let re_stat = Regex::new(r"http://www.wikidata.org/entity/statement/(.*)").unwrap();
        if let Some(caps) = re_stat.captures(input) {
            let stmt_id = caps.get(1).unwrap().as_str().to_owned().replace('$', "-");
            return DataValue::WikidataStmt(stmt_id);
        }
        // else
        DataValue::Url(input.to_owned())
    }

    /// Creates a [DataValue] from an rdf literal.
    pub fn from_rdf_literal(input: &str) -> DataValue {
        //input number example: "10"^^http://www.w3.org/2001/XMLSchema#integer
        //input string example: "this is a string"

        let input = &input[1..]; //removes first "
        let index = input.find('"');

        match index {
            Some(value) => {
                let (literal, rest) = input.split_at(value);

                if rest.contains("integer") {
                    let int = literal.parse::<i32>();
                    match int {
                        Ok(value) => return DataValue::NumberInt(value),
                        Err(_) => return DataValue::Null(),
                    }
                }

                if rest.contains("decimal") {
                    let float = literal.parse::<f32>();
                    match float {
                        Ok(value) => return DataValue::NumberFloat(value.into()),
                        Err(_) => return DataValue::Null(),
                    }
                }

                if rest.contains("boolean") {
                    let boolean = literal.parse::<bool>();
                    match boolean {
                        Ok(value) => return DataValue::Boolean(value),
                        Err(_) => return DataValue::Null(),
                    }
                }

                if rest.contains("wktLiteral") {
                    return Coord::from_wkt_literal(literal)
                        .map_or_else(DataValue::Null, DataValue::Coord);
                }

                if rest.contains('@') {
                    let text: String = literal.to_string();
                    let language: String = rest[2..].to_string();
                    return DataValue::MonolinText(Box::new(MonolinText { text, language }));
                }

                // Explicitly allow the creation of null values in the query to be able
                // to search for erroneos null values in the data.
                if rest.contains("NULL") {
                    return DataValue::Null();
                }

                if rest.eq("\"") {
                    //string
                    let string: String = literal.to_string();
                    return DataValue::String(string);
                }

                DataValue::Null()
            }
            None => DataValue::Null(),
        }
    }

    /// Converts a given DataValue::String to a DataValue::MonolinText.
    /// Returns DataValue::Null if input is of different variant.
    pub fn string_to_monolin_string(self, language: String) -> Self {
        if let DataValue::String(text) = self {
            DataValue::MonolinText(Box::new(MonolinText { text, language }))
        } else {
            DataValue::Null()
        }
    }
}

/// auxiliary function for conversion of Quantity datatypes to JsonObject structs
fn ignore_leading_plus_sign(inputstring: &str) -> String {
    let first = inputstring.chars().next();
    if first == Some('+') {
        inputstring[1..].into()
    } else {
        inputstring.to_owned()
    }
}

impl From<bool> for DataValue {
    fn from(value: bool) -> Self {
        DataValue::Boolean(value)
    }
}

use std::cmp::Ordering;

impl DataValue {
    /// Returns a number for a type that is used in the total order
    fn type_to_int(&self) -> u8 {
        /*
            This function defines an order between different datatypes and is being used by DataValue::cmp().
            This ordering is subject to change.
        */
        match self {
            // unbound variables occur first
            DataValue::Null() => 0,
            // IRIs follow second
            DataValue::Description(_) => 1,
            DataValue::Label(_) => 2,
            DataValue::Alias(_) => 3,
            DataValue::WikidataidL(_) => 4,
            DataValue::WikidataidQ(_) => 5,
            DataValue::WikidataStmt(_) => 6,
            DataValue::WikidataidPstmt(_) => 7,
            DataValue::WikidataidP(_) => 8,
            DataValue::WikidataidPS(_) => 8,
            DataValue::Url(_) => 10,
            // literals are last
            DataValue::String(_) => 11,
            DataValue::Identifier(_) => 12,
            DataValue::MonolinText(_) => 13,
            DataValue::Media(_) => 14,
            DataValue::GeoShape(_) => 15,
            DataValue::Tabular(_) => 16,
            DataValue::MathExp(_) => 17,
            DataValue::MusicNotation(_) => 18,
            DataValue::Quantity(_) => 19,
            DataValue::Time(_) => 20,
            DataValue::Coord(_) => 21,
            DataValue::NumberInt(_) => 22,
            DataValue::NumberFloat(_) => 23,
            DataValue::Boolean(_) => 24,
            DataValue::AnonymousEdge(_) => 9,
            DataValue::Bnode(_) => 26,
            DataValue::WikidataidNovalue(_) => 27,
            DataValue::WikidataidPQ(_) => 28,
            DataValue::Error(_) => 25,
        }
    }
}

impl Ord for DataValue {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other, self.type_to_int(), other.type_to_int()) {
            (_, _, _, _) if self.is_wikidata_identifier() && other.is_wikidata_identifier() => {
                match (self, other) {
                    (DataValue::WikidataidL(x), DataValue::WikidataidL(y)) => x.cmp(y),
                    (DataValue::WikidataidP(x), DataValue::WikidataidP(y)) => x.cmp(y),
                    (DataValue::WikidataidQ(x), DataValue::WikidataidQ(y)) => x.cmp(y),
                    (DataValue::WikidataidPstmt(x), DataValue::WikidataidPstmt(y)) => x.cmp(y),
                    _ => self.get_rdf_value().cmp(&other.get_rdf_value()),
                }
            }
            (_, _, _, _) if self.is_numeric() && other.is_numeric() => match (self, other) {
                (DataValue::NumberInt(x), DataValue::NumberInt(y)) => x.cmp(y),
                (DataValue::NumberFloat(x), DataValue::NumberFloat(y)) => {
                    OrderedFloat(*x).cmp(&OrderedFloat(*y))
                }

                (DataValue::NumberFloat(x), DataValue::NumberInt(y)) => match x {
                    x if (f32::from(*x)) < i32::MIN as f32 => Ordering::Less,
                    x if (f32::from(*x)) > i32::MAX as f32 => Ordering::Greater,
                    _ => x.cmp(&(*y as f32).into()),
                },
                (DataValue::NumberInt(x), DataValue::NumberFloat(y)) => match y {
                    y if (f32::from(*y)) < i32::MIN as f32 => Ordering::Greater,
                    y if (f32::from(*y)) > i32::MAX as f32 => Ordering::Less,
                    _ => OrderedFloat(*x as f32).cmp(y),
                },
                _ => unreachable!(),
            },
            (_, _, self_type, other_type) if self_type > other_type => Ordering::Greater,
            (_, _, self_type, other_type) if self_type < other_type => Ordering::Less,
            (DataValue::String(self_string), DataValue::String(other_string), _, _) => {
                self_string.cmp(other_string)
            }
            (DataValue::Identifier(self_value), DataValue::Identifier(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::Url(self_value), DataValue::Url(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::Media(self_value), DataValue::Media(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::GeoShape(self_value), DataValue::GeoShape(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::Tabular(self_value), DataValue::Tabular(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::MathExp(self_value), DataValue::MathExp(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::MusicNotation(self_value), DataValue::MusicNotation(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::Time(self_value), DataValue::Time(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::Coord(self_value), DataValue::Coord(other_value), _, _) => {
                match self_value.partial_cmp(other_value) {
                    Some(ord) => ord,
                    None => Ordering::Equal,
                }
            }
            (DataValue::Label(self_value), DataValue::Label(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::Description(self_value), DataValue::Description(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::Alias(self_value), DataValue::Alias(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::Null(), &DataValue::Null(), _, _) => Ordering::Equal,
            (DataValue::Boolean(self_value), DataValue::Boolean(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::WikidataStmt(self_value), DataValue::WikidataStmt(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            (DataValue::AnonymousEdge(x), DataValue::AnonymousEdge(y), _, _) => x.cmp(y),
            (DataValue::Bnode(x), DataValue::Bnode(y), _, _) => x.cmp(y),
            (DataValue::Quantity(self_value), DataValue::Quantity(other_value), _, _) => {
                (*self_value).cmp(other_value)
            }
            (DataValue::MonolinText(self_value), DataValue::MonolinText(other_value), _, _) => {
                (*self_value).cmp(other_value)
            }
            (DataValue::Error(self_value), DataValue::Error(other_value), _, _) => {
                self_value.cmp(other_value)
            }
            _ => unreachable!(),
        }
    }
}

impl Eq for DataValue {}

impl PartialOrd for DataValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

use std::fmt::Display;
use std::fmt::Write;
use std::str::Split;

/// Fields: &str amount, Option<&str> upper_bound, Option<&str> lowerBound and Option<&str> unit
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, Ord, PartialOrd, Hash)]
#[serde(rename_all = "camelCase")]
pub struct Quantity {
    /// amount is a &str in the json file and can be bigger than a f64
    pub amount: String,
    /// unit of measurement
    pub unit: String,
    /// optional upper bound
    pub upper_bound: Option<String>,
    /// optional lower bound
    pub lower_bound: Option<String>,
}

impl Display for Quantity {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.amount)?;
        f.write_char(0x1f.into())?;
        f.write_str(&self.unit)?;
        if self.upper_bound.is_some() || self.lower_bound.is_some() {
            f.write_char(0x1f.into())?;
            f.write_str(self.lower_bound.as_ref().unwrap_or(&String::from("")))?;
            f.write_char(0x1f.into())?;
            f.write_str(self.upper_bound.as_ref().unwrap_or(&String::from("")))?;
        }

        Ok(())
    }
}

impl<'a> From<&'a str> for Quantity {
    fn from(qstr: &'a str) -> Quantity {
        let mut split: Split<char> = qstr.split(0x1fu8.into());
        let amount = split.next().unwrap().into();
        let unit = split.next().unwrap_or_default().into();
        let lower_bound = split.next().map(|s| s.into());
        let upper_bound = split.next().map(|s| s.into());

        Quantity {
            amount,
            unit,
            lower_bound,
            upper_bound,
        }
    }
}

/// WikiData time datatype with the time itself being split into its fields.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Ord, PartialOrd, Eq, Hash)]
#[allow(missing_docs)]
pub struct Time {
    pub year: i64,
    pub month: u8,
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
    pub before: u16,
    pub after: u16,
    /// The precision is a value from 0 to 14 inclusive that encodes how precise the time is.
    /// 14 means up to the second, 13 up to the minute, ..., 9 up to the year, ..., 6 up to the millenium, 3 up to one million years, 0 up to one billion years
    pub precision: u8,
    /// timezone encodes as difference in minutes to UTC.
    pub timezone: i16,
    /// Calendarmodel is one of Gregorian or Julian calendar or unspecified.
    pub calendarmodel: CalendarModel,
}

impl Time {
    /// returns date: yyyy/mm/dd
    pub fn get_date(&self) -> String {
        format!("{}/{}/{}", self.year, self.month, self.day)
    }
}

/// Represents an rdf literal with a language tag
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MonolinText {
    /// string
    pub text: String,
    /// language tag
    pub language: String,
}

impl<'a> From<&'a str> for MonolinText {
    fn from(qstr: &'a str) -> MonolinText {
        let mut split: Split<char> = qstr.split(0x1fu8.into());
        let text = split.next().unwrap().into();
        let language = split.next().unwrap().into();

        MonolinText { text, language }
    }
}

/// The calendar model identifies the calendar use by a date.
#[derive(
    Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord, Primitive, Hash,
)]
pub enum CalendarModel {
    /// Gregorian Calendar
    #[serde(alias = "http://www.wikidata.org/entity/Q1985727")]
    Gregorian = 0x1,
    /// Julian Calendar
    #[serde(alias = "http://www.wikidata.org/entity/Q1985786")]
    Julian = 0x2,
    /// The used calendar is not known or not relevant
    #[serde(other)]
    Unknown = 0x3,
}

/// Geographic coordinate
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, PartialOrd, Hash)]
pub struct Coord {
    /// latidude, on earth this uses WGS84 coordinates.
    pub latitude: NotNan<f32>,
    /// logitude, on earth this uses WGS84 coordinates.
    pub longitude: NotNan<f32>,
    /// Globe given as an IRI. Earth is wd:Q2. We only store the Q-id part of the IRI.
    pub globe: u64,
    /// Optional precision of the coordinate location.
    pub precision: Option<NotNan<f32>>,
}

impl Coord {
    /// returns latitude and longitude in a String format
    pub fn get_latitude_and_longitude(&self) -> String {
        format!("lat:{}, lon:{}", self.latitude, self.longitude)
    }

    /// Parses a `geo:wktLiteral` point, as written in the lexical form of the literal:
    /// `Point(<longitude> <latitude>)`, optionally prefixed by the IRI of the globe it
    /// refers to, e.g. `<http://www.wikidata.org/entity/Q111> Point(-49.2 -14.6)`.
    /// The globe defaults to Earth (`wd:Q2`).
    ///
    /// Returns `None` for anything else — a non-point geometry, a coordinate that is not a
    /// finite number, or a globe that is not a Wikidata item.
    pub fn from_wkt_literal(literal: &str) -> Option<Coord> {
        /// `[globe IRI] Point(longitude latitude)`
        static WKT_POINT: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"(?i)^\s*(?:<([^>]+)>\s*)?point\s*\(\s*(\S+)\s+(\S+)\s*\)\s*$").unwrap()
        });

        /// parses one coordinate component, rejecting NaN and the infinities
        fn component(text: &str) -> Option<NotNan<f32>> {
            let value = text.parse::<f32>().ok()?;
            NotNan::new(value).ok().filter(|value| value.is_finite())
        }

        let captures = WKT_POINT.captures(literal)?;

        let globe = match captures.get(1) {
            Some(iri) => match DataValue::from_iri(iri.as_str()) {
                DataValue::WikidataidQ(globe) => globe,
                _ => return None,
            },
            None => 2,
        };

        Some(Coord {
            longitude: component(&captures[2])?,
            latitude: component(&captures[3])?,
            globe,
            precision: None,
        })
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn boolean_cases() {
        assert!(DataValue::Boolean(true).to_effective_boolean() == Some(true));
        assert!(DataValue::Boolean(false).to_effective_boolean() == Some(false));
        assert!(DataValue::String("".into()).to_effective_boolean() == Some(false));
        assert!(DataValue::String("some".into()).to_effective_boolean() == Some(true));
        assert!(DataValue::NumberInt(0).to_effective_boolean() == Some(false));
        assert!(DataValue::NumberInt(1).to_effective_boolean() == Some(true));
        assert!(DataValue::NumberFloat(0.0.into()).to_effective_boolean() == Some(false));
        assert!(DataValue::NumberFloat(1.0.into()).to_effective_boolean() == Some(true));
        assert!(DataValue::NumberFloat(f32::NAN.into()).to_effective_boolean() == Some(false));
        assert!(
            DataValue::Media("some".into())
                .to_effective_boolean()
                .is_none()
        );
    }

    #[test]
    fn datavalues_comparable() {
        assert!(DataValue::WikidataidQ(12) == DataValue::WikidataidQ(12));
        assert!(DataValue::WikidataidQ(12) != DataValue::NumberInt(12));
        assert!(DataValue::WikidataidPstmt(12) == DataValue::WikidataidPstmt(12));
        assert!(DataValue::WikidataidPstmt(12) != DataValue::WikidataidPstmt(13));
        assert!(DataValue::WikidataidPstmt(12) != DataValue::WikidataidP(12));

        assert!(DataValue::Null() < DataValue::NumberInt(1));
        assert!(DataValue::NumberInt(3) > DataValue::NumberFloat(2.1.into()));
        assert!(DataValue::NumberInt(3) < DataValue::NumberFloat(4.0.into()));
        assert!(DataValue::WikidataidQ(12) < DataValue::WikidataidQ(42));

        assert!(DataValue::NumberInt(0) < DataValue::NumberFloat((i32::MAX as f32 + 1.0).into()));
        assert!(DataValue::NumberInt(0) > DataValue::NumberFloat((i32::MIN as f32 + 1.0).into()));
        assert!(DataValue::Null() < DataValue::WikidataidQ(1));

        assert!(DataValue::String("a".into()) < DataValue::String("b".into()));
    }

    #[test]
    fn convert_strings_to_datavalue() {
        let parsed = DataValue::from_iri("http://www.wikidata.org/entity/Q12");
        assert_eq!(parsed, DataValue::WikidataidQ(12));

        let parsed = DataValue::from_iri("http://www.wikidata.org/prop/direct/P13");
        assert_eq!(parsed, DataValue::WikidataidP(13));
        let parsed = DataValue::from_iri("http://www.wikidata.org/prop/P14");
        assert_eq!(parsed, DataValue::WikidataidPstmt(14));
        let parsed = DataValue::from_iri("http://www.wikidata.org/prop/statement/P16");
        assert_eq!(parsed, DataValue::WikidataidPS(16));

        let parsed = DataValue::from_iri("http://www.wikidata.org/entity/statement/15");
        assert_eq!(parsed, DataValue::WikidataStmt(String::from("15")));
    }

    #[test]
    fn parse_wkt_literal() {
        let berlin = |globe| Coord {
            latitude: NotNan::new(52.5).unwrap(),
            longitude: NotNan::new(13.4).unwrap(),
            globe,
            precision: None,
        };

        // the globe defaults to Earth, and may be given explicitly
        assert_eq!(Coord::from_wkt_literal("Point(13.4 52.5)"), Some(berlin(2)));
        assert_eq!(
            Coord::from_wkt_literal("<http://www.wikidata.org/entity/Q111> Point(13.4 52.5)"),
            Some(berlin(111))
        );
        // WKT keywords are case insensitive, and the whitespace is flexible
        assert_eq!(
            Coord::from_wkt_literal("  POINT ( 13.4  52.5 ) "),
            Some(berlin(2))
        );
        // negative coordinates
        assert_eq!(
            Coord::from_wkt_literal("Point(-49.2 -14.6)"),
            Some(Coord {
                latitude: NotNan::new(-14.6).unwrap(),
                longitude: NotNan::new(-49.2).unwrap(),
                globe: 2,
                precision: None,
            })
        );

        // anything that is not a point on a Wikidata globe is rejected rather than
        // silently coerced
        assert_eq!(Coord::from_wkt_literal("Polygon(13.4 52.5)"), None);
        assert_eq!(Coord::from_wkt_literal("Point(13.4)"), None);
        assert_eq!(Coord::from_wkt_literal("Point(13.4 52.5 7.0)"), None);
        assert_eq!(Coord::from_wkt_literal("Point(east north)"), None);
        assert_eq!(Coord::from_wkt_literal("Point(inf 52.5)"), None);
        assert_eq!(Coord::from_wkt_literal("Point(NaN 52.5)"), None);
        assert_eq!(Coord::from_wkt_literal("Point( )"), None);
        assert_eq!(
            Coord::from_wkt_literal("<http://example.org/mars> Point(13.4 52.5)"),
            None
        );
    }

    #[test]
    #[allow(clippy::approx_constant)]
    fn convert_from_rdf_literal() {
        assert_eq!(
            DataValue::from_rdf_literal("\"10\"^^http://www.w3.org/2001/XMLSchema#integer"),
            DataValue::NumberInt(10)
        );
        assert_eq!(
            DataValue::from_rdf_literal("\"3.14\"^^http://www.w3.org/2001/XMLSchema#decimal"),
            DataValue::NumberFloat(3.14.into())
        );
        assert_eq!(
            DataValue::from_rdf_literal("\"true\"^^http://www.w3.org/2001/XMLSchema#boolean"),
            DataValue::Boolean(true)
        );
        assert_eq!(
            DataValue::from_rdf_literal("\"Guten Morgen\"@de"),
            DataValue::MonolinText(Box::new(MonolinText {
                text: "Guten Morgen".to_string(),
                language: "de".to_string()
            }))
        );
        assert_eq!(
            DataValue::from_rdf_literal("\"Good Morning\"@en"),
            DataValue::MonolinText(Box::new(MonolinText {
                text: "Good Morning".to_string(),
                language: "en".to_string()
            }))
        );
        assert_eq!(
            DataValue::from_rdf_literal("\"Hallo\""),
            DataValue::String("Hallo".to_string())
        );
    }
}

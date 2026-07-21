//! This module defines the Node type used throughout the database alongside some helper functions.

use crate::ext_string::StringStorage;
use crate::storage::data_types::{CalendarModel, DataValue, Time};
use enum_primitive_derive::Primitive;
use num_traits::{FromPrimitive, Zero};
use serde::{Deserialize, Serialize};

/// A [Node] struct represents a node inside the storage engine. An edge consists of four nodes:
/// subject, predicate, object, and an edge-id. The edge-id can be the subject of other edges.
/// [Node] and [DataValue] are closely related. A [DataValue] is a self contained description of a node,
/// while a [Node] is just an id. The storage engine can convert between [Node] and [DataValue].
///
/// A [Node] should be considered opaque outside of the storage engine. That is there should be no
/// assumptions on its inner structure.
#[derive(PartialEq, PartialOrd, Clone, Copy, Serialize, Deserialize, Ord, Eq, Hash)]
#[repr(transparent)]
#[serde(transparent)]
pub struct Node {
    /// The node identifier. Currently, the most significant byte describes the data type of the node.
    /// The other 7 bytes identify the data itself. In some cases (wikidata ids, short strings, ...) the
    /// whole data is stored in these 7 bytes. In other cases the data is encoded as a string and stored
    /// in the [`crate::ext_string::ExtStringStorage`]. The 7 bytes are an index into the string storage.
    pub(crate) id: u64,
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_fmt(format_args!("{:016X}", self.id))
    }
}

impl Node {
    /// Mask for the high bit, which marks a node as a reversed edge predicate.
    const REVERSE_MASK: u64 = 0x80_00_00_00_00_00_00_00;
    /// The mask can be used to clear the type byte from the id.
    pub const VALUE_MASK: u64 = u64::MAX >> 8;
    /// The NULL constant is guaranteed to map to [DataValue::Null]. In queries
    /// this is mapped to unbound variables.
    pub const NULL: Node = Node { id: 1 };
    /// The MIN constant is used in the leapfrog triejoin algorithm. It is
    /// smaller than every possible [Node] that appears in the database. This
    /// node should never appear as actual value in a relation.
    pub const MIN: Node = Node { id: 0 };
    /// The MAX constant is used in the leapfrog triejoin algorithm. It is
    /// smaller than every possible [Node] that appears in the database. This
    /// node should never appear as actual value in a relation.
    pub const MAX: Node = Node { id: u64::MAX };
    /// Returns the type of the node as a [NodeType].
    pub fn node_type(&self) -> NodeType {
        NodeType::from_u8(((self.id & !Self::REVERSE_MASK) >> 56) as u8).unwrap()
    }
    /// Returns the reverse of this node by toggling the high-nibble reverse mask.
    pub fn reverse(self) -> Self {
        Node {
            id: self.id ^ Self::REVERSE_MASK,
        }
    }

    /// Returns `true` if the reverse mask is set on this node.
    pub fn is_reverse(self) -> bool {
        self.id & Self::REVERSE_MASK != 0
    }
}

/// Assigns (u8-)integer values to the node-types. See description of [Node].
/// This contains one entry for every variant of [DataValue].

#[derive(Clone, Debug, PartialEq, Primitive)]
#[allow(missing_docs)]
#[repr(u8)]
pub enum NodeType {
    /// We encode unbound variables as Null.
    Null = 0,
    /// Sentinel type for a value that could not be decoded. The node carries no
    /// payload; the human-readable reason lives only in the [`DataValue::Error`]
    /// produced while decoding. The discriminant stays below 128 so it never
    /// collides with the reverse-edge high bit.
    Err = 1,
    /// This is used for IRIs that do not fall into any special case
    Url = 4,
    /// `scheme:description`, but with the language tag included (`<http://schema.org/description>`)
    Description = 8,
    /// `rdfs:label`, but with the language tag included (`<http://www.w3.org/2000/01/rdf-schema#label>`)
    Label = 9,
    /// `skos:altLabel`, but with the language tag included (`<http://www.w3.org/2004/02/skos/core#altLabel>`)
    Alias = 10,
    // 32-63 wikidata specific prefixes
    // 32 is reserved for /Special:EntityData/
    /// WikiData lexeme (`<http://www.wikidata.org/entity/L{n}>`)
    WikidataidL = 33,
    /// WikiData item (`<http://www.wikidata.org/entity/Q{n}>`)
    WikidataidQ = 34,
    /// edge identifier for named edges (`<http://www.wikidata.org/entity/statement/{id}>`)
    NamedEdge = 35,
    /// WikiData predicate (`<http://www.wikidata.org/prop/P{n}>`)
    WikidataidPstmt = 36,
    // 37 reserved for direct-normalized
    /// WikiData direct predicate (`<http://www.wikidata.org/prop/direct/P{n}>`)
    WikidataidP = 38,
    /// WikiData predicate statement (`<http://www.wikidata.org/prop/statement/P{n}>`)
    WikidataidPS = 39,
    /// Anonymous edge ID in a property graph.  The lower 56 bits hold a monotonically
    /// increasing counter assigned at build time; no IRI is stored for these edges.
    AnonymousEdge = 40,
    /// RDF blank node. The lower 56 bits hold an opaque identifier (no IRI/string is
    /// stored). Used as the object of `somevalue` snaks.
    Bnode = 41,
    /// WikiData "no value" class (`<http://www.wikidata.org/prop/novalue/P{n}>`).
    /// Object of the `rdf:type` assertion emitted for `novalue` snaks.
    WikidataidNovalue = 42,
    /// WikiData qualifier predicate (`<http://www.wikidata.org/prop/qualifier/P{n}>`).
    WikidataidPQ = 43,
    // there are many prop/... PREFIXES, all are bigger than prop/direct. reserve some room
    // 64-95 standard datatypes
    /// IRI
    ///
    /// String literal
    String = 64,
    // 65 is reserved for xsd:string
    /// Monolingual text consisting of a string and a language tag
    MonolinText = 66,
    /// xsd:integer
    NumberInt = 67,
    /// xsd:float
    NumberFloat = 68,
    /// xsd:boolean
    Boolean = 69,
    // 96-127 wikidata datatypes
    /// WikiData Media
    Media = 96,
    /// WikiData GeoShape
    GeoShape = 97,
    /// WikiData Tabular
    Tabular = 98,
    /// Mathematical Expression
    MathExp = 99,
    /// Musical Notation
    MusicNotation = 100,
    /// WikiData Quantity
    Quantity = 101,
    /// WikiData Time
    Time = 102,
    /// WikiData Time that is a date (i.e., without time).
    ///
    /// A [DataValue::Time] that encodes a date is stored inlined. Therefore we need a different entry here.
    Date = 103,
    /// Coordinate with precision and globe
    Coord = 104,
    /// Wikidata Identifier
    Identifier = 105,
}

impl NodeType {
    /// Byte value of the [`NodeType::NumberFloat`] discriminant, used in fast type checks.
    const NUMBER_FLOAT: u8 = NodeType::NumberFloat as u8;
    /// Byte value of the [`NodeType::NumberInt`] discriminant, used in fast type checks.
    const NUMBER_INT: u8 = NodeType::NumberInt as u8;
}

impl TryFrom<Node> for f64 {
    type Error = ();

    fn try_from(node: Node) -> Result<Self, Self::Error> {
        let node_type = (node.id >> 56) as u8;
        match node_type {
            NodeType::NUMBER_FLOAT => Ok(to_number_float(node) as f64),
            NodeType::NUMBER_INT => Ok(to_number_int(node) as f64),
            _ => Err(()),
        }
    }
}

/// The following functions convert between 'Node' objects and primitive Rust types or structured types like 'Time'.
/// The conversions use the 'id' field of the 'Node', which is a 'u64', and interpret or construct the bits accordingly.
///
///
///
///Input: Node object
/// Flow: 1. Converts the id of the node to a byte array.
///       2. Copies the last four bytes of the byte array to a new byte array.
///       3. Converts the new byte array to an i32 value.
/// Output: i32 value
pub fn to_number_int(input: Node) -> i32 {
    let bytes = input.id.to_be_bytes();
    let mut number: [u8; 4] = [0; 4];
    number.copy_from_slice(&bytes[4..]); // a part of the bytes-array is copied here.

    i32::from_be_bytes(number)
}

/// Works similar to 'to_number_int', but converts the last four bytes of the node id to a f32 value.
pub fn to_number_float(input: Node) -> f32 {
    let bytes = input.id.to_be_bytes();
    let mut number: [u8; 4] = [0; 4];
    number.copy_from_slice(&bytes[4..]); // a part of the bytes-array is copied here.

    f32::from_be_bytes(number)
}

/// Input: Node object
/// Method checks the last byte of the node id.
/// Output: True if the last byte is not equal to 0, otherwise false.
pub fn to_boolean(input: Node) -> bool {
    let bytes = input.id.to_be_bytes();
    let byte = bytes[bytes.len() - 1];

    !byte.is_zero()
}

/// Converts a Node that represents a Wikidata ID into a u64.
/// The method returns the value that the node represents by ignoring the first byte of the node id.
pub fn to_wikidata_id(input: Node) -> u64 {
    let mut bytes = input.id.to_be_bytes();
    // let first = NodeType::from_u8(bytes[0]).unwrap_or(NodeType::Err);
    bytes[0] = 0;
    u64::from_be_bytes(bytes)
}

///Following functions convert primitive Rust types or structured types like 'Time' to 'Node' objects.
/// Input: i32 value, NodeType
/// Flow: 1. Converts the i32 value to a byte array.
///       2. Copies the byte array to a new byte array with 8 bytes.
///       3. Sets the first byte of the new byte array to the value of node_type.
///       4. Creates a Node object with the new byte array as id.
/// Output: Node
pub fn from_number_int(input: i32, node_type: NodeType) -> Node {
    let bytes = input.to_be_bytes();
    let mut id: [u8; 8] = [0; 8];
    id[4..].copy_from_slice(&bytes);

    id[0] = node_type as u8;
    Node {
        id: u64::from_be_bytes(id),
    }
}

/// Similar to 'from_number_int', but converts a f32 value to a Node object.
pub fn from_number_float(input: f32, node_type: NodeType) -> Node {
    let bytes = input.to_be_bytes();
    let mut id: [u8; 8] = [0; 8];
    id[4..].copy_from_slice(&bytes);

    id[0] = node_type as u8;
    Node {
        id: u64::from_be_bytes(id),
    }
}

/// Converts a boolean value to a Node object.
/// The method sets the first byte of the node id to the value of node_type.
/// The last byte of the node id is set to 1 if the input is true, otherwise it is set to 0.
pub fn from_boolean(input: bool, node_type: NodeType) -> Node {
    let number = u8::from(input);
    let mut bytes: [u8; 8] = [0; 8];
    bytes[7] = number;

    bytes[0] = node_type as u8;
    Node {
        id: u64::from_be_bytes(bytes),
    }
}

/// converts a node that represnts a data value into a Time object by converting the
/// corresponding parts of the id product node.
pub fn node_to_time(date_node: Node) -> Time {
    let node_id = date_node.id;
    let node_type = node_id >> 56; // to get the type of node

    if node_type == NodeType::Date as u64
    // it is a Date Node,
    {
        let calendar_type_u8 = ((node_id << 56) >> 56) as u8;
        Time
        //The first right shift operation moves the rightmost bit of the needed data to the rightmost end of the u64
        //The first left shift operation and the second right shift operation remove the unnecessary data in the left
        //And move the rightmost bits of needed data to the rightmost end of the u64 again
        //Then convert them to corresponding types.(i64, u8,i16)
        //This is totally the reverse of time_to_node.
        {
            year: (((node_id >> 40)<< 48) >> 48) as i64,
            month: (((node_id >> 32)<< 56) >> 56 )as u8,
            day: (((node_id >> 24)<< 56)>> 56) as u8,
            hour: 0,
            minute: 0,
            second: 0,
            before: (((node_id >> 20) << 60)>> 60) as u16,
            after: (((node_id >> 16)<< 60)>> 60 ) as u16,
            precision:(((node_id >> 8)<< 56) >> 56)as u8,
            calendarmodel: CalendarModel::from_u8(calendar_type_u8).unwrap_or(CalendarModel::Unknown),
            timezone: 0,
        }
    } else {
        panic!("Invalid Nodetype\n");
    }
}

/// input: A 64-bit Wikidata ID
///        node_type
/// Output: Node with the specified type and encoded ID.
/// Note: This approach overwrites the highest byte of the Wikidata ID to store the node type.
/// As a result, it only supports IDs less than '2^56' (values that fit in the lower 7 bytes).
/// Using larger IDs will lead to data loss.
pub fn from_wikidata_id(input: u64, node_type: NodeType) -> Node {
    if input >= 1 << 56 {
        panic!("Wikidata ID must be less than 2^56 to fit in the lower 7 bytes.");
    }
    let mut bytes = input.to_be_bytes();
    bytes[0] = node_type as u8;
    Node {
        id: u64::from_be_bytes(bytes),
    }
}

/// Converts a [Node] corresponding to `wdt:P{n}` to a node corresponding to `p:P{n}`.
/// Method achieves that by converting the first byte of the node id to NodeType::WikidataidPstmt.
pub fn wikidataidp_to_wikidataidpstmt(input: Node) -> Node {
    let mut be_bytes = input.id.to_be_bytes();
    if be_bytes[0] == (NodeType::WikidataidP as u8) {
        be_bytes[0] = NodeType::WikidataidPstmt as u8;
        Node {
            id: u64::from_be_bytes(be_bytes),
        }
    } else {
        panic!(
            "tried to convertnon WikidataidP-Node bytes {:?} to WikidataidPstmt Node",
            be_bytes[0]
        );
    }
}

/// Converts a [Node] corresponding to `wdt:P{n}` to a node corresponding to `ps:P{n}`.
/// Method achieves that by converting the first byte of the node id to NodeType::WikidataidPS.
pub fn wikidataidp_to_wikidataidps(input: Node) -> Node {
    let mut be_bytes = input.id.to_be_bytes();
    if be_bytes[0] == (NodeType::WikidataidP as u8) {
        be_bytes[0] = NodeType::WikidataidPS as u8;
        Node {
            id: u64::from_be_bytes(be_bytes),
        }
    } else {
        panic!(
            "tried to convertnon WikidataidP-Node bytes {:?} to WikidataidPstmt Node",
            be_bytes[0]
        );
    }
}

/// Converts a [Node] corresponding to `wdt:P{n}` to a node corresponding to the
/// novalue class `wdno:P{n}`. Achieves that by setting the type byte to
/// [`NodeType::WikidataidNovalue`].
pub fn wikidataidp_to_novalue(input: Node) -> Node {
    let mut be_bytes = input.id.to_be_bytes();
    if be_bytes[0] == (NodeType::WikidataidP as u8) {
        be_bytes[0] = NodeType::WikidataidNovalue as u8;
        Node {
            id: u64::from_be_bytes(be_bytes),
        }
    } else {
        panic!(
            "tried to convert non WikidataidP-Node bytes {:?} to WikidataidNovalue Node",
            be_bytes[0]
        );
    }
}

/// Converts a [Node] corresponding to `wdt:P{n}` to a node corresponding to the
/// qualifier predicate `pq:P{n}`. Achieves that by setting the type byte to
/// [`NodeType::WikidataidPQ`].
pub fn wikidataidp_to_wikidataidpq(input: Node) -> Node {
    let mut be_bytes = input.id.to_be_bytes();
    if be_bytes[0] == (NodeType::WikidataidP as u8) {
        be_bytes[0] = NodeType::WikidataidPQ as u8;
        Node {
            id: u64::from_be_bytes(be_bytes),
        }
    } else {
        panic!(
            "tried to convert non WikidataidP-Node bytes {:?} to WikidataidPQ Node",
            be_bytes[0]
        );
    }
}

/// This trait is used to convert a [Node] to a [DataValue] and vice versa.
pub trait NodeConverter {
    /// Returns the string storage used to resolve externally-stored string values.
    fn get_string_storage(&self) -> &impl StringStorage;

    /// Convert a given [Node] to a [DataValue]
    fn node_to_datavalue(&self, input: Node) -> DataValue {
        let bytes = input.id.to_be_bytes();
        let Some(node_type) = NodeType::from_u8(bytes[0]) else {
            return DataValue::Error(format!("unknown NodeType byte {:#04x}", bytes[0]));
        };
        let storage = self.get_string_storage();
        // Fetches the external string for `input` and wraps it, or yields a
        // `DataValue::Error` if the node points at no decodable string.
        let decode_str = |wrap: fn(String) -> DataValue| match to_string_long(storage, input) {
            Some(s) => wrap(s),
            None => DataValue::Error(format!("corrupt string node {:#018x}", input.id)),
        };
        match node_type {
            NodeType::Err => DataValue::Error("error node".to_string()),
            NodeType::WikidataidQ => DataValue::WikidataidQ(to_wikidata_id(input)),
            NodeType::WikidataidP => DataValue::WikidataidP(to_wikidata_id(input)),
            NodeType::WikidataidPS => DataValue::WikidataidPS(to_wikidata_id(input)),
            NodeType::WikidataidL => DataValue::WikidataidL(to_wikidata_id(input)),
            NodeType::String => decode_str(DataValue::String),
            NodeType::WikidataidPstmt => DataValue::WikidataidPstmt(to_wikidata_id(input)),
            NodeType::Identifier => decode_str(DataValue::Identifier),
            NodeType::Url => decode_str(DataValue::Url),
            NodeType::Media => decode_str(DataValue::Media),
            NodeType::GeoShape => decode_str(DataValue::GeoShape),
            NodeType::Tabular => decode_str(DataValue::Tabular),
            NodeType::MathExp => decode_str(DataValue::MathExp),
            NodeType::MusicNotation => decode_str(DataValue::MusicNotation),
            NodeType::Label => decode_str(DataValue::Label),
            NodeType::Description => decode_str(DataValue::Description),
            NodeType::Alias => decode_str(DataValue::Alias),
            NodeType::MonolinText => {
                decode_str(|s| DataValue::MonolinText(Box::new(s.as_str().into())))
            }
            NodeType::Quantity => decode_str(|s| DataValue::Quantity(Box::new(s.as_str().into()))),
            NodeType::Date => DataValue::Time(node_to_time(input)),
            NodeType::Time => match to_string_long(storage, input) {
                Some(s) => match serde_json::from_str(&s) {
                    Ok(time) => DataValue::Time(time),
                    Err(e) => DataValue::Error(format!("corrupt Time node: {e}")),
                },
                None => DataValue::Error(format!("corrupt string node {:#018x}", input.id)),
            },
            NodeType::Coord => match to_string_long(storage, input) {
                Some(s) => match serde_json::from_str(&s) {
                    Ok(coord) => DataValue::Coord(coord),
                    Err(e) => DataValue::Error(format!("corrupt Coord node: {e}")),
                },
                None => DataValue::Error(format!("corrupt string node {:#018x}", input.id)),
            },
            NodeType::NumberInt => DataValue::NumberInt(to_number_int(input)),
            NodeType::NumberFloat => DataValue::NumberFloat(to_number_float(input).into()),
            NodeType::Boolean => DataValue::Boolean(to_boolean(input)),
            NodeType::NamedEdge => decode_str(DataValue::WikidataStmt),
            NodeType::AnonymousEdge => DataValue::AnonymousEdge(to_wikidata_id(input)),
            NodeType::Bnode => DataValue::Bnode(to_wikidata_id(input)),
            NodeType::WikidataidNovalue => DataValue::WikidataidNovalue(to_wikidata_id(input)),
            NodeType::WikidataidPQ => DataValue::WikidataidPQ(to_wikidata_id(input)),
            NodeType::Null => DataValue::Null(),
        }
    }

    /// Convert a [DataValue] to a [Node].
    ///
    /// Strings are resolved through [`StringStorage::get_id`]. With a bare backend
    /// store this is lookup-only, so a string absent from the database maps to
    /// [`Node::NULL`] (a probe that cannot match anything). With an
    /// [`OverlayStringStorage`](crate::ext_string::OverlayStringStorage) `get_id` interns, so the same code materialises
    /// unseen strings into the per-query temporary store.
    fn datavalue_to_node(&self, input: &DataValue) -> Node {
        let storage = self.get_string_storage();
        match input {
            DataValue::WikidataidQ(input) => from_wikidata_id(*input, NodeType::WikidataidQ),
            DataValue::WikidataidP(input) => from_wikidata_id(*input, NodeType::WikidataidP),
            DataValue::WikidataidPS(input) => from_wikidata_id(*input, NodeType::WikidataidPS),
            DataValue::WikidataidL(input) => from_wikidata_id(*input, NodeType::WikidataidL),
            DataValue::String(input) => get_string_id(storage, input, NodeType::String),
            DataValue::Identifier(input) => get_string_id(storage, input, NodeType::Identifier),
            DataValue::Url(input) => get_string_id(storage, input, NodeType::Url),
            DataValue::Media(input) => get_string_id(storage, input, NodeType::Media),
            DataValue::GeoShape(input) => get_string_id(storage, input, NodeType::GeoShape),
            DataValue::Tabular(input) => get_string_id(storage, input, NodeType::Tabular),
            DataValue::MathExp(input) => get_string_id(storage, input, NodeType::MathExp),
            DataValue::MusicNotation(input) => {
                get_string_id(storage, input, NodeType::MusicNotation)
            }
            DataValue::Label(input) => get_string_id(storage, input, NodeType::Label),
            DataValue::Description(input) => get_string_id(storage, input, NodeType::Description),
            DataValue::Alias(input) => get_string_id(storage, input, NodeType::Alias),
            DataValue::MonolinText(input) => get_string_id(
                storage,
                &format!("{}\x1f{}", input.text, input.language),
                NodeType::MonolinText,
            ),
            DataValue::Time(input) => time_to_node(storage, *input),
            DataValue::Coord(input) => get_string_id(
                storage,
                &serde_json::to_string(&input).unwrap(),
                NodeType::Coord,
            ),
            DataValue::Quantity(input) => get_string_id(
                storage,
                &serde_json::to_string(&input).unwrap(),
                NodeType::Quantity,
            ),
            DataValue::NumberInt(input) => from_number_int(*input, NodeType::NumberInt),
            DataValue::NumberFloat(input) => {
                from_number_float((*input).into(), NodeType::NumberFloat)
            }
            DataValue::Boolean(input) => from_boolean(*input, NodeType::Boolean),
            DataValue::WikidataStmt(input) => get_string_id(storage, input, NodeType::NamedEdge),
            DataValue::WikidataidPstmt(input) => {
                from_wikidata_id(*input, NodeType::WikidataidPstmt)
            }
            DataValue::AnonymousEdge(input) => from_wikidata_id(*input, NodeType::AnonymousEdge),
            DataValue::Bnode(input) => from_wikidata_id(*input, NodeType::Bnode),
            DataValue::WikidataidNovalue(input) => {
                from_wikidata_id(*input, NodeType::WikidataidNovalue)
            }
            DataValue::WikidataidPQ(input) => from_wikidata_id(*input, NodeType::WikidataidPQ),
            DataValue::Null() => Node::NULL,
            DataValue::Error(_) => err_node(),
        }
    }
}

/// Stand-in [`StringStorage`] used by [`HexNodeConverter`]. Every method panics:
/// the hex converter overrides [`NodeConverter::node_to_datavalue`] and never
/// consults storage, so an actual call here would indicate a bug in a caller
/// that requested a string-bearing [`DataValue`] from a hex converter.
#[derive(Default)]
pub struct NullStringStorage;

impl StringStorage for NullStringStorage {
    fn try_get_string(&self, _id: u64) -> Option<String> {
        unimplemented!("NullStringStorage must not be consulted")
    }
    fn insert_string(&self, _string: &str) -> u64 {
        unimplemented!("NullStringStorage must not be consulted")
    }
    fn get_id(&self, _string: &str) -> Option<u64> {
        unimplemented!("NullStringStorage must not be consulted")
    }
}

/// Dependency-free [`NodeConverter`] that renders any [`Node`] as its raw
/// hex id wrapped in [`DataValue::String`]. Intended for debugging contexts
/// (e.g. [`UFA::to_dot`](crate::pmr::UFA::to_dot)) where no real
/// string storage is available.
#[derive(Default)]
pub struct HexNodeConverter {}

impl NodeConverter for HexNodeConverter {
    fn get_string_storage(&self) -> &impl StringStorage {
        &NullStringStorage {}
    }

    fn node_to_datavalue(&self, input: Node) -> DataValue {
        DataValue::String(format!("{:#018x}", input.id))
    }
}

/// This trait is used to store data in the storage engine. It is usually implemented by the corresponding builder.
pub trait DataStore {
    /// Returns the string storage used to intern and look up string values.
    fn get_string_storage(&self) -> &impl StringStorage;

    /// Inserts a node into the storage engine. The node is given by its
    /// [DataValue]. The returned [Node] struct represents the node inside
    /// the rdf engine.
    fn store_data(&mut self, input: DataValue) -> Node {
        match input {
            DataValue::WikidataidQ(input) => from_wikidata_id(input, NodeType::WikidataidQ),
            DataValue::WikidataidP(input) => from_wikidata_id(input, NodeType::WikidataidP),
            DataValue::WikidataidPS(input) => from_wikidata_id(input, NodeType::WikidataidPS),
            DataValue::WikidataidL(input) => from_wikidata_id(input, NodeType::WikidataidL),

            DataValue::String(input) => {
                from_string(self.get_string_storage(), input, NodeType::String)
            }
            DataValue::Identifier(input) => {
                from_string(self.get_string_storage(), input, NodeType::Identifier)
            }
            DataValue::Url(input) => from_string(self.get_string_storage(), input, NodeType::Url),
            DataValue::Media(input) => {
                from_string(self.get_string_storage(), input, NodeType::Media)
            }
            DataValue::GeoShape(input) => {
                from_string(self.get_string_storage(), input, NodeType::GeoShape)
            }
            DataValue::Tabular(input) => {
                from_string(self.get_string_storage(), input, NodeType::Tabular)
            }
            DataValue::MathExp(input) => {
                from_string(self.get_string_storage(), input, NodeType::MathExp)
            }
            DataValue::MusicNotation(input) => {
                from_string(self.get_string_storage(), input, NodeType::MusicNotation)
            }
            DataValue::Label(input) => {
                from_string(self.get_string_storage(), input, NodeType::Label)
            }
            DataValue::Description(input) => {
                from_string(self.get_string_storage(), input, NodeType::Description)
            }
            DataValue::Alias(input) => {
                from_string(self.get_string_storage(), input, NodeType::Alias)
            }

            DataValue::MonolinText(input) => from_string(
                self.get_string_storage(),
                format!("{}\x1f{}", input.text, input.language),
                NodeType::MonolinText,
            ), //serialize structs with serde to store as string

            DataValue::Quantity(input) => from_string(
                self.get_string_storage(),
                input.to_string(),
                NodeType::Quantity,
            ), //Convert the quantity toa string

            DataValue::Time(input) => time_to_node(self.get_string_storage(), input),

            DataValue::Coord(input) => from_string(
                self.get_string_storage(),
                serde_json::to_string(&input).unwrap(),
                NodeType::Coord,
            ), //serialize the coordinates in JSON

            DataValue::NumberInt(input) => from_number_int(input, NodeType::NumberInt),
            DataValue::NumberFloat(input) => from_number_float(input.into(), NodeType::NumberFloat),
            DataValue::Boolean(input) => from_boolean(input, NodeType::Boolean),
            DataValue::Null() => Node::NULL,
            DataValue::WikidataStmt(input) => {
                from_string(self.get_string_storage(), input, NodeType::NamedEdge)
            }
            DataValue::WikidataidPstmt(input) => from_wikidata_id(input, NodeType::WikidataidPstmt),
            DataValue::AnonymousEdge(input) => from_wikidata_id(input, NodeType::AnonymousEdge),
            DataValue::Bnode(input) => from_wikidata_id(input, NodeType::Bnode),
            DataValue::WikidataidNovalue(input) => {
                from_wikidata_id(input, NodeType::WikidataidNovalue)
            }
            DataValue::WikidataidPQ(input) => from_wikidata_id(input, NodeType::WikidataidPQ),
            DataValue::Error(_) => err_node(),
        }
    }
}

/// Builds the payload-free sentinel [`Node`] of type [`NodeType::Err`]. The
/// message carried by [`DataValue::Error`] cannot be interned at query time
/// (the string storage is read-only there), so only the error marker survives
/// the round-trip to a [`Node`].
pub fn err_node() -> Node {
    Node {
        id: (NodeType::Err as u64) << 56,
    }
}

/// Resolves a node to its external string, or `None` if the node does not
/// reference a decodable string (corrupt offset, missing terminator, invalid
/// UTF-8). Callers map `None` to [`DataValue::Error`].
fn to_string_long(string_storage: &impl StringStorage, node: Node) -> Option<String> {
    let mut bytes = node.id.to_be_bytes();
    bytes[0] = 0;
    let id = u64::from_be_bytes(bytes);
    string_storage.try_get_string(id)
}

/// Stores input in an external string storage and returns the corresponding node
fn from_string(string_storage: &impl StringStorage, input: String, node_type: NodeType) -> Node {
    let mut id = string_storage.insert_string(&input);
    let mut bytes = id.to_be_bytes();
    bytes[0] = node_type as u8;
    id = u64::from_be_bytes(bytes);
    Node { id }
}

/// Create a Node from a String and a NodeType.
///
/// Resolves the string via [`StringStorage::get_id`]; a miss yields [`Node::NULL`].
/// With an [`OverlayStringStorage`](crate::ext_string::OverlayStringStorage), `get_id` interns, so an absent string is minted
/// into the per-query temporary store instead of being lost.
fn get_string_id(string_storage: &impl StringStorage, text: &str, node_type: NodeType) -> Node {
    let opt_id = string_storage.get_id(text);
    match opt_id {
        //exists -> return Node
        Some(value) => {
            let mut bytes = value.to_be_bytes();
            bytes[0] = node_type as u8;
            let id = u64::from_be_bytes(bytes);
            Node { id }
        }
        None => Node::NULL,
    }
}

/// Converts a `Time` to a node. Depending on the precision, the time is stored in the node id or externally
fn time_to_node(string_storage: &impl StringStorage, time: Time) -> Node {
    let Time {
        year,
        month,
        day,
        hour: _,
        minute: _,
        second: _,
        before,
        after,
        precision,
        calendarmodel,
        timezone: _,
    } = time;
    match precision {
        0..=11 => Node {
            id: ((NodeType::Date as u64) << 56)
                | ((year as u64 & 0xFFFF) << 40)
                | ((month as u64) << 32)
                | ((day as u64) << 24)
                | ((before as u64 & 0xF) << 16)
                | ((after as u64 & 0xF) << 12)
                | ((precision as u64) << 8)
                | calendarmodel as u64,
        },
        12..=14 => from_string(
            string_storage,
            serde_json::to_string(&time).unwrap(),
            NodeType::Time,
        ),
        _ => panic!("Invalid precision in time"),
    }
}

/// These tests ensure that the conversion functions and
/// the functionality of the node structure are correctly implemented
/// by checking the expected values
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_to_number_int() {
        let node = Node {
            id: 0x0000000000000042,
        }; // Represents the integer 66
        assert_eq!(to_number_int(node), 66);
    }

    #[test]
    fn test_to_number_float() {
        let node = Node {
            id: 0x0000000041200000,
        }; // Represents the float 10.0
        assert_eq!(to_number_float(node), 10.0);
    }

    #[test]
    fn test_to_boolean() {
        let node = Node {
            id: 0x0000000000000001,
        }; // True
        assert!(to_boolean(node));
        let node_false = Node {
            id: 0x0000000000000000,
        }; // False
        assert!(!to_boolean(node_false));
    }

    #[test]
    fn test_from_number_int() {
        let input = 66; // Example value for i32
        let node_type = NodeType::NumberInt;
        let node = from_number_int(input, NodeType::NumberInt);
        // Check the node type is set correctly
        assert_eq!(node.id.to_be_bytes()[0], node_type as u8);
    }

    #[test]
    fn test_from_number_float() {
        let input: f32 = 10.0; // Example value for f32
        let node_type = NodeType::NumberFloat;
        let node = from_number_float(input, NodeType::NumberFloat);
        // Check the node type is set correctly
        assert_eq!(node.id.to_be_bytes()[0], node_type as u8);
    }

    #[test]
    fn test_from_boolean() {
        let node_type = NodeType::Boolean;
        let input_true = true; // Test for the value 'true'
        let node = from_boolean(input_true, NodeType::Boolean);
        // Check the node type is set correctly
        assert_eq!(node.id.to_be_bytes()[0], node_type as u8);
        // The value for true should be 1
        assert_eq!(node.id.to_be_bytes()[7], 1);

        let input_false = false; // Test for the value 'false'
        let node_false = from_boolean(input_false, NodeType::Boolean);
        // Check the node type is set correctly
        assert_eq!(node_false.id.to_be_bytes()[0], NodeType::Boolean as u8);
        // The value for true should be 0
        assert_eq!(node_false.id.to_be_bytes()[7], 0);
    }

    #[test]
    fn test_node_to_time() {
        use super::*;
        use crate::storage::data_types::CalendarModel;

        let year: i16 = 2025;
        let month: u8 = 6;
        let day: u8 = 21;
        let hour: u8 = 0;
        let minute: u8 = 0;
        let second: u8 = 0;
        let before: u16 = 0;
        let after: u16 = 0;
        let precision: u8 = 14;
        let calendar_model = CalendarModel::Gregorian;

        let mut node_id: u64 = 0;
        node_id |= (NodeType::Date as u64) << 56;
        node_id |= ((year as u16 as u64) & 0xFFFF) << 40;
        node_id |= ((month as u64) & 0xFF) << 32;
        node_id |= ((day as u64) & 0xFF) << 24;
        node_id |= ((before as u64) & 0xF) << 20;
        node_id |= ((after as u64) & 0xF) << 16;
        node_id |= ((precision as u64) & 0xFF) << 8;
        node_id |= (calendar_model as u64) & 0xFF;

        let date_node = Node { id: node_id };
        let time = node_to_time(date_node);

        assert_eq!(time.year, year as i64);
        assert_eq!(time.month, month);
        assert_eq!(time.day, day);
        assert_eq!(time.hour, hour);
        assert_eq!(time.minute, minute);
        assert_eq!(time.second, second);
        assert_eq!(time.before, before);
        assert_eq!(time.after, after);
        assert_eq!(time.precision, precision);
        assert_eq!(time.calendarmodel, CalendarModel::Gregorian);
    }

    #[test]
    #[should_panic(expected = "Invalid Nodetype\n")]
    fn test_node_to_time_invalid_node_type() {
        // Create a node with an invalid type
        let node_id: u64 = 2 << 56; // Non-Date Type
        let date_node = Node { id: node_id };

        // This call should trigger a panic
        node_to_time(date_node);
    }

    #[test]

    fn test_from_wikidata_id() {
        let input: u64 = 123456789012345; // Example Wikidata-ID
        let node_type = NodeType::WikidataidP;

        let node = from_wikidata_id(input, node_type);

        // Check the node type is set correctly
        assert_eq!(node.id.to_be_bytes()[0], NodeType::WikidataidP as u8);

        // Check the remaining bytes
        let expected_bytes = input.to_be_bytes();
        assert_eq!(&node.id.to_be_bytes()[1..], &expected_bytes[1..]); // Compare the last 7 bytes
    }

    #[test]
    fn test_to_wikidata_id() {
        let input_id: u64 = 123456789012345; // Example Wikidata-ID
        let node_type = NodeType::WikidataidL;

        // Create a node with the Wikidata ID
        let mut bytes = input_id.to_be_bytes();
        bytes[0] = node_type as u8; // Set the NodeType
        let node = Node {
            id: u64::from_be_bytes(bytes),
        };

        // Call the method
        let wikidata_id = to_wikidata_id(node);

        // Check that the returned ID matches the original ID
        assert_eq!(wikidata_id, input_id);
    }

    #[test]
    fn test_to_wikidata_id_with_different_node_type() {
        let input_id: u64 = 987654321098765; // Example Wikidata-ID
        let node_type = NodeType::WikidataidL;

        // Create a node
        let mut bytes = input_id.to_be_bytes();
        bytes[0] = node_type as u8; // Set the NodeType
        let node = Node {
            id: u64::from_be_bytes(bytes),
        };

        // Call the method
        let wikidata_id = to_wikidata_id(node);

        // Check that the returned ID matches the original ID
        assert_eq!(wikidata_id, input_id);
    }

    #[test]
    fn test_wikidataidp_to_wikidataidpstmt() {
        let wikidata_id: u64 = 12345;
        let input = from_wikidata_id(wikidata_id, NodeType::WikidataidP);
        let output = wikidataidp_to_wikidataidpstmt(input);

        let mut expected_bytes = wikidata_id.to_be_bytes();
        expected_bytes[0] = NodeType::WikidataidPstmt as u8;
        let expected_id = u64::from_be_bytes(expected_bytes);

        assert_eq!(output.id, expected_id);
    }

    #[test]
    fn test_wikidataidp_to_wikidataidps() {
        let wikidata_id: u64 = 12345;
        let input = from_wikidata_id(wikidata_id, NodeType::WikidataidP);
        let output = wikidataidp_to_wikidataidps(input);

        let mut expected_bytes = wikidata_id.to_be_bytes();
        expected_bytes[0] = NodeType::WikidataidPS as u8;
        let expected_id = u64::from_be_bytes(expected_bytes);

        assert_eq!(output.id, expected_id);
    }
}

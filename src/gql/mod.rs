//! GQL (Graph Query Language) query parsing and AST.
//!
//! The two public submodules cover the full pipeline from raw text to typed AST:
//! * [`parser`] — pest-based parser that converts a GQL string into [`ast`] nodes.
//! * [`ast`] — typed AST produced by the parser; every struct/enum corresponds to a
//!   non-silent rule in `gql.pest`.

pub mod ast;
pub mod parser;
pub mod translator;

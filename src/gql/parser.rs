// silence warnings in derived pest parser
#![allow(missing_docs)]
//! Pest-based parser that converts a GQL input string into the AST defined in [`super::ast`].
//!
//! # Entry points
//! * [`parse_query`] — parses exactly one query (no semicolons at the top level).

use super::ast;
use lazy_static::lazy_static;
use pest::Parser;
use pest::Span;
use pest::error::{Error, ErrorVariant};
use pest::iterators::Pair;
use pest::pratt_parser::{Assoc, Op, PrattParser};
use pest_derive::Parser;
use std::cell::RefCell;

// ─────────────────────────────────────────────────────────────────────────────
// Pest parser struct
// ─────────────────────────────────────────────────────────────────────────────

/// Pest-generated parser for the GQL grammar defined in `gql.pest`.
#[derive(Parser)]
#[grammar = "src/gql/gql.pest"]
struct GqlParser;

/// Error type returned by the public parse functions.
pub type ParseError = pest::error::Error<Rule>;

thread_local! {
    /// First semantic error encountered while building the AST from an
    /// already-parsed pest tree.
    ///
    /// The grammar guarantees syntactic structure but cannot express numeric
    /// range or Unicode-scalar validity, so integer-literal overflow and
    /// invalid `\uXXXX` escapes are detected during AST construction and
    /// recorded here. The Pratt-based expression and path-factor parsers run
    /// through `FnMut(Pair) -> T` closures that cannot return `Result`, so the
    /// fallible leaf conversions stash the error in this per-thread sink and
    /// return a placeholder value; the public entry points drain it and turn a
    /// recorded error into the function's `Err`.
    static PARSE_ERROR_SINK: RefCell<Option<ParseError>> = const { RefCell::new(None) };
}

/// Builds a pest [`CustomError`](ErrorVariant::CustomError) located at `span`.
fn custom_error(span: Span<'_>, message: String) -> ParseError {
    Error::new_from_span(ErrorVariant::CustomError { message }, span)
}

/// Records `err` as the parse failure, keeping the first one if several occur.
fn record_parse_error(err: ParseError) {
    PARSE_ERROR_SINK.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(err);
        }
    });
}

/// Clears any error left over from a previous parse on this thread.
fn clear_parse_error() {
    PARSE_ERROR_SINK.with(|cell| *cell.borrow_mut() = None);
}

/// Returns `Err` if a semantic error was recorded during AST construction,
/// otherwise yields `value`. Always drains the sink.
fn finish_parse<T>(value: T) -> Result<T, ParseError> {
    PARSE_ERROR_SINK.with(|cell| match cell.borrow_mut().take() {
        Some(err) => Err(err),
        None => Ok(value),
    })
}

lazy_static! {
    /// Pratt parser for `path_factor`: quantifiers and `?` are postfix operators.
    static ref PATH_FACTOR_PRATT: PrattParser<Rule> = PrattParser::new()
        .op(Op::postfix(Rule::path_quantifier_star)
          | Op::postfix(Rule::path_quantifier_plus)
          | Op::postfix(Rule::fixed_quantifier)
          | Op::postfix(Rule::general_quantifier)
          | Op::postfix(Rule::path_quantifier_question));

    /// Pratt parser for `expression`, defining operator precedence (lowest first).
    static ref PRATT: PrattParser<Rule> = PrattParser::new()
        .op(Op::infix(Rule::or, Assoc::Left))
        .op(Op::infix(Rule::xor, Assoc::Left))
        .op(Op::infix(Rule::and, Assoc::Left))
        .op(Op::prefix(Rule::not))
        .op(Op::infix(Rule::equal,          Assoc::Left)
          | Op::infix(Rule::different,      Assoc::Left)
          | Op::infix(Rule::inferior,       Assoc::Left)
          | Op::infix(Rule::superior,       Assoc::Left)
          | Op::infix(Rule::inferior_equal, Assoc::Left)
          | Op::infix(Rule::superior_equal, Assoc::Left)
          | Op::infix(Rule::in_,            Assoc::Left)
          | Op::infix(Rule::not_in,         Assoc::Left))
        .op(Op::infix(Rule::addition,    Assoc::Left)
          | Op::infix(Rule::subtraction, Assoc::Left))
        .op(Op::infix(Rule::multiplication, Assoc::Left)
          | Op::infix(Rule::division,       Assoc::Left)
          | Op::infix(Rule::modulo,         Assoc::Left))
        .op(Op::infix(Rule::exponent, Assoc::Right))
        .op(Op::prefix(Rule::negation))
        .op(Op::postfix(Rule::is_null)
          | Op::postfix(Rule::is_not_null)
          | Op::postfix(Rule::member_access)
          | Op::postfix(Rule::index_access)
          | Op::postfix(Rule::range_access)
          | Op::postfix(Rule::range_access_to));
}

// ─────────────────────────────────────────────────────────────────────────────
// Public API
// ─────────────────────────────────────────────────────────────────────────────
/// Parse a GQL input containing exactly one query.
pub fn parse_query(input: &str) -> Result<ast::Query, ParseError> {
    clear_parse_error();
    let mut pairs = GqlParser::parse(Rule::query, input)?;
    let pair = pairs
        .find(|p| p.as_rule() == Rule::query)
        .expect("pest did not return a query pair");
    finish_parse(parse_query_pair(pair))
}

/// Parse a single GQL path-pattern expression in isolation.
///
/// Intended for tools that operate on a path pattern outside of a full
/// query — for example, the `gql-ufa` CLI subcommand that builds a UFA
/// for inspection. Takes the bare expression: no ISO GQL path pattern
/// prefix, since there is no `MATCH` here for one to qualify.
pub fn parse_standalone_path_pattern(
    input: &str,
) -> Result<ast::PathPatternExpression, ParseError> {
    clear_parse_error();
    let mut pairs = GqlParser::parse(Rule::path_pattern_expression, input)?;
    let pair = pairs
        .find(|p| p.as_rule() == Rule::path_pattern_expression)
        .expect("pest did not return a path_pattern_expression pair");
    finish_parse(parse_path_pattern_expression(pair))
}

// ─────────────────────────────────────────────────────────────────────────────
// Top-level
// ─────────────────────────────────────────────────────────────────────────────

/// `query = { statement* }`
fn parse_query_pair(pair: Pair<Rule>) -> ast::Query {
    let statements = pair
        .into_inner()
        .filter(|p| p.as_rule() == Rule::statement)
        .map(parse_statement)
        .collect();
    ast::Query { statements }
}

/// `subquery = { ("{" ~ subquery_body ~ "}") | ("(" ~ subquery_body ~ ")") }`
/// where `subquery_body = { statement+ | graph_pattern }`.
///
/// Both delimiter forms and both body forms collapse to an [`ast::Query`]: a
/// bare graph pattern (no `MATCH` keyword) becomes a single implicit
/// [`ast::Statement::Match`].
fn parse_subquery(pair: Pair<Rule>) -> ast::Query {
    let body = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::subquery_body)
        .expect("subquery needs subquery_body");
    let statements = body
        .into_inner()
        .map(|child| match child.as_rule() {
            Rule::statement => parse_statement(child),
            Rule::graph_pattern => ast::Statement::Match(parse_graph_pattern(child)),
            r => unreachable!("unexpected subquery_body child: {:?}", r),
        })
        .collect();
    ast::Query { statements }
}

// ─────────────────────────────────────────────────────────────────────────────
// Statements
// ─────────────────────────────────────────────────────────────────────────────

/// `statement = { optional_match_statement | match_statement | return_statement | call_statement | with_statement | unwind_statement | set_statement }`
fn parse_statement(pair: Pair<Rule>) -> ast::Statement {
    let inner = pair
        .into_inner()
        .next()
        .expect("statement must have one child");
    match inner.as_rule() {
        Rule::optional_match_statement => {
            ast::Statement::OptionalMatch(parse_optional_match_statement(inner))
        }
        Rule::match_statement => ast::Statement::Match(parse_match_statement(inner)),
        Rule::return_statement => ast::Statement::Return(parse_return_statement(inner)),
        Rule::call_statement => ast::Statement::Call(parse_call_statement(inner)),
        Rule::with_statement => ast::Statement::With(parse_with_statement(inner)),
        Rule::unwind_statement => ast::Statement::Unwind(parse_unwind_statement(inner)),
        Rule::set_statement => ast::Statement::Set(parse_set_statement(inner)),
        r => unreachable!("unexpected statement child rule: {:?}", r),
    }
}

/// `match_statement = { "MATCH" ~ graph_pattern }`
fn parse_match_statement(pair: Pair<Rule>) -> ast::MatchStatement {
    let graph_pattern = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::graph_pattern)
        .expect("match_statement needs graph_pattern");
    parse_graph_pattern(graph_pattern)
}

/// `graph_pattern = { path_pattern ~ ("," ~ path_pattern)* ~ where_modifier? }`
///
/// The tail of a `MATCH` statement, shared with subquery bodies where the
/// `MATCH` keyword is omitted (an implicit match over the pattern).
fn parse_graph_pattern(pair: Pair<Rule>) -> ast::MatchStatement {
    let mut patterns = Vec::new();
    let mut where_clause = None;
    for child in pair.into_inner() {
        match child.as_rule() {
            Rule::path_pattern => patterns.push(parse_path_pattern(child)),
            Rule::where_modifier => where_clause = Some(parse_where_modifier(child)),
            r => unreachable!("unexpected graph_pattern child: {:?}", r),
        }
    }
    ast::MatchStatement {
        patterns,
        where_clause,
    }
}

/// `path_pattern = { path_pattern_prefix? ~ path_pattern_expression }`
fn parse_path_pattern(pair: Pair<Rule>) -> ast::PathPattern {
    let mut prefix = None;
    let mut expr = None;
    for child in pair.into_inner() {
        match child.as_rule() {
            Rule::path_pattern_prefix => prefix = Some(parse_path_pattern_prefix(child)),
            Rule::path_pattern_expression => expr = Some(parse_path_pattern_expression(child)),
            r => unreachable!("unexpected path_pattern child: {:?}", r),
        }
    }
    ast::PathPattern {
        prefix,
        expr: expr.expect("path_pattern always has a path_pattern_expression"),
    }
}

/// `path_pattern_prefix = { path_search_prefix | path_mode_prefix }`
fn parse_path_pattern_prefix(pair: Pair<Rule>) -> ast::PathPatternPrefix {
    let inner = pair
        .into_inner()
        .next()
        .expect("path_pattern_prefix always has one child");
    match inner.as_rule() {
        // A bare mode prefix leaves the selector implicit (`ALL`).
        Rule::path_mode_prefix => ast::PathPatternPrefix {
            selector: None,
            restrictor: find_path_mode(inner).map(parse_path_mode),
        },
        Rule::path_search_prefix => parse_path_search_prefix(inner),
        r => unreachable!("unexpected path_pattern_prefix child: {:?}", r),
    }
}

/// The `path_mode` child of a prefix rule, which every mode-bearing rule has at
/// most one of.
fn find_path_mode(pair: Pair<Rule>) -> Option<Pair<Rule>> {
    pair.into_inner().find(|p| p.as_rule() == Rule::path_mode)
}

/// `path_search_prefix = { all_shortest_search | any_shortest_search | counted_shortest_search | all_search | any_search }`
fn parse_path_search_prefix(pair: Pair<Rule>) -> ast::PathPatternPrefix {
    use ast::PathSelector;
    let inner = pair
        .into_inner()
        .next()
        .expect("path_search_prefix always has one child");
    let rule = inner.as_rule();
    // Every alternative carries an optional `path_mode` and optional noise words;
    // the counted forms additionally carry the count and the `GROUP` flag.
    let count = inner
        .clone()
        .into_inner()
        .find(|p| p.as_rule() == Rule::int)
        .map(|p| {
            p.as_str()
                .parse::<u64>()
                .expect("path count is a non-negative integer")
        });
    let group = inner
        .clone()
        .into_inner()
        .any(|p| p.as_rule() == Rule::group_kw);
    let selector = match rule {
        Rule::all_search => PathSelector::All,
        Rule::any_search => PathSelector::Any(count),
        Rule::all_shortest_search => PathSelector::AllShortest,
        Rule::any_shortest_search => PathSelector::AnyShortest,
        Rule::counted_shortest_search => PathSelector::CountedShortest {
            count: count.expect("counted_shortest_search always has a count"),
            group,
        },
        r => unreachable!("unexpected path_search_prefix child: {:?}", r),
    };
    ast::PathPatternPrefix {
        selector: Some(selector),
        restrictor: find_path_mode(inner).map(parse_path_mode),
    }
}

/// `path_mode = { walk_kw | trail_kw | simple_kw | acyclic_kw }`
fn parse_path_mode(pair: Pair<Rule>) -> ast::PathRestrictor {
    use ast::PathRestrictor;
    let kw = pair
        .into_inner()
        .next()
        .expect("path_mode always has one keyword child");
    match kw.as_rule() {
        Rule::walk_kw => PathRestrictor::Walk,
        Rule::trail_kw => PathRestrictor::Trail,
        Rule::simple_kw => PathRestrictor::Simple,
        Rule::acyclic_kw => PathRestrictor::Acyclic,
        r => unreachable!("unexpected path_mode child: {:?}", r),
    }
}

/// `optional_match_statement = { "OPTIONAL" ~ match_statement }`
fn parse_optional_match_statement(pair: Pair<Rule>) -> ast::OptionalMatchStatement {
    let inner = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::match_statement)
        .expect("optional_match_statement needs match_statement");
    ast::OptionalMatchStatement {
        inner: parse_match_statement(inner),
    }
}

/// `return_statement = { "RETURN" ~ (star | named_expression) ~ ("," ~ named_expression)* ~ modifiers? }`
fn parse_return_statement(pair: Pair<Rule>) -> ast::ReturnStatement {
    let mut inner = pair.into_inner().peekable();
    let items = if inner.peek().map(|p| p.as_rule()) == Some(Rule::star) {
        inner.next();
        ast::ReturnItems::Star
    } else {
        let mut exprs = Vec::new();
        while inner.peek().map(|p| p.as_rule()) == Some(Rule::named_expression) {
            exprs.push(parse_named_expression(inner.next().unwrap()));
        }
        ast::ReturnItems::Expressions(exprs)
    };
    let modifiers = inner
        .find(|p| p.as_rule() == Rule::modifiers)
        .map(parse_modifiers);
    ast::ReturnStatement { items, modifiers }
}

/// `call_statement = { "CALL" ~ function_name ~ "()" }`
fn parse_call_statement(pair: Pair<Rule>) -> ast::CallStatement {
    let function = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::function_name)
        .map(parse_function_name)
        .expect("call_statement needs function_name");
    ast::CallStatement { function }
}

/// `with_statement = { "WITH" ~ (star | named_expression) ~ ("," ~ named_expression)* ~ where_modifier? ~ modifiers? }`
fn parse_with_statement(pair: Pair<Rule>) -> ast::WithStatement {
    let mut inner = pair.into_inner().peekable();
    let items = if inner.peek().map(|p| p.as_rule()) == Some(Rule::star) {
        inner.next();
        ast::ReturnItems::Star
    } else {
        let mut exprs = Vec::new();
        while inner.peek().map(|p| p.as_rule()) == Some(Rule::named_expression) {
            exprs.push(parse_named_expression(inner.next().unwrap()));
        }
        ast::ReturnItems::Expressions(exprs)
    };
    let where_clause = if inner.peek().map(|p| p.as_rule()) == Some(Rule::where_modifier) {
        inner.next().map(parse_where_modifier)
    } else {
        None
    };
    let modifiers = inner
        .find(|p| p.as_rule() == Rule::modifiers)
        .map(parse_modifiers);
    ast::WithStatement {
        items,
        where_clause,
        modifiers,
    }
}

/// `unwind_statement = { "UNWIND" ~ named_expression }`
fn parse_unwind_statement(pair: Pair<Rule>) -> ast::UnwindStatement {
    let expr = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::named_expression)
        .map(parse_named_expression)
        .expect("unwind_statement needs named_expression");
    ast::UnwindStatement { expression: expr }
}

/// `set_statement = { "SET" ~ set_expression ~ ("," ~ set_expression)* }`
fn parse_set_statement(pair: Pair<Rule>) -> ast::SetStatement {
    // `set_expression` is silent; its variants appear directly as children.
    let expressions = pair.into_inner().map(parse_set_expr).collect();
    ast::SetStatement { expressions }
}

/// `set_expression = _{ set_eq_expression | set_add_expression | set_label_expression }`
fn parse_set_expr(pair: Pair<Rule>) -> ast::SetExpr {
    match pair.as_rule() {
        Rule::set_eq_expression => ast::SetExpr::Eq(parse_set_eq_expression(pair)),
        Rule::set_add_expression => ast::SetExpr::Add(parse_set_add_expression(pair)),
        Rule::set_label_expression => ast::SetExpr::Label(parse_set_label_expression(pair)),
        r => unreachable!("unexpected set_expr rule: {:?}", r),
    }
}

/// `set_eq_expression = { set_eq_member_access ~ "=" ~ expression }`
fn parse_set_eq_expression(pair: Pair<Rule>) -> ast::SetEqExpression {
    let mut inner = pair.into_inner();
    let target = parse_set_eq_member_access(inner.next().expect("set_eq_expression needs target"));
    let value = parse_expression(inner.next().expect("set_eq_expression needs value"));
    ast::SetEqExpression { target, value }
}

/// `set_add_expression = { set_eq_member_access ~ "+=" ~ expression }`
fn parse_set_add_expression(pair: Pair<Rule>) -> ast::SetAddExpression {
    let mut inner = pair.into_inner();
    let target = parse_set_eq_member_access(inner.next().expect("set_add_expression needs target"));
    let value = parse_expression(inner.next().expect("set_add_expression needs value"));
    ast::SetAddExpression { target, value }
}

/// `set_label_expression = { ident ~ (":" ~ ident)+ }`
fn parse_set_label_expression(pair: Pair<Rule>) -> ast::SetLabelExpression {
    let mut idents: Vec<ast::Ident> = pair
        .into_inner()
        .filter(|p| p.as_rule() == Rule::ident)
        .map(|p| ast::Ident(p.as_str().to_string()))
        .collect();
    let subject = idents.remove(0);
    ast::SetLabelExpression {
        subject,
        labels: idents,
    }
}

/// `set_eq_member_access = { (("(" ~ ident ~ ")") | ident) ~ ("." ~ ident)* }`
fn parse_set_eq_member_access(pair: Pair<Rule>) -> ast::SetEqMemberAccess {
    let mut idents: Vec<ast::Ident> = pair
        .into_inner()
        .filter(|p| p.as_rule() == Rule::ident)
        .map(|p| ast::Ident(p.as_str().to_string()))
        .collect();
    let root = idents.remove(0);
    ast::SetEqMemberAccess {
        root,
        members: idents,
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Modifiers
// ─────────────────────────────────────────────────────────────────────────────

/// `where_modifier = { "WHERE" ~ expression }`
fn parse_where_modifier(pair: Pair<Rule>) -> ast::Expression {
    pair.into_inner()
        .find(|p| p.as_rule() == Rule::expression)
        .map(parse_expression)
        .expect("where_modifier needs expression")
}

/// `modifiers = { (limit ~ ((order_by ~ skip?) | (skip? ~ order_by?))) | (order_by ~ ((limit ~ skip?) | (skip? ~ limit?))) | (skip ~ ((order_by ~ limit?) | (limit? ~ order_by?))) }`
fn parse_modifiers(pair: Pair<Rule>) -> ast::Modifiers {
    let mut limit = None;
    let mut order_by = None;
    let mut skip = None;
    for child in pair.into_inner() {
        match child.as_rule() {
            Rule::limit => limit = Some(parse_limit(child)),
            Rule::order_by => order_by = Some(parse_order_by(child)),
            Rule::skip => skip = Some(parse_skip(child)),
            r => unreachable!("unexpected modifiers child: {:?}", r),
        }
    }
    ast::Modifiers {
        limit,
        order_by,
        skip,
    }
}

/// `limit = { limit_kw ~ expression }`
fn parse_limit(pair: Pair<Rule>) -> ast::Expression {
    pair.into_inner()
        .find(|p| p.as_rule() == Rule::expression)
        .map(parse_expression)
        .expect("limit needs expression")
}

/// `skip = { skip_kw ~ expression }`
fn parse_skip(pair: Pair<Rule>) -> ast::Expression {
    pair.into_inner()
        .find(|p| p.as_rule() == Rule::expression)
        .map(parse_expression)
        .expect("skip needs expression")
}

/// `order_by = { order_by_kw ~ (order_by_desc_expression | order_by_asc_expression) ~ ("," ~ (order_by_desc_expression | order_by_asc_expression))* }`
fn parse_order_by(pair: Pair<Rule>) -> ast::OrderBy {
    let items = pair
        .into_inner()
        .filter_map(|p| match p.as_rule() {
            Rule::order_by_asc_expression => Some(ast::OrderByItem::Asc(parse_order_by_asc(p))),
            Rule::order_by_desc_expression => Some(ast::OrderByItem::Desc(parse_order_by_desc(p))),
            _ => None, // skip order_by_kw
        })
        .collect();
    ast::OrderBy { items }
}

/// `order_by_asc_expression = { expression ~ ("ASCENDING" | "ASC")? }`
fn parse_order_by_asc(pair: Pair<Rule>) -> ast::Expression {
    pair.into_inner()
        .find(|p| p.as_rule() == Rule::expression)
        .map(parse_expression)
        .expect("order_by_asc_expression needs expression")
}

/// `order_by_desc_expression = { expression ~ ("DESCENDING" | "DESC") }`
fn parse_order_by_desc(pair: Pair<Rule>) -> ast::Expression {
    pair.into_inner()
        .find(|p| p.as_rule() == Rule::expression)
        .map(parse_expression)
        .expect("order_by_desc_expression needs expression")
}

// ─────────────────────────────────────────────────────────────────────────────
// Path patterns
// ─────────────────────────────────────────────────────────────────────────────

/// `path_pattern_expression = { path_factor ~ ((path_multiset_alternation_op | path_alternation_op) ~ path_factor | path_factor)* }`
fn parse_path_pattern_expression(pair: Pair<Rule>) -> ast::PathPatternExpression {
    let mut pairs = pair.into_inner().peekable();
    parse_path_expr(&mut pairs, 0)
}

/// Recursive Pratt parser for `path_pattern_expression`.
///
/// Precedence (lowest first):
///   1 — `|`   alternation          (left-associative)
///   2 — `|+|` multiset alternation (left-associative)
///   3 — implicit concat             (left-associative, no token consumed)
fn parse_path_expr<'i>(
    pairs: &mut std::iter::Peekable<impl Iterator<Item = Pair<'i, Rule>>>,
    min_prec: u8,
) -> ast::PathPatternExpression {
    let first = pairs
        .next()
        .expect("path_pattern_expression needs at least one path_factor");
    let mut lhs = ast::PathPatternExpression::Factor(parse_path_factor(first));

    loop {
        let (prec, implicit) = match pairs.peek().map(|p| p.as_rule()) {
            Some(Rule::path_alternation_op) => (1u8, false),
            Some(Rule::path_multiset_alternation_op) => (2, false),
            Some(Rule::path_factor) => (3, true),
            _ => break,
        };
        if prec < min_prec {
            break;
        }
        let op_rule = if implicit {
            Rule::path_factor
        } else {
            pairs.next().unwrap().as_rule()
        };
        let rhs = parse_path_expr(pairs, prec + 1);
        lhs = match op_rule {
            Rule::path_alternation_op => {
                let mut children = match lhs {
                    ast::PathPatternExpression::Alternative { children } => children,
                    other => vec![other],
                };
                children.push(rhs);
                ast::PathPatternExpression::Alternative { children }
            }
            Rule::path_multiset_alternation_op => {
                let mut children = match lhs {
                    ast::PathPatternExpression::Multiset { children } => children,
                    other => vec![other],
                };
                children.push(rhs);
                ast::PathPatternExpression::Multiset { children }
            }
            Rule::path_factor => {
                let mut children = match lhs {
                    ast::PathPatternExpression::Concat { children } => children,
                    other => vec![other],
                };
                children.push(rhs);
                ast::PathPatternExpression::Concat { children }
            }
            r => unreachable!("unexpected path op: {:?}", r),
        };
    }
    lhs
}

/// `path_factor = { path_primary ~ (path_quantifier_star | path_quantifier_plus | fixed_quantifier | general_quantifier)? ~ path_quantifier_question? }`
fn parse_path_factor(pair: Pair<Rule>) -> ast::PathFactor {
    PATH_FACTOR_PRATT
        .map_primary(|p| ast::PathFactor::Primary(parse_path_primary(p)))
        .map_postfix(|lhs, op| match op.as_rule() {
            Rule::path_quantifier_star => ast::PathFactor::Quantified {
                quantifier: ast::GraphPatternQuantifier::Star,
                inner: Box::new(lhs),
            },
            Rule::path_quantifier_plus => ast::PathFactor::Quantified {
                quantifier: ast::GraphPatternQuantifier::Plus,
                inner: Box::new(lhs),
            },
            Rule::fixed_quantifier => ast::PathFactor::Quantified {
                quantifier: ast::GraphPatternQuantifier::Fixed(parse_fixed_quantifier(op)),
                inner: Box::new(lhs),
            },
            Rule::general_quantifier => {
                let (lower, upper) = parse_general_quantifier(op);
                ast::PathFactor::Quantified {
                    quantifier: ast::GraphPatternQuantifier::General(lower, upper),
                    inner: Box::new(lhs),
                }
            }
            Rule::path_quantifier_question => ast::PathFactor::Optional(Box::new(lhs)),
            r => unreachable!("unexpected path_factor postfix: {:?}", r),
        })
        .parse(pair.into_inner())
}

/// `path_primary = { element_pattern | parenthesized_path_pattern_expression }`
fn parse_path_primary(pair: Pair<Rule>) -> ast::PathPrimary {
    let inner = pair
        .into_inner()
        .next()
        .expect("path_primary needs a child");
    match inner.as_rule() {
        Rule::element_pattern => ast::PathPrimary::Element(parse_element_pattern(inner)),
        Rule::parenthesized_path_pattern_expression => {
            ast::PathPrimary::Parenthesized(parse_parenthesized_path_pattern_expression(inner))
        }
        r => unreachable!("unexpected path_primary child: {:?}", r),
    }
}

/// `parenthesized_path_pattern_expression = { "(" ~ subpath_variable_declaration? ~ path_pattern_expression ~ ")" }`
fn parse_parenthesized_path_pattern_expression(
    pair: Pair<Rule>,
) -> ast::ParenthesizedPathPatternExpression {
    let mut variable = None;
    let mut expression = None;
    for child in pair.into_inner() {
        match child.as_rule() {
            Rule::subpath_variable_declaration => {
                variable = Some(parse_subpath_variable_declaration(child))
            }
            Rule::path_pattern_expression => {
                expression = Some(Box::new(parse_path_pattern_expression(child)))
            }
            r => unreachable!("unexpected parenthesized_path child: {:?}", r),
        }
    }
    ast::ParenthesizedPathPatternExpression {
        variable,
        expression: expression.expect("parenthesized_path needs path_pattern_expression"),
    }
}

/// `subpath_variable_declaration = { ident ~ "=" }`
fn parse_subpath_variable_declaration(pair: Pair<Rule>) -> ast::SubpathVariableDeclaration {
    let name = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::ident)
        .map(|p| ast::Ident(p.as_str().to_string()))
        .expect("subpath_variable_declaration needs ident");
    ast::SubpathVariableDeclaration { name }
}

/// `fixed_quantifier = { "{" ~ int ~ "}" }`
fn parse_fixed_quantifier(pair: Pair<Rule>) -> i128 {
    let int = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::int)
        .expect("fixed_quantifier needs int");
    parse_decimal_int(int)
}

/// `general_quantifier = { "{" ~ lower_bound? ~ "," ~ upper_bound? ~ "}" }`
fn parse_general_quantifier(pair: Pair<Rule>) -> (Option<i128>, Option<i128>) {
    let mut lower = None;
    let mut upper = None;
    for child in pair.into_inner() {
        match child.as_rule() {
            Rule::lower_bound => {
                let int = child.into_inner().next().expect("lower_bound needs int");
                lower = Some(parse_decimal_int(int));
            }
            Rule::upper_bound => {
                let int = child.into_inner().next().expect("upper_bound needs int");
                upper = Some(parse_decimal_int(int));
            }
            _ => {}
        }
    }
    (lower, upper)
}

// ─────────────────────────────────────────────────────────────────────────────
// Element patterns
// ─────────────────────────────────────────────────────────────────────────────

/// `element_pattern = { node_pattern | edge_pattern }`
fn parse_element_pattern(pair: Pair<Rule>) -> ast::ElementPattern {
    let inner = pair
        .into_inner()
        .next()
        .expect("element_pattern needs a child");
    match inner.as_rule() {
        Rule::node_pattern => ast::ElementPattern::Node(parse_node_pattern(inner)),
        Rule::edge_pattern => ast::ElementPattern::Edge(parse_edge_pattern(inner)),
        r => unreachable!("unexpected element_pattern child: {:?}", r),
    }
}

/// `node_pattern = { "(" ~ element_pattern_filler ~ ")" }`
fn parse_node_pattern(pair: Pair<Rule>) -> ast::NodePattern {
    let filler = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::element_pattern_filler)
        .map(parse_element_pattern_filler)
        .expect("node_pattern needs element_pattern_filler");
    ast::NodePattern { filler }
}

/// `element_pattern_filler = { ident? ~ is_label_expression? ~ element_pattern_predicate? }`
fn parse_element_pattern_filler(pair: Pair<Rule>) -> ast::ElementPatternFiller {
    let mut variable = None;
    let mut label = None;
    let mut predicate = None;
    for child in pair.into_inner() {
        match child.as_rule() {
            Rule::ident => variable = Some(ast::Ident(child.as_str().to_string())),
            Rule::is_label_expression => label = Some(parse_is_label_expression(child)),
            Rule::element_pattern_predicate => {
                predicate = Some(parse_element_pattern_predicate(child))
            }
            r => unreachable!("unexpected element_pattern_filler child: {:?}", r),
        }
    }
    ast::ElementPatternFiller {
        variable,
        label,
        predicate,
    }
}

/// `is_label_expression = { is_or_colon ~ label_expression }`
fn parse_is_label_expression(pair: Pair<Rule>) -> ast::IsLabelExpression {
    let expression = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::label_inclusion)
        .map(parse_label_inclusion)
        .expect("is_label_expression needs label_inclusion");
    ast::IsLabelExpression { expression }
}

/// `element_pattern_predicate = { element_property_specification }`
fn parse_element_pattern_predicate(pair: Pair<Rule>) -> ast::ElementPatternPredicate {
    let inner = pair
        .into_inner()
        .find(|p| {
            matches!(
                p.as_rule(),
                Rule::element_pattern_where_clause | Rule::element_property_specification
            )
        })
        .expect("element_pattern_predicate needs a where clause or property specification");
    match inner.as_rule() {
        Rule::element_pattern_where_clause => {
            let expr = inner
                .into_inner()
                .find(|p| p.as_rule() == Rule::expression)
                .map(parse_expression)
                .expect("element_pattern_where_clause needs expression");
            ast::ElementPatternPredicate::Where(expr)
        }
        _ => ast::ElementPatternPredicate::Properties(parse_element_property_specification(inner)),
    }
}

/// `element_property_specification = { "{" ~ property_key_value_pair_list ~ "}" }`
fn parse_element_property_specification(pair: Pair<Rule>) -> ast::ElementPropertySpecification {
    let list = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::property_key_value_pair_list)
        .map(parse_property_key_value_pair_list)
        .expect("element_property_specification needs pair_list");
    ast::ElementPropertySpecification { pairs: list }
}

/// `property_key_value_pair_list = { property_key_value_pair ~ ("," ~ property_key_value_pair)* }`
fn parse_property_key_value_pair_list(pair: Pair<Rule>) -> ast::PropertyKeyValuePairList {
    let pairs = pair
        .into_inner()
        .filter(|p| p.as_rule() == Rule::property_key_value_pair)
        .map(parse_property_key_value_pair)
        .collect();
    ast::PropertyKeyValuePairList { pairs }
}

/// `property_key_value_pair = { ident ~ ":" ~ expression }`
fn parse_property_key_value_pair(pair: Pair<Rule>) -> ast::PropertyKeyValuePair {
    let mut inner = pair.into_inner();
    let key = ast::Ident(
        inner
            .next()
            .expect("property_key_value_pair needs ident")
            .as_str()
            .to_string(),
    );
    let value = parse_expression(
        inner
            .next()
            .expect("property_key_value_pair needs expression"),
    );
    ast::PropertyKeyValuePair { key, value }
}

/// `edge_pattern = { full_edge_pattern | abbreviated_edge_pattern }`
fn parse_edge_pattern(pair: Pair<Rule>) -> ast::EdgePattern {
    let inner = pair
        .into_inner()
        .next()
        .expect("edge_pattern needs a child");
    match inner.as_rule() {
        Rule::full_edge_pattern => ast::EdgePattern::Full(parse_full_edge_pattern(inner)),
        Rule::abbreviated_edge_pattern => {
            ast::EdgePattern::Abbreviated(parse_abbreviated_edge_pattern(inner))
        }
        r => unreachable!("unexpected edge_pattern child: {:?}", r),
    }
}

/// `full_edge_pattern = { full_edge_pointing_left | full_edge_undirected | full_edge_pointing_right | full_edge_left_or_undirected | full_edge_undirected_or_right | full_edge_left_or_right | full_edge_any_direction }`
fn parse_full_edge_pattern(pair: Pair<Rule>) -> ast::FullEdgePattern {
    let inner = pair
        .into_inner()
        .next()
        .expect("full_edge_pattern needs a child");
    let rule = inner.as_rule();
    let filler = parse_full_edge_filler(inner);
    match rule {
        Rule::full_edge_pointing_left => ast::FullEdgePattern::PointingLeft(filler),
        Rule::full_edge_undirected => ast::FullEdgePattern::Undirected(filler),
        Rule::full_edge_pointing_right => ast::FullEdgePattern::PointingRight(filler),
        Rule::full_edge_left_or_undirected => ast::FullEdgePattern::LeftOrUndirected(filler),
        Rule::full_edge_undirected_or_right => ast::FullEdgePattern::UndirectedOrRight(filler),
        Rule::full_edge_left_or_right => ast::FullEdgePattern::LeftOrRight(filler),
        Rule::full_edge_any_direction => ast::FullEdgePattern::AnyDirection(filler),
        r => unreachable!("unexpected full_edge_pattern child: {:?}", r),
    }
}

/// Shared helper: extracts the [`ast::ElementPatternFiller`] from any `full_edge_*` pair.
fn parse_full_edge_filler(pair: Pair<Rule>) -> ast::ElementPatternFiller {
    pair.into_inner()
        .find(|p| p.as_rule() == Rule::element_pattern_filler)
        .map(parse_element_pattern_filler)
        .expect("full_edge variant needs element_pattern_filler")
}

/// `abbreviated_edge_pattern = { LEFT_ARROW | "~" | RIGHT_ARROW | LEFT_ARROW_TILDE | TILDE_RIGHT_ARROW | LEFT_MINUS_RIGHT | "-" }`
fn parse_abbreviated_edge_pattern(pair: Pair<Rule>) -> ast::AbbreviatedEdgePattern {
    let text = pair.as_str();
    let child_rule = pair.into_inner().next().map(|p| p.as_rule());
    match child_rule {
        Some(Rule::LEFT_ARROW) => ast::AbbreviatedEdgePattern::LeftArrow,
        Some(Rule::RIGHT_ARROW) => ast::AbbreviatedEdgePattern::RightArrow,
        Some(Rule::LEFT_ARROW_TILDE) => ast::AbbreviatedEdgePattern::LeftArrowTilde,
        Some(Rule::TILDE_RIGHT_ARROW) => ast::AbbreviatedEdgePattern::TildeRightArrow,
        Some(Rule::LEFT_MINUS_RIGHT) => ast::AbbreviatedEdgePattern::LeftMinusRight,
        // "~" and "-" are plain literals with no named child pair.
        None => match text {
            "~" => ast::AbbreviatedEdgePattern::Tilde,
            "-" => ast::AbbreviatedEdgePattern::Minus,
            other => unreachable!("unexpected abbreviated_edge_pattern text: {:?}", other),
        },
        Some(r) => unreachable!("unexpected abbreviated_edge_pattern child: {:?}", r),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Label expressions
// ─────────────────────────────────────────────────────────────────────────────

/// `label_inclusion = { label_alternative ~ (":" ~ label_expression)* }`
fn parse_label_inclusion(pair: Pair<Rule>) -> ast::LabelInclusion {
    let mut inner = pair.into_inner();
    let head = parse_label_alternative(
        inner
            .next()
            .expect("label_inclusion needs label_alternative"),
    );
    // Remaining children are label_inclusion conjuncts (after `:` separators).
    // `label_expression` is silent, so its child `label_inclusion` appears directly.
    let tail = inner
        .filter(|p| p.as_rule() == Rule::label_inclusion)
        .map(parse_label_inclusion)
        .collect();
    ast::LabelInclusion { head, tail }
}

/// `label_alternative = { label_atom ~ ("|" ~ label_expression)* }`
fn parse_label_alternative(pair: Pair<Rule>) -> ast::LabelAlternative {
    let mut inner = pair.into_inner();
    let head = parse_label_atom(inner.next().expect("label_alternative needs label_atom"));
    let alternatives = inner
        .filter(|p| p.as_rule() == Rule::label_inclusion)
        .map(parse_label_inclusion)
        .collect();
    ast::LabelAlternative { head, alternatives }
}

/// `label_atom = { label_group | ":"? ~ ident }`
fn parse_label_atom(pair: Pair<Rule>) -> ast::LabelAtom {
    let raw = pair.as_str();
    let child = pair.into_inner().next().expect("label_atom needs a child");
    match child.as_rule() {
        Rule::label_group => ast::LabelAtom::Group(parse_label_group(child)),
        Rule::ident => ast::LabelAtom::Ident {
            colon: raw.starts_with(':'),
            name: ast::Ident(child.as_str().to_string()),
        },
        r => unreachable!("unexpected label_atom child: {:?}", r),
    }
}

/// `label_group = { "(" ~ label_expression ~ ")" }`
fn parse_label_group(pair: Pair<Rule>) -> ast::LabelGroup {
    // `label_expression` is silent; the child is label_inclusion directly.
    let inner = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::label_inclusion)
        .map(parse_label_inclusion)
        .expect("label_group needs label_inclusion");
    ast::LabelGroup {
        inner: Box::new(inner),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Integer parsing helpers
// ─────────────────────────────────────────────────────────────────────────────

/// Records an out-of-range integer literal as a parse error.
///
/// The value is grammar-valid (an arbitrarily long run of digits) but does not
/// fit in `i128`, so it cannot be represented. Returns `0` as a placeholder so
/// AST construction can continue; the error is surfaced by [`finish_parse`].
fn record_int_overflow(pair: &Pair<Rule>) -> i128 {
    record_parse_error(custom_error(
        pair.as_span(),
        format!(
            "integer literal '{}' is out of range for a 128-bit signed integer",
            pair.as_str()
        ),
    ));
    0
}

/// Converts an `int = @{ ("+" | "-")? ~ ('0'..'9')+ }` pair to `i128`,
/// recording a parse error if it overflows.
fn parse_decimal_int(pair: Pair<Rule>) -> i128 {
    match pair.as_str().parse::<i128>() {
        Ok(value) => value,
        Err(_) => record_int_overflow(&pair),
    }
}

/// Strips a leading `+` or `-` sign from `s`, returning `(is_negative, rest)`.
fn strip_sign(s: &str) -> (bool, &str) {
    if let Some(rest) = s.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (false, rest)
    } else {
        (false, s)
    }
}

/// Converts an `octa_int = @{ ("+" | "-")? ~ "0o" ~ ('0'..'7')+ }` pair to
/// `i128`, recording a parse error if it overflows.
fn parse_octal_int(pair: Pair<Rule>) -> i128 {
    let (neg, rest) = strip_sign(pair.as_str());
    let digits = &rest[2..]; // strip "0o"
    match i128::from_str_radix(digits, 8) {
        Ok(value) => {
            if neg {
                -value
            } else {
                value
            }
        }
        Err(_) => record_int_overflow(&pair),
    }
}

/// Converts a `hexa_int = @{ ("+" | "-")? ~ "0x" ~ ('0'..'9' | 'a'..'f' | 'A'..'F')+ }`
/// pair to `i128`, recording a parse error if it overflows.
fn parse_hex_int(pair: Pair<Rule>) -> i128 {
    let (neg, rest) = strip_sign(pair.as_str());
    let digits = &rest[2..]; // strip "0x"
    match i128::from_str_radix(digits, 16) {
        Ok(value) => {
            if neg {
                -value
            } else {
                value
            }
        }
        Err(_) => record_int_overflow(&pair),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Expressions
// ─────────────────────────────────────────────────────────────────────────────

/// `expression = { prefix* ~ expression_term ~ postfix* ~ (infix ~ prefix? ~ expression_term ~ postfix*)* }`
///
/// `prefix`, `infix`, `postfix` are silent rules whose non-silent children appear
/// directly in the flat child list. We classify each child by its rule to
/// reconstruct the segmented structure.
fn parse_expression(pair: Pair<Rule>) -> ast::Expression {
    PRATT
        .map_primary(parse_expression_term)
        .map_prefix(|op, rhs| ast::Expression::Prefix {
            op: parse_prefix_op(op),
            expr: Box::new(rhs),
        })
        .map_postfix(|lhs, op| ast::Expression::Postfix {
            op: parse_postfix_op(op),
            expr: Box::new(lhs),
        })
        .map_infix(|lhs, op, rhs| ast::Expression::Infix {
            op: parse_infix_op(op),
            left: Box::new(lhs),
            right: Box::new(rhs),
        })
        .parse(pair.into_inner())
}

/// Maps prefix operator rules to [`ast::PrefixOp`]. `prefix = _{ negation | not }`
fn parse_prefix_op(pair: Pair<Rule>) -> ast::PrefixOp {
    match pair.as_rule() {
        Rule::negation => ast::PrefixOp::Negation,
        Rule::not => ast::PrefixOp::Not,
        r => unreachable!("unexpected prefix rule: {:?}", r),
    }
}

/// Maps postfix operator rules to [`ast::PostfixOp`]. `postfix = _{ is_null | is_not_null | member_access | range_access | range_access_to | index_access }`
fn parse_postfix_op(pair: Pair<Rule>) -> ast::PostfixOp {
    match pair.as_rule() {
        Rule::is_null => ast::PostfixOp::IsNull,
        Rule::is_not_null => ast::PostfixOp::IsNotNull,
        Rule::member_access => ast::PostfixOp::MemberAccess(parse_member_access(pair)),
        Rule::range_access => ast::PostfixOp::RangeAccess(parse_range_access(pair)),
        Rule::range_access_to => ast::PostfixOp::RangeAccessTo(parse_range_access_to(pair)),
        Rule::index_access => ast::PostfixOp::IndexAccess(parse_index_access(pair)),
        r => unreachable!("unexpected postfix rule: {:?}", r),
    }
}

/// Maps infix operator rules to [`ast::InfixOp`]. `infix = _{ addition | subtraction | multiplication | division | modulo | exponent | or | and | xor | equal | different | in_ | not_in | superior_equal | inferior_equal | superior | inferior }`
fn parse_infix_op(pair: Pair<Rule>) -> ast::InfixOp {
    match pair.as_rule() {
        Rule::addition => ast::InfixOp::Addition,
        Rule::subtraction => ast::InfixOp::Subtraction,
        Rule::multiplication => ast::InfixOp::Multiplication,
        Rule::division => ast::InfixOp::Division,
        Rule::modulo => ast::InfixOp::Modulo,
        Rule::exponent => ast::InfixOp::Exponent,
        Rule::or => ast::InfixOp::Or,
        Rule::and => ast::InfixOp::And,
        Rule::xor => ast::InfixOp::Xor,
        Rule::equal => ast::InfixOp::Equal,
        Rule::different => ast::InfixOp::Different,
        Rule::in_ => ast::InfixOp::In,
        Rule::not_in => ast::InfixOp::NotIn,
        Rule::superior_equal => ast::InfixOp::SuperiorEqual,
        Rule::inferior_equal => ast::InfixOp::InferiorEqual,
        Rule::superior => ast::InfixOp::Superior,
        Rule::inferior => ast::InfixOp::Inferior,
        r => unreachable!("unexpected infix rule: {:?}", r),
    }
}

/// `expression_term = { null_lit | true_lit | false_lit | num | hexa_int | octa_int | int | string_literal | map | array | label_check_expression | parameter | parenthesised_expression | function_call | function_star | ident }`
fn parse_expression_term(pair: Pair<Rule>) -> ast::Expression {
    let raw = pair.as_str();
    let term = match pair.into_inner().next() {
        // null_lit / true_lit / false_lit are silent — no child pair produced.
        None => match raw {
            "null" => ast::ExpressionTerm::Null,
            "true" => ast::ExpressionTerm::True,
            "false" => ast::ExpressionTerm::False,
            other => unreachable!("unexpected childless expression_term: {:?}", other),
        },
        Some(child) => match child.as_rule() {
            // Parentheses carry no semantic content — unwrap to the inner expression.
            Rule::parenthesised_expression => return *parse_parenthesised_expression(child),
            Rule::num => ast::ExpressionTerm::Num(
                child.as_str().parse::<f64>().expect("num is a valid float"),
            ),
            Rule::hexa_int => ast::ExpressionTerm::Int(parse_hex_int(child)),
            Rule::octa_int => ast::ExpressionTerm::Int(parse_octal_int(child)),
            Rule::int => ast::ExpressionTerm::Int(parse_decimal_int(child)),
            Rule::string_literal => ast::ExpressionTerm::String(parse_string_literal(child)),
            Rule::map => ast::ExpressionTerm::Map(parse_map(child)),
            Rule::array => ast::ExpressionTerm::Array(parse_array(child)),
            Rule::list_comprehension => {
                ast::ExpressionTerm::ListComprehension(parse_list_comprehension(child))
            }
            Rule::label_check_expression => {
                ast::ExpressionTerm::LabelCheck(parse_label_check_expression(child))
            }
            Rule::parameter => ast::ExpressionTerm::Parameter(parse_parameter(child)),
            Rule::function_call => ast::ExpressionTerm::FunctionCall(parse_function_call(child)),
            Rule::function_star => ast::ExpressionTerm::FunctionStar(parse_function_star(child)),
            Rule::exists_expression => {
                let subquery = child
                    .into_inner()
                    .find(|p| p.as_rule() == Rule::subquery)
                    .expect("exists_expression needs subquery");
                ast::ExpressionTerm::Exists(Box::new(parse_subquery(subquery)))
            }
            Rule::subquery => ast::ExpressionTerm::Subquery(Box::new(parse_subquery(child))),
            Rule::ident => ast::ExpressionTerm::Ident(ast::Ident(child.as_str().to_string())),
            r => unreachable!("unexpected expression_term child rule: {:?}", r),
        },
    };
    ast::Expression::Term(term)
}

/// `named_expression = { (expression ~ "AS" ~ ident) | expression }`
fn parse_named_expression(pair: Pair<Rule>) -> ast::NamedExpression {
    let mut inner = pair.into_inner();
    let expression = parse_expression(inner.next().expect("named_expression needs expression"));
    // If present, the next child is the alias ident (after the silent "AS" keyword).
    let alias = inner
        .find(|p| p.as_rule() == Rule::ident)
        .map(|p| ast::Ident(p.as_str().to_string()));
    ast::NamedExpression { expression, alias }
}

/// `member_access = { ("." ~ (ident | string_literal))+ }`
fn parse_member_access(pair: Pair<Rule>) -> ast::MemberAccess {
    let members = pair
        .into_inner()
        .map(|p| match p.as_rule() {
            Rule::ident => ast::MemberAccessKey::Ident(ast::Ident(p.as_str().to_string())),
            Rule::string_literal => ast::MemberAccessKey::String(parse_string_literal(p)),
            r => unreachable!("unexpected member_access child: {:?}", r),
        })
        .collect();
    ast::MemberAccess { members }
}

/// `index_access = { "[" ~ expression ~ "]" }`
fn parse_index_access(pair: Pair<Rule>) -> Box<ast::Expression> {
    pair.into_inner()
        .find(|p| p.as_rule() == Rule::expression)
        .map(|p| Box::new(parse_expression(p)))
        .expect("index_access needs expression")
}

/// `range_access = { "[" ~ expression ~ ".." ~ expression? ~ "]" }`
fn parse_range_access(pair: Pair<Rule>) -> ast::RangeAccess {
    // `range_access = { "[" ~ expression ~ ".." ~ expression? ~ "]" }`
    // Two expression children possible; the ".." literal is not a named child.
    let mut exprs: Vec<Box<ast::Expression>> = pair
        .into_inner()
        .filter(|p| p.as_rule() == Rule::expression)
        .map(|p| Box::new(parse_expression(p)))
        .collect();
    let to = if exprs.len() > 1 { exprs.pop() } else { None };
    let from = exprs
        .pop()
        .expect("range_access needs at least one expression");
    ast::RangeAccess { from, to }
}

/// `range_access_to = { "[" ~ ".." ~ expression ~ "]" }`
fn parse_range_access_to(pair: Pair<Rule>) -> Box<ast::Expression> {
    pair.into_inner()
        .find(|p| p.as_rule() == Rule::expression)
        .map(|p| Box::new(parse_expression(p)))
        .expect("range_access_to needs expression")
}

/// `label_check_expression = { ident ~ (":" ~ ident)+ }`
fn parse_label_check_expression(pair: Pair<Rule>) -> ast::LabelCheckExpression {
    let mut idents: Vec<ast::Ident> = pair
        .into_inner()
        .filter(|p| p.as_rule() == Rule::ident)
        .map(|p| ast::Ident(p.as_str().to_string()))
        .collect();
    let subject = idents.remove(0);
    ast::LabelCheckExpression {
        subject,
        labels: idents,
    }
}

/// `parenthesised_expression = { "(" ~ expression ~ ")" }`
fn parse_parenthesised_expression(pair: Pair<Rule>) -> Box<ast::Expression> {
    pair.into_inner()
        .find(|p| p.as_rule() == Rule::expression)
        .map(|p| Box::new(parse_expression(p)))
        .expect("parenthesised_expression needs expression")
}

/// `function_name = { ident ~ ("." ~ ident)* }`
fn parse_function_name(pair: Pair<Rule>) -> ast::FunctionName {
    let parts = pair
        .into_inner()
        .filter(|p| p.as_rule() == Rule::ident)
        .map(|p| ast::Ident(p.as_str().to_string()))
        .collect();
    ast::FunctionName { parts }
}

/// `function_call = { function_name ~ "(" ~ (expression ~ ("," ~ expression)*)? ~ ")" }`
fn parse_function_call(pair: Pair<Rule>) -> ast::FunctionCall {
    let mut inner = pair.into_inner();
    let name = parse_function_name(inner.next().expect("function_call needs function_name"));
    let args = inner
        .filter(|p| p.as_rule() == Rule::expression)
        .map(parse_expression)
        .collect();
    ast::FunctionCall { name, args }
}

/// `function_star = { function_name ~ "(" ~ "*" ~ ")" }`
fn parse_function_star(pair: Pair<Rule>) -> ast::FunctionStar {
    let name = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::function_name)
        .map(parse_function_name)
        .expect("function_star needs function_name");
    ast::FunctionStar { name }
}

/// `string_literal = ${ ("'" ~ inner_single ~ "'") | ("\"" ~ inner_double ~ "\"") | ("`" ~ inner_tick ~ "`") }`
fn parse_string_literal(pair: Pair<Rule>) -> String {
    let inner = pair
        .into_inner()
        .next()
        .expect("string_literal needs inner content");
    unescape(inner)
}

/// Processes the raw content of an `inner_single`, `inner_double`, or `inner_tick` pair,
/// replacing every escape sequence with the corresponding character.
///
/// Recognised sequences (identical across all three quote styles):
/// `\\`, `\"`, `\'`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`, `\uXXXX`.
fn unescape(pair: Pair<Rule>) -> String {
    let s = pair.as_str();
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next().expect("escape sequence is never trailing") {
            '"' => out.push('"'),
            '\'' => out.push('\''),
            '\\' => out.push('\\'),
            '/' => out.push('/'),
            'b' => out.push('\x08'),
            'f' => out.push('\x0C'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'u' => {
                let hex: String = chars.by_ref().take(4).collect();
                let codepoint =
                    u32::from_str_radix(&hex, 16).expect("\\uXXXX escape contains four hex digits");
                // The grammar guarantees four hex digits but not that they form
                // a Unicode scalar value: the surrogate range U+D800..=U+DFFF
                // is rejected by `char::from_u32`.
                match char::from_u32(codepoint) {
                    Some(ch) => out.push(ch),
                    None => {
                        record_parse_error(custom_error(
                            pair.as_span(),
                            format!(
                                "invalid Unicode escape '\\u{hex}': not a Unicode scalar value"
                            ),
                        ));
                        out.push('\u{FFFD}');
                    }
                }
            }
            other => unreachable!("unexpected escape character: {:?}", other),
        }
    }
    out
}

/// `map = { "{" ~ "}" | "{" ~ pair ~ ("," ~ pair)* ~ "}" }`
fn parse_map(pair: Pair<Rule>) -> ast::Map {
    let pairs = pair
        .into_inner()
        .filter(|p| p.as_rule() == Rule::pair)
        .map(parse_map_pair)
        .collect();
    ast::Map { pairs }
}

/// `pair = { (ident | string_literal) ~ ":" ~ expression }`
fn parse_map_pair(pair: Pair<Rule>) -> ast::Pair {
    let mut inner = pair.into_inner();
    let key_pair = inner.next().expect("pair needs a key");
    let key = match key_pair.as_rule() {
        Rule::ident => ast::PairKey::Ident(ast::Ident(key_pair.as_str().to_string())),
        Rule::string_literal => ast::PairKey::String(parse_string_literal(key_pair)),
        r => unreachable!("unexpected pair key rule: {:?}", r),
    };
    let value = parse_expression(inner.next().expect("pair needs an expression value"));
    ast::Pair { key, value }
}

/// `array = { "[" ~ "]" | "[" ~ expression ~ ("," ~ expression)* ~ "]" }`
fn parse_array(pair: Pair<Rule>) -> ast::Array {
    let elements = pair
        .into_inner()
        .filter(|p| p.as_rule() == Rule::expression)
        .map(parse_expression)
        .collect();
    ast::Array { elements }
}

/// `list_comprehension = { "[" ~ ident ~ "IN" ~ expression ~ ("WHERE" ~ expression)? ~ "|" ~ expression ~ "]" }`
///
/// The `"IN"`/`"WHERE"`/`"|"` keywords are literals and produce no child pairs, so the
/// inner pairs are: the loop `ident`, then either two expressions (source, body) or
/// three (source, filter, body).
fn parse_list_comprehension(pair: Pair<Rule>) -> ast::ListComprehension {
    let mut inner = pair.into_inner();
    let var = ast::Ident(
        inner
            .next()
            .filter(|p| p.as_rule() == Rule::ident)
            .expect("list_comprehension needs a loop variable")
            .as_str()
            .to_string(),
    );
    let exprs: Vec<ast::Expression> = inner
        .filter(|p| p.as_rule() == Rule::expression)
        .map(parse_expression)
        .collect();
    let (source, filter, projection) = match exprs.as_slice() {
        [source, projection] => (source.clone(), None, projection.clone()),
        [source, filter, projection] => {
            (source.clone(), Some(Box::new(filter.clone())), projection.clone())
        }
        _ => unreachable!("list_comprehension must have 2 or 3 expressions"),
    };
    ast::ListComprehension {
        var,
        source: Box::new(source),
        filter,
        projection: Box::new(projection),
    }
}

/// `parameter = { "$" ~ parameter_name }`
fn parse_parameter(pair: Pair<Rule>) -> ast::Parameter {
    let name = pair
        .into_inner()
        .find(|p| p.as_rule() == Rule::parameter_name)
        .expect("parameter needs parameter_name");
    ast::Parameter {
        name: ast::ParameterName(name.as_str().to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Constructs an [`ast::Ident`] from a string slice.
    fn ident(s: &str) -> ast::Ident {
        ast::Ident(s.to_string())
    }

    #[test]
    fn match_return_star() {
        let q = parse_query("MATCH () RETURN *").unwrap();
        assert_eq!(q.statements.len(), 2);
        assert!(matches!(q.statements[0], ast::Statement::Match(_)));
        assert!(matches!(
            q.statements[1],
            ast::Statement::Return(ast::ReturnStatement {
                items: ast::ReturnItems::Star,
                ..
            })
        ));
    }

    #[test]
    fn match_where_return_named() {
        let q = parse_query("MATCH (n :Person) WHERE n.age > 18 RETURN n AS person").unwrap();
        assert_eq!(q.statements.len(), 2);
        let ast::Statement::Match(m) = &q.statements[0] else {
            panic!("expected match");
        };
        assert!(m.where_clause.is_some());
        let ast::Statement::Return(r) = &q.statements[1] else {
            panic!("expected return");
        };
        let ast::ReturnItems::Expressions(exprs) = &r.items else {
            panic!("expected expressions");
        };
        assert_eq!(exprs.len(), 1);
        assert_eq!(exprs[0].alias, Some(ident("person")));
    }

    #[test]
    fn optional_match() {
        let q = parse_query("OPTIONAL MATCH ()-[]->() RETURN *").unwrap();
        assert!(matches!(q.statements[0], ast::Statement::OptionalMatch(_)));
    }

    /// The prefix of the first path pattern of the first `MATCH` in `query`.
    fn match_prefix(query: &str) -> Option<ast::PathPatternPrefix> {
        let q = parse_query(query).unwrap();
        let ast::Statement::Match(m) = &q.statements[0] else {
            panic!("expected match");
        };
        m.patterns[0].prefix
    }

    /// A prefix with both components spelled out.
    fn prefix(
        selector: Option<ast::PathSelector>,
        restrictor: Option<ast::PathRestrictor>,
    ) -> Option<ast::PathPatternPrefix> {
        Some(ast::PathPatternPrefix {
            selector,
            restrictor,
        })
    }

    #[test]
    fn match_without_prefix_has_none() {
        assert_eq!(match_prefix("MATCH (a)-[e]->(b) RETURN a, b"), None);
    }

    #[test]
    fn bare_path_modes_parse_without_a_selector() {
        use ast::PathRestrictor as R;
        for (query, restrictor) in [
            ("MATCH WALK (a)-[e]->*(b) RETURN a, b", R::Walk),
            ("MATCH TRAIL (a)-[e]->*(b) RETURN a, b", R::Trail),
            ("MATCH SIMPLE (a)-[e]->+(b) RETURN a, b", R::Simple),
            ("MATCH ACYCLIC (a)-[e]->+(b) RETURN a, b", R::Acyclic),
        ] {
            assert_eq!(match_prefix(query), prefix(None, Some(restrictor)), "{query}");
        }
    }

    #[test]
    fn path_search_prefixes_parse() {
        use ast::PathRestrictor as R;
        use ast::PathSelector as S;
        for (query, selector, restrictor) in [
            ("MATCH ALL (a)-[e]->*(b) RETURN a", S::All, None),
            (
                "MATCH ALL TRAIL PATHS (a)-[e]->*(b) RETURN a",
                S::All,
                Some(R::Trail),
            ),
            ("MATCH ANY (a)-[e]->*(b) RETURN a", S::Any(None), None),
            (
                "MATCH ANY 2 ACYCLIC (a)-[e]->*(b) RETURN a",
                S::Any(Some(2)),
                Some(R::Acyclic),
            ),
            (
                "MATCH ALL SHORTEST (a)-[e]->*(b) RETURN a",
                S::AllShortest,
                None,
            ),
            (
                "MATCH ANY SHORTEST WALK PATH (a)-[e]->*(b) RETURN a",
                S::AnyShortest,
                Some(R::Walk),
            ),
            (
                "MATCH SHORTEST 3 (a)-[e]->*(b) RETURN a",
                S::CountedShortest {
                    count: 3,
                    group: false,
                },
                None,
            ),
            (
                "MATCH SHORTEST 3 PATHS GROUP (a)-[e]->*(b) RETURN a",
                S::CountedShortest {
                    count: 3,
                    group: true,
                },
                None,
            ),
        ] {
            assert_eq!(
                match_prefix(query),
                prefix(Some(selector), restrictor),
                "{query}"
            );
        }
    }

    /// Bare `SHORTEST` is not ISO GQL — it needs `ALL`, `ANY`, or a count.
    #[test]
    fn bare_shortest_is_rejected() {
        assert!(parse_query("MATCH SHORTEST (a)-[e]->*(b) RETURN a, b").is_err());
    }

    /// The prefix binds to its own path pattern, not to the whole `MATCH`.
    #[test]
    fn comma_separated_patterns_carry_independent_prefixes() {
        use ast::PathRestrictor as R;
        use ast::PathSelector as S;
        let q = parse_query("MATCH ALL TRAIL (a)-[e]->*(b), ANY (c)-[f]->*(d) RETURN a").unwrap();
        let ast::Statement::Match(m) = &q.statements[0] else {
            panic!("expected match");
        };
        assert_eq!(m.patterns.len(), 2);
        assert_eq!(m.patterns[0].prefix, prefix(Some(S::All), Some(R::Trail)));
        assert_eq!(m.patterns[1].prefix, prefix(Some(S::Any(None)), None));
    }

    #[test]
    fn optional_match_carries_prefix() {
        let q = parse_query("OPTIONAL MATCH TRAIL (a)-[e]->*(b) RETURN a, b").unwrap();
        let ast::Statement::OptionalMatch(om) = &q.statements[0] else {
            panic!("expected optional match");
        };
        assert_eq!(
            om.inner.patterns[0].prefix,
            prefix(None, Some(ast::PathRestrictor::Trail))
        );
    }

    /// The predicate of the first node pattern's filler in `MATCH <pattern> …`.
    fn first_node_predicate(query: &str) -> Option<ast::ElementPatternPredicate> {
        let q = parse_query(query).unwrap();
        let ast::Statement::Match(m) = &q.statements[0] else {
            panic!("expected match");
        };
        let ast::PathPatternExpression::Factor(ast::PathFactor::Primary(
            ast::PathPrimary::Element(ast::ElementPattern::Node(np)),
        )) = &m.patterns[0].expr
        else {
            panic!("expected a single node pattern");
        };
        np.filler.predicate.clone()
    }

    #[test]
    fn element_where_predicate_parses_as_where() {
        let pred = first_node_predicate("MATCH (n:Person WHERE n.age > 30) RETURN n")
            .expect("node should carry a predicate");
        assert!(
            matches!(pred, ast::ElementPatternPredicate::Where(_)),
            "expected a WHERE predicate, got {pred:?}"
        );
    }

    #[test]
    fn element_property_spec_parses_as_properties() {
        let pred = first_node_predicate("MATCH (n:Person {age: 30}) RETURN n")
            .expect("node should carry a predicate");
        assert!(
            matches!(pred, ast::ElementPatternPredicate::Properties(_)),
            "expected a property specification, got {pred:?}"
        );
    }

    #[test]
    fn return_with_limit_and_order_by() {
        let q = parse_query("MATCH (n :Person) RETURN n.name ORDER BY n.name LIMIT 10").unwrap();
        let ast::Statement::Return(r) = &q.statements[1] else {
            panic!("expected return");
        };
        let mods = r.modifiers.as_ref().expect("expected modifiers");
        assert!(mods.limit.is_some());
        assert!(mods.order_by.is_some());
    }

    #[test]
    fn with_statement() {
        let q = parse_query("MATCH () WITH 1 AS x WHERE x = true RETURN x").unwrap();
        assert!(matches!(q.statements[1], ast::Statement::With(_)));
    }

    #[test]
    fn set_statement_eq() {
        let q = parse_query("MATCH (n :Person) SET n.age = 42").unwrap();
        let ast::Statement::Set(s) = &q.statements[1] else {
            panic!("expected set");
        };
        assert_eq!(s.expressions.len(), 1);
        assert!(matches!(s.expressions[0], ast::SetExpr::Eq(_)));
    }

    #[test]
    fn expression_binary_ops() {
        let q = parse_query("RETURN 1 + 2 * 3").unwrap();
        let ast::Statement::Return(r) = &q.statements[0] else {
            panic!("expected return");
        };
        let ast::ReturnItems::Expressions(exprs) = &r.items else {
            panic!("expected expressions");
        };
        assert!(matches!(exprs[0].expression, ast::Expression::Infix { .. }));
    }

    #[test]
    fn node_with_property_map() {
        let q = parse_query("MATCH ({name: 'Alice'}) RETURN *").unwrap();
        let ast::Statement::Match(m) = &q.statements[0] else {
            panic!("expected match");
        };
        assert_eq!(m.patterns.len(), 1);
    }

    #[test]
    fn directed_edge_patterns() {
        parse_query("MATCH ()-[]->()\nRETURN *").unwrap();
        parse_query("MATCH ()<-[]-()\nRETURN *").unwrap();
        parse_query("MATCH ()-[]-()\nRETURN *").unwrap();
    }

    #[test]
    fn abbreviated_edges() {
        parse_query("MATCH ()->()\nRETURN *").unwrap();
        parse_query("MATCH ()<-()\nRETURN *").unwrap();
    }

    #[test]
    fn label_expression_alternation() {
        parse_query("MATCH (n :Person|Animal)\nRETURN *").unwrap();
    }

    #[test]
    fn quantified_path() {
        parse_query("MATCH ()(()-[]->())+ ()\nRETURN *").unwrap();
    }

    #[test]
    fn function_call_in_return() {
        let q = parse_query("MATCH (n :Person) RETURN count(n), n.name").unwrap();
        let ast::Statement::Return(r) = &q.statements[1] else {
            panic!("expected return");
        };
        let ast::ReturnItems::Expressions(exprs) = &r.items else {
            panic!("expected expressions");
        };
        assert_eq!(exprs.len(), 2);
    }

    #[test]
    fn null_true_false_literals() {
        let q = parse_query("RETURN null, true, false").unwrap();
        let ast::Statement::Return(r) = &q.statements[0] else {
            panic!("expected return");
        };
        let ast::ReturnItems::Expressions(exprs) = &r.items else {
            panic!("expected expressions");
        };
        assert!(matches!(
            exprs[0].expression,
            ast::Expression::Term(ast::ExpressionTerm::Null)
        ));
        assert!(matches!(
            exprs[1].expression,
            ast::Expression::Term(ast::ExpressionTerm::True)
        ));
        assert!(matches!(
            exprs[2].expression,
            ast::Expression::Term(ast::ExpressionTerm::False)
        ));
    }

    #[test]
    fn parameter_in_expression() {
        let q = parse_query("MATCH () WHERE $id > 0 RETURN *").unwrap();
        assert!(q.statements.len() >= 2);
    }

    #[test]
    fn unwind_statement() {
        let q = parse_query("UNWIND [1, 2, 3] AS x RETURN x").unwrap();
        assert!(matches!(q.statements[0], ast::Statement::Unwind(_)));
    }

    #[test]
    fn call_statement() {
        let q = parse_query("CALL db.labels() RETURN *").unwrap();
        assert!(matches!(q.statements[0], ast::Statement::Call(_)));
    }

    #[test]
    fn string_literal_variants() {
        parse_query("RETURN 'hello', \"world\", `tick`").unwrap();
    }

    #[test]
    fn string_literal_escape_sequences() {
        let q = parse_query(r#"RETURN 'a\nb', "c\td", `e\\f`, 'A'"#).unwrap();
        let ast::Statement::Return(r) = &q.statements[0] else {
            panic!("expected return");
        };
        let ast::ReturnItems::Expressions(exprs) = &r.items else {
            panic!("expected expressions");
        };
        let s = |e: &ast::NamedExpression| match &e.expression {
            ast::Expression::Term(ast::ExpressionTerm::String(v)) => v.clone(),
            other => panic!("expected string, got {:?}", other),
        };
        assert_eq!(s(&exprs[0]), "a\nb");
        assert_eq!(s(&exprs[1]), "c\td");
        assert_eq!(s(&exprs[2]), r"e\f");
        assert_eq!(s(&exprs[3]), "A");
    }

    /// Returns the `i128` value of the sole returned integer literal.
    fn sole_returned_int(query: &str) -> i128 {
        let q = parse_query(query).unwrap();
        let ast::Statement::Return(r) = &q.statements[0] else {
            panic!("expected return");
        };
        let ast::ReturnItems::Expressions(exprs) = &r.items else {
            panic!("expected expressions");
        };
        match &exprs[0].expression {
            ast::Expression::Term(ast::ExpressionTerm::Int(v)) => *v,
            other => panic!("expected int literal, got {other:?}"),
        }
    }

    #[test]
    fn int_literals_at_i128_bounds_parse() {
        assert_eq!(
            sole_returned_int("RETURN 170141183460469231731687303715884105727"),
            i128::MAX
        );
        assert_eq!(
            sole_returned_int("RETURN -170141183460469231731687303715884105728"),
            i128::MIN
        );
        assert_eq!(sole_returned_int("RETURN 0o17"), 0o17);
        assert_eq!(sole_returned_int("RETURN 0xDEAD"), 0xDEAD);
    }

    #[test]
    fn decimal_int_overflow_is_error() {
        assert!(parse_query("RETURN 9999999999999999999999999999999999999999999").is_err());
    }

    #[test]
    fn hex_int_overflow_is_error() {
        assert!(parse_query("RETURN 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF").is_err());
    }

    #[test]
    fn octal_int_overflow_is_error() {
        assert!(parse_query("RETURN 0o7777777777777777777777777777777777777777777").is_err());
    }

    #[test]
    fn quantifier_bound_overflow_is_error() {
        assert!(
            parse_query(
                "MATCH ()-[:P31]->{0,999999999999999999999999999999999999999999999}() RETURN *"
            )
            .is_err()
        );
    }

    #[test]
    fn non_octal_digit_is_parse_error() {
        // `0o8` is no longer accepted by the grammar (octal digits are 0-7).
        assert!(parse_query("RETURN 0o8").is_err());
    }

    #[test]
    fn surrogate_unicode_escape_is_error() {
        // U+D800 is a lone surrogate: four valid hex digits, but not a scalar.
        assert!(parse_query(r#"RETURN "\uD800""#).is_err());
    }

    #[test]
    fn valid_unicode_escape_parses() {
        // Exercises the `\uXXXX` branch with valid scalars (U+0041 'A', U+00E9).
        let query = "RETURN \"\\u0041\\u00e9\"".to_string();
        let q = parse_query(&query).unwrap();
        let ast::Statement::Return(r) = &q.statements[0] else {
            panic!("expected return");
        };
        let ast::ReturnItems::Expressions(exprs) = &r.items else {
            panic!("expected expressions");
        };
        let ast::Expression::Term(ast::ExpressionTerm::String(v)) = &exprs[0].expression else {
            panic!("expected string");
        };
        assert_eq!(v, "A\u{e9}");
    }

    #[test]
    fn parse_error_does_not_leak_into_next_parse() {
        // A recorded error must be drained so a subsequent valid query succeeds.
        assert!(parse_query(r#"RETURN "\uD800""#).is_err());
        assert!(parse_query("RETURN 42").is_ok());
    }

    #[test]
    fn map_and_array_literals() {
        parse_query("RETURN {a: 1, b: 2}, [1, 2, 3]").unwrap();
    }

    /// Returns the `WHERE` expression of the first `MATCH` in `query`.
    fn match_where(query: &str) -> ast::Expression {
        let q = parse_query(query).unwrap();
        let ast::Statement::Match(m) = &q.statements[0] else {
            panic!("expected match");
        };
        m.where_clause.clone().expect("expected WHERE clause")
    }

    #[test]
    fn exists_subquery_braces_and_parens() {
        for delim in [
            "MATCH (a) WHERE EXISTS { MATCH (a)-[]->(b) } RETURN a",
            "MATCH (a) WHERE EXISTS ( MATCH (a)-[]->(b) ) RETURN a",
        ] {
            let ast::Expression::Term(ast::ExpressionTerm::Exists(sub)) = match_where(delim) else {
                panic!("expected EXISTS subquery term for {delim:?}");
            };
            assert!(matches!(sub.statements[0], ast::Statement::Match(_)));
        }
    }

    #[test]
    fn exists_subquery_bare_pattern_is_implicit_match() {
        // No `MATCH` keyword: the body is a bare graph pattern wrapped in an
        // implicit `Statement::Match`.
        let ast::Expression::Term(ast::ExpressionTerm::Exists(sub)) =
            match_where("MATCH (a) WHERE EXISTS { (a)-[:KNOWS]->(b) } RETURN a")
        else {
            panic!("expected EXISTS subquery term");
        };
        assert_eq!(sub.statements.len(), 1);
        assert!(matches!(sub.statements[0], ast::Statement::Match(_)));
    }

    #[test]
    fn in_subquery_braces_and_parens() {
        for delim in [
            "MATCH (a) WHERE a.x IN ( MATCH (c) RETURN c.y ) RETURN a",
            "MATCH (a) WHERE a.x IN { MATCH (c) RETURN c.y } RETURN a",
        ] {
            let ast::Expression::Infix { op, right, .. } = match_where(delim) else {
                panic!("expected infix IN for {delim:?}");
            };
            assert_eq!(op, ast::InfixOp::In);
            assert!(matches!(
                *right,
                ast::Expression::Term(ast::ExpressionTerm::Subquery(_))
            ));
        }
    }

    #[test]
    fn not_exists_and_not_in_reuse_existing_operators() {
        // `NOT EXISTS { … }` is the existing `not` prefix over an EXISTS term.
        let ast::Expression::Prefix { op, expr } =
            match_where("MATCH (a) WHERE NOT EXISTS { MATCH (a)-[]->(b) } RETURN a")
        else {
            panic!("expected NOT prefix");
        };
        assert_eq!(op, ast::PrefixOp::Not);
        assert!(matches!(
            *expr,
            ast::Expression::Term(ast::ExpressionTerm::Exists(_))
        ));

        // `x NOT IN ( … )` reuses the existing `not_in` infix operator.
        let ast::Expression::Infix { op, right, .. } =
            match_where("MATCH (a) WHERE a.x NOT IN ( MATCH (c) RETURN c.y ) RETURN a")
        else {
            panic!("expected infix NOT IN");
        };
        assert_eq!(op, ast::InfixOp::NotIn);
        assert!(matches!(
            *right,
            ast::Expression::Term(ast::ExpressionTerm::Subquery(_))
        ));
    }

    #[test]
    fn in_list_and_grouping_still_parse() {
        // Regression: ordinary `IN [list]`, map literals, and `( expr )` grouping
        // must not be swallowed by the new subquery alternatives.
        let ast::Expression::Infix { op, right, .. } =
            match_where("MATCH (a) WHERE a.x IN [1, 2, 3] RETURN a")
        else {
            panic!("expected infix IN over array");
        };
        assert_eq!(op, ast::InfixOp::In);
        assert!(matches!(
            *right,
            ast::Expression::Term(ast::ExpressionTerm::Array(_))
        ));
        parse_query("RETURN {a: 1}").unwrap();
        parse_query("RETURN (1 + 2)").unwrap();
    }

    #[test]
    fn list_comprehension_parses_with_and_without_filter() {
        // Without a WHERE filter.
        let q = parse_query("MATCH (a) RETURN [item IN x | item.label] AS labels").unwrap();
        let ast::Statement::Return(r) = &q.statements[1] else {
            panic!("expected return");
        };
        let ast::ReturnItems::Expressions(exprs) = &r.items else {
            panic!("expected expressions");
        };
        assert_eq!(exprs[0].alias, Some(ident("labels")));
        let ast::Expression::Term(ast::ExpressionTerm::ListComprehension(lc)) =
            &exprs[0].expression
        else {
            panic!("expected list comprehension, got {:?}", exprs[0].expression);
        };
        assert_eq!(lc.var, ident("item"));
        assert!(lc.filter.is_none());
        assert!(matches!(
            lc.source.as_ref(),
            ast::Expression::Term(ast::ExpressionTerm::Ident(_))
        ));

        // With a WHERE filter.
        let q = parse_query("MATCH (a) RETURN [item IN x WHERE item.n > 1 | item.label]").unwrap();
        let ast::Statement::Return(r) = &q.statements[1] else {
            panic!("expected return");
        };
        let ast::ReturnItems::Expressions(exprs) = &r.items else {
            panic!("expected expressions");
        };
        let ast::Expression::Term(ast::ExpressionTerm::ListComprehension(lc)) =
            &exprs[0].expression
        else {
            panic!("expected list comprehension");
        };
        assert!(lc.filter.is_some());
    }
}

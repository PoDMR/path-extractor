//! Abstract Syntax Tree for GQL (Graph Query Language).
//!
//! Each type corresponds to a non-silent rule in `gql.pest`.
//! Atomic rules (`@{ }`) are newtype wrappers around [`String`].
//! Silent rules (`_{ }`) have no corresponding type; their non-silent
//! children appear directly in the parent node.
//! String literals from all three quote styles are decoded and stored as plain
//! [`String`] values.

// ─────────────────────────────────────────────────────────────────────────────
// ATOMIC PRIMITIVES
// ─────────────────────────────────────────────────────────────────────────────

/// `ident = @{ ASCII_ALPHA ~ (ASCII_ALPHANUMERIC | "_")* }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ident(pub String);

/// `parameter_name = @{ (ASCII_ALPHANUMERIC | "_")* }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParameterName(pub String);

/// `nothing_ident = @{ "###"+ }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NothingIdent(pub String);

// ─────────────────────────────────────────────────────────────────────────────
// LABEL EXPRESSIONS
// ─────────────────────────────────────────────────────────────────────────────

/// `label_inclusion = { label_alternative ~ (":" ~ label_expression)* }`
///
/// `label_expression` is a silent alias for `label_inclusion`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelInclusion {
    /// The first (and possibly only) `label_alternative` in the conjunction.
    pub head: LabelAlternative,
    /// Additional `:label_expression` conjuncts.
    pub tail: Vec<LabelInclusion>,
}

/// `label_alternative = { label_atom ~ ("|" ~ label_expression)* }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelAlternative {
    /// The first atom in the alternation.
    pub head: LabelAtom,
    /// Additional `|`-separated alternatives.
    pub alternatives: Vec<LabelInclusion>,
}

/// `label_atom = { label_group | ":"? ~ ident }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LabelAtom {
    /// A parenthesised label sub-expression: `(…)`.
    Group(LabelGroup),
    /// A plain label name, optionally preceded by `:`.
    Ident {
        /// `true` if the source included a leading `:`.
        colon: bool,
        /// The label name.
        name: Ident,
    },
}

/// `label_group = { "(" ~ label_expression ~ ")" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelGroup {
    /// The label expression inside the parentheses.
    pub inner: Box<LabelInclusion>,
}

// ─────────────────────────────────────────────────────────────────────────────
// FRAGMENT RULES
// ─────────────────────────────────────────────────────────────────────────────

/// `nothing = { nothing_ident? }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Nothing {
    /// Optional `###`-style identifier.
    pub ident: Option<NothingIdent>,
}

/// `labels = { ":" ~ label_expression }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Labels {
    /// The label expression following `:`.
    pub expression: LabelInclusion,
}

/// `pattern = { ident? ~ labels? ~ (map | parameter)? }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pattern {
    /// Optional variable binding.
    pub ident: Option<Ident>,
    /// Optional label constraint.
    pub labels: Option<Labels>,
    /// Optional property constraint.
    pub properties: Option<PatternProperties>,
}

/// The optional property constraint of a [`Pattern`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatternProperties {
    /// Inline map literal: `{ key: value, … }`.
    Map(Map),
    /// Parameter reference: `$name`.
    Parameter(Parameter),
}

// ─────────────────────────────────────────────────────────────────────────────
// PATH PATTERNS
// ─────────────────────────────────────────────────────────────────────────────

/// `path_pattern_expression = { path_factor ~ ((op ~ path_factor) | path_factor)* }`
///
/// Parsed by a recursive Pratt parser. Same-variant children are always
/// flattened into the parent's `children` list, so no `Concat` node ever
/// contains another `Concat` as a direct child (and likewise for the other
/// variants).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathPatternExpression {
    /// A single [`PathFactor`] with no surrounding operators.
    Factor(PathFactor),
    /// Implicit concatenation (juxtaposition) of two or more sub-expressions.
    Concat {
        /// The concatenated sub-expressions.
        children: Vec<PathPatternExpression>,
    },
    /// `|+|` multiset alternation of two or more sub-expressions.
    Multiset {
        /// The alternative sub-expressions.
        children: Vec<PathPatternExpression>,
    },
    /// `|` regular alternation of two or more sub-expressions.
    Alternative {
        /// The alternative sub-expressions.
        children: Vec<PathPatternExpression>,
    },
}

/// `path_factor = { path_primary ~ (...quantifier)? ~ "?"? }`
///
/// Parsed by a Pratt parser; quantifiers and `?` are postfix operators that
/// wrap the inner [`PathFactor`] recursively.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathFactor {
    /// A bare [`PathPrimary`] with no quantifier or optional marker.
    Primary(PathPrimary),
    /// A quantified sub-factor: `inner*`, `inner+`, `inner{n}`, `inner{n,m}`.
    Quantified {
        /// The quantifier applied to `inner`.
        quantifier: GraphPatternQuantifier,
        /// The sub-factor being quantified.
        inner: Box<PathFactor>,
    },
    /// An optional sub-factor: `inner?`.
    Optional(Box<PathFactor>),
}

/// `path_primary = { element_pattern | parenthesized_path_pattern_expression }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathPrimary {
    /// A node or edge element pattern.
    Element(ElementPattern),
    /// A parenthesised sub-path, optionally with a variable binding.
    Parenthesized(ParenthesizedPathPatternExpression),
}

/// `element_pattern = { node_pattern | edge_pattern }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElementPattern {
    /// A node pattern: `(…)`.
    Node(NodePattern),
    /// An edge pattern: `-[…]->`, `<~`, etc.
    Edge(EdgePattern),
}

/// `node_pattern = { "(" ~ element_pattern_filler ~ ")" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodePattern {
    /// Content inside the node parentheses.
    pub filler: ElementPatternFiller,
}

/// `element_pattern_filler = { (ident ~ "=")? ~ is_label_expression? ~ element_pattern_predicate? }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementPatternFiller {
    /// Optional variable binding (`n` in `(n :Label)`).
    pub variable: Option<Ident>,
    /// Optional label constraint (`:Label`).
    pub label: Option<IsLabelExpression>,
    /// Optional inline property predicate (`{ key: value }`).
    pub predicate: Option<ElementPatternPredicate>,
}

/// `is_label_expression = { is_or_colon ~ label_expression }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IsLabelExpression {
    /// The label constraint expression.
    pub expression: LabelInclusion,
}

/// `element_pattern_predicate = { element_pattern_where_clause | element_property_specification }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElementPatternPredicate {
    /// `WHERE <expression>` — an arbitrary boolean predicate on the element.
    Where(Expression),
    /// `{ key: value, … }` — the inline property specification.
    Properties(ElementPropertySpecification),
}

/// `element_property_specification = { "{" ~ property_key_value_pair_list ~ "}" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElementPropertySpecification {
    /// The key-value pairs in the specification.
    pub pairs: PropertyKeyValuePairList,
}

/// `property_key_value_pair_list = { property_key_value_pair ~ ("," ~ property_key_value_pair)* }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropertyKeyValuePairList {
    /// The individual key-value pairs.
    pub pairs: Vec<PropertyKeyValuePair>,
}

/// `property_key_value_pair = { ident ~ ":" ~ expression }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropertyKeyValuePair {
    /// Property key name.
    pub key: Ident,
    /// Property value expression.
    pub value: Expression,
}

/// `edge_pattern = { full_edge_pattern | abbreviated_edge_pattern }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EdgePattern {
    /// Full bracket syntax: `-[…]->`, `<-[…]-`, etc.
    Full(FullEdgePattern),
    /// Abbreviated syntax without brackets: `->`, `<-`, `~`, `-`, etc.
    Abbreviated(AbbreviatedEdgePattern),
}

/// `full_edge_pattern = { full_edge_pointing_left | full_edge_undirected | full_edge_pointing_right | full_edge_left_or_undirected | full_edge_undirected_or_right | full_edge_left_or_right | full_edge_any_direction }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FullEdgePattern {
    /// `<-[…]-`
    PointingLeft(ElementPatternFiller),
    /// `~[…]~`
    Undirected(ElementPatternFiller),
    /// `-[…]->`
    PointingRight(ElementPatternFiller),
    /// `<~[…]~`
    LeftOrUndirected(ElementPatternFiller),
    /// `~[…]~>`
    UndirectedOrRight(ElementPatternFiller),
    /// `<-[…]->`
    LeftOrRight(ElementPatternFiller),
    /// `-[…]-`
    AnyDirection(ElementPatternFiller),
}

/// `abbreviated_edge_pattern = { LEFT_ARROW | "~" | RIGHT_ARROW | LEFT_ARROW_TILDE | TILDE_RIGHT_ARROW | LEFT_MINUS_RIGHT | "-" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AbbreviatedEdgePattern {
    /// `<-`
    LeftArrow,
    /// `~`
    Tilde,
    /// `->`
    RightArrow,
    /// `<~`
    LeftArrowTilde,
    /// `~>`
    TildeRightArrow,
    /// `<->`
    LeftMinusRight,
    /// `-`
    Minus,
}

/// `parenthesized_path_pattern_expression = { "(" ~ subpath_variable_declaration? ~ path_pattern_expression ~ ")" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParenthesizedPathPatternExpression {
    /// Optional subpath variable (`p = (…)`).
    pub variable: Option<SubpathVariableDeclaration>,
    /// The path pattern inside the parentheses.
    pub expression: Box<PathPatternExpression>,
}

/// `subpath_variable_declaration = { ident ~ "=" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubpathVariableDeclaration {
    /// The variable name bound to the subpath.
    pub name: Ident,
}

/// `graph_pattern_quantifier = { "*" | "+" | fixed_quantifier | general_quantifier }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphPatternQuantifier {
    /// `*`: zero or more repetitions.
    Star,
    /// `+`: one or more repetitions.
    Plus,
    /// `{n}`: exactly `n` repetitions.
    Fixed(i128),
    /// `{m,n}`: between `m` and `n` repetitions; either bound may be absent.
    General(Option<i128>, Option<i128>),
}

// ─────────────────────────────────────────────────────────────────────────────
// PATH REVERSAL
// ─────────────────────────────────────────────────────────────────────────────
//
// Reversing a path pattern reverses element order and flips every edge's
// direction, so the two endpoints swap. This lets the PMR build be seeded from
// whichever endpoint is more selective (see the GQL translator). Node patterns,
// undirected edges, and alternation are unaffected; only concatenation order and
// directed-edge arrows change. Bound variable names are preserved unchanged.

impl PathPatternExpression {
    /// The path that matches exactly the reversed words of `self`.
    pub fn reverse(&self) -> PathPatternExpression {
        match self {
            PathPatternExpression::Factor(f) => PathPatternExpression::Factor(f.reverse()),
            PathPatternExpression::Concat { children } => PathPatternExpression::Concat {
                children: children.iter().rev().map(PathPatternExpression::reverse).collect(),
            },
            PathPatternExpression::Multiset { children } => PathPatternExpression::Multiset {
                children: children.iter().map(PathPatternExpression::reverse).collect(),
            },
            PathPatternExpression::Alternative { children } => PathPatternExpression::Alternative {
                children: children.iter().map(PathPatternExpression::reverse).collect(),
            },
        }
    }
}

impl PathFactor {
    /// See [`PathPatternExpression::reverse`]. Quantifiers/optionals wrap the
    /// reversed inner factor unchanged.
    pub fn reverse(&self) -> PathFactor {
        match self {
            PathFactor::Primary(p) => PathFactor::Primary(p.reverse()),
            PathFactor::Quantified { quantifier, inner } => PathFactor::Quantified {
                quantifier: quantifier.clone(),
                inner: Box::new(inner.reverse()),
            },
            PathFactor::Optional(inner) => PathFactor::Optional(Box::new(inner.reverse())),
        }
    }
}

impl PathPrimary {
    /// See [`PathPatternExpression::reverse`].
    pub fn reverse(&self) -> PathPrimary {
        match self {
            PathPrimary::Element(e) => PathPrimary::Element(e.reverse()),
            PathPrimary::Parenthesized(p) => {
                PathPrimary::Parenthesized(ParenthesizedPathPatternExpression {
                    variable: p.variable.clone(),
                    expression: Box::new(p.expression.reverse()),
                })
            }
        }
    }
}

impl ElementPattern {
    /// See [`PathPatternExpression::reverse`]. Node patterns are symmetric; edges
    /// flip direction.
    pub fn reverse(&self) -> ElementPattern {
        match self {
            ElementPattern::Node(n) => ElementPattern::Node(n.clone()),
            ElementPattern::Edge(e) => ElementPattern::Edge(e.reverse()),
        }
    }
}

impl EdgePattern {
    /// See [`PathPatternExpression::reverse`].
    pub fn reverse(&self) -> EdgePattern {
        match self {
            EdgePattern::Full(e) => EdgePattern::Full(e.reverse()),
            EdgePattern::Abbreviated(e) => EdgePattern::Abbreviated(e.reverse()),
        }
    }
}

impl FullEdgePattern {
    /// Flip the arrow direction, preserving the filler. Undirected, any-direction,
    /// and left-or-right forms are symmetric.
    pub fn reverse(&self) -> FullEdgePattern {
        match self {
            FullEdgePattern::PointingLeft(f) => FullEdgePattern::PointingRight(f.clone()),
            FullEdgePattern::PointingRight(f) => FullEdgePattern::PointingLeft(f.clone()),
            FullEdgePattern::LeftOrUndirected(f) => FullEdgePattern::UndirectedOrRight(f.clone()),
            FullEdgePattern::UndirectedOrRight(f) => FullEdgePattern::LeftOrUndirected(f.clone()),
            FullEdgePattern::Undirected(f) => FullEdgePattern::Undirected(f.clone()),
            FullEdgePattern::LeftOrRight(f) => FullEdgePattern::LeftOrRight(f.clone()),
            FullEdgePattern::AnyDirection(f) => FullEdgePattern::AnyDirection(f.clone()),
        }
    }
}

impl AbbreviatedEdgePattern {
    /// Flip the arrow direction. `~`, `<->`, and `-` are symmetric.
    pub fn reverse(&self) -> AbbreviatedEdgePattern {
        match self {
            AbbreviatedEdgePattern::LeftArrow => AbbreviatedEdgePattern::RightArrow,
            AbbreviatedEdgePattern::RightArrow => AbbreviatedEdgePattern::LeftArrow,
            AbbreviatedEdgePattern::LeftArrowTilde => AbbreviatedEdgePattern::TildeRightArrow,
            AbbreviatedEdgePattern::TildeRightArrow => AbbreviatedEdgePattern::LeftArrowTilde,
            AbbreviatedEdgePattern::Tilde => AbbreviatedEdgePattern::Tilde,
            AbbreviatedEdgePattern::LeftMinusRight => AbbreviatedEdgePattern::LeftMinusRight,
            AbbreviatedEdgePattern::Minus => AbbreviatedEdgePattern::Minus,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// EXPRESSIONS
// ─────────────────────────────────────────────────────────────────────────────

/// `expression = { prefix* ~ expression_term ~ postfix* ~ (infix ~ prefix? ~ expression_term ~ postfix*)* }`
///
/// Parsed by a Pratt parser; the result is a recursive operator tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expression {
    /// A bare primary term with no surrounding operators.
    Term(ExpressionTerm),
    /// A prefix operator applied to a sub-expression.
    Prefix {
        /// The prefix operator.
        op: PrefixOp,
        /// The operand expression.
        expr: Box<Expression>,
    },
    /// A postfix operator applied to a sub-expression.
    Postfix {
        /// The postfix operator.
        op: PostfixOp,
        /// The operand expression.
        expr: Box<Expression>,
    },
    /// A binary infix operator with left- and right-hand sub-expressions.
    Infix {
        /// The binary operator.
        op: InfixOp,
        /// The left-hand operand.
        left: Box<Expression>,
        /// The right-hand operand.
        right: Box<Expression>,
    },
}

/// Infix (binary) operators — non-silent alternatives of the silent `infix` rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InfixOp {
    /// `addition = { "+" }`
    Addition,
    /// `subtraction = { "-" }`
    Subtraction,
    /// `multiplication = { "*" }`
    Multiplication,
    /// `division = { "/" }`
    Division,
    /// `modulo = { "%" }`
    Modulo,
    /// `exponent = { "^" }`
    Exponent,
    /// `or = { or_kw }`
    Or,
    /// `and = { and_kw }`
    And,
    /// `xor = { xor_kw }`
    Xor,
    /// `equal = { "=" }`
    Equal,
    /// `different = { "<>" }`
    Different,
    /// `in_ = { "IN" }`
    In,
    /// `not_in = { "NOT" ~ "IN" }`
    NotIn,
    /// `superior_equal = { ">=" }`
    SuperiorEqual,
    /// `inferior_equal = { "<=" }`
    InferiorEqual,
    /// `superior = { superior_kw }`
    Superior,
    /// `inferior = { inferior_kw }`
    Inferior,
}

/// Prefix (unary) operators — non-silent alternatives of the silent `prefix` rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrefixOp {
    /// `negation = { "-" ~ !int }`
    Negation,
    /// `not = { not_kw }`
    Not,
}

/// Postfix operators — non-silent alternatives of the silent `postfix` rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PostfixOp {
    /// `is_null = { "IS" ~ "NULL" }`
    IsNull,
    /// `is_not_null = { "IS" ~ "NOT" ~ "NULL" }`
    IsNotNull,
    /// `member_access = { ("." ~ (ident | string_literal))+ }`
    MemberAccess(MemberAccess),
    /// `range_access = { "[" ~ expression ~ ".." ~ expression? ~ "]" }`
    RangeAccess(RangeAccess),
    /// `range_access_to = { "[" ~ ".." ~ expression ~ "]" }`
    RangeAccessTo(Box<Expression>),
    /// `index_access = { "[" ~ expression ~ "]" }`
    IndexAccess(Box<Expression>),
}

/// `member_access = { ("." ~ (ident | string_literal))+ }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemberAccess {
    /// The sequence of `.key` access steps.
    pub members: Vec<MemberAccessKey>,
}

/// A key segment within a [`MemberAccess`] chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemberAccessKey {
    /// Identifier key: `.name`.
    Ident(Ident),
    /// String-literal key: `."name"`.
    String(String),
}

/// `range_access = { "[" ~ expression ~ ".." ~ expression? ~ "]" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeAccess {
    /// Start index of the range.
    pub from: Box<Expression>,
    /// Exclusive end index; absent means "to the end".
    pub to: Option<Box<Expression>>,
}

/// `label_check_expression = { ident ~ (":" ~ ident)+ }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelCheckExpression {
    /// The variable being checked.
    pub subject: Ident,
    /// The labels being tested.
    pub labels: Vec<Ident>,
}

/// `named_expression = { (expression ~ "AS" ~ ident) | expression }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NamedExpression {
    /// The value expression.
    pub expression: Expression,
    /// Optional `AS ident` alias.
    pub alias: Option<Ident>,
}

/// `function_name = { ident ~ ("." ~ ident)* }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionName {
    /// Dot-separated name components (`db.labels` → `["db", "labels"]`).
    pub parts: Vec<Ident>,
}

/// `function_call = { function_name ~ "(" ~ (expression ~ ("," ~ expression)*)? ~ ")" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionCall {
    /// The function name.
    pub name: FunctionName,
    /// Positional arguments.
    pub args: Vec<Expression>,
}

/// `function_star = { function_name ~ "(" ~ "*" ~ ")" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionStar {
    /// The function name.
    pub name: FunctionName,
}

/// `expression_term = { null_lit | true_lit | false_lit | num | hexa_int | octa_int | int | string_literal | map | array | label_check_expression | parameter | parenthesised_expression | function_call | function_star | ident }`
///
/// `null_lit`, `true_lit`, and `false_lit` are silent rules; they appear here as
/// unit variants. `hexa_int`, `octa_int`, and `int` all produce `Int(i128)`.
#[derive(Debug, Clone)]
pub enum ExpressionTerm {
    /// `null` literal.
    Null,
    /// `true` literal.
    True,
    /// `false` literal.
    False,
    /// `num`: floating-point literal.
    Num(f64),
    /// `int` / `octa_int` / `hexa_int`: integer literal.
    Int(i128),
    /// `string_literal`: unescaped string value.
    String(String),
    /// `map`: `{ key: value, … }`.
    Map(Map),
    /// `array`: `[ expr, … ]`.
    Array(Array),
    /// `list_comprehension`: `[ item IN source (WHERE cond)? | body ]`.
    ListComprehension(ListComprehension),
    /// `label_check_expression`: `n:Label`.
    LabelCheck(LabelCheckExpression),
    /// `parameter`: `$name`.
    Parameter(Parameter),
    /// `function_call`: `f(args…)`.
    FunctionCall(FunctionCall),
    /// `function_star`: `f(*)`.
    FunctionStar(FunctionStar),
    /// `EXISTS { … }` / `EXISTS ( … )`: subquery-existence predicate.
    Exists(Box<Query>),
    /// A braced/parenthesised subquery yielding values (RHS of `IN`).
    Subquery(Box<Query>),
    /// Bare identifier (variable reference).
    Ident(Ident),
}

impl PartialEq for ExpressionTerm {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Null, Self::Null) | (Self::True, Self::True) | (Self::False, Self::False) => {
                true
            }
            (Self::Num(a), Self::Num(b)) => a.to_bits() == b.to_bits(),
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::String(a), Self::String(b)) => a == b,
            (Self::Map(a), Self::Map(b)) => a == b,
            (Self::Array(a), Self::Array(b)) => a == b,
            (Self::ListComprehension(a), Self::ListComprehension(b)) => a == b,
            (Self::LabelCheck(a), Self::LabelCheck(b)) => a == b,
            (Self::Parameter(a), Self::Parameter(b)) => a == b,
            (Self::FunctionCall(a), Self::FunctionCall(b)) => a == b,
            (Self::FunctionStar(a), Self::FunctionStar(b)) => a == b,
            (Self::Exists(a), Self::Exists(b)) => a == b,
            (Self::Subquery(a), Self::Subquery(b)) => a == b,
            (Self::Ident(a), Self::Ident(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for ExpressionTerm {}

/// `parameter = { "$" ~ parameter_name }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Parameter {
    /// The parameter name (without `$`).
    pub name: ParameterName,
}

/// `pair = { (ident | string_literal) ~ ":" ~ expression }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pair {
    /// The map entry key.
    pub key: PairKey,
    /// The map entry value expression.
    pub value: Expression,
}

/// Key of a map [`Pair`]: either an identifier or a string literal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PairKey {
    /// Identifier key: `key: …`.
    Ident(Ident),
    /// String-literal key: `"key": …`.
    String(String),
}

/// `array = { "[" ~ "]" | "[" ~ expression ~ ("," ~ expression)* ~ "]" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Array {
    /// The array elements.
    pub elements: Vec<Expression>,
}

/// `list_comprehension = { "[" ~ ident ~ "IN" ~ expression ~ ("WHERE" ~ expression)? ~ "|" ~ expression ~ "]" }`
///
/// `[ item IN source WHERE cond | body ]`: evaluate `body` for every element of the
/// list `source`, binding the element to `item`; the optional `WHERE cond` keeps only
/// the elements for which `cond` holds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ListComprehension {
    /// The loop variable bound to each element (`item`).
    pub var: Ident,
    /// The source list expression (`source`).
    pub source: Box<Expression>,
    /// Optional `WHERE` filter over `item`.
    pub filter: Option<Box<Expression>>,
    /// The body expression evaluated per element (`body`).
    pub projection: Box<Expression>,
}

/// `map = { "{" ~ "}" | "{" ~ pair ~ ("," ~ pair)* ~ "}" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Map {
    /// The key-value entries.
    pub pairs: Vec<Pair>,
}

// ─────────────────────────────────────────────────────────────────────────────
// SET / REMOVE EXPRESSIONS
// ─────────────────────────────────────────────────────────────────────────────

/// `set_eq_expression = { set_eq_member_access ~ "=" ~ expression }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetEqExpression {
    /// The assignment target.
    pub target: SetEqMemberAccess,
    /// The value being assigned.
    pub value: Expression,
}

/// `set_add_expression = { set_eq_member_access ~ "+=" ~ expression }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetAddExpression {
    /// The assignment target.
    pub target: SetEqMemberAccess,
    /// The value being added.
    pub value: Expression,
}

/// `set_label_expression = { ident ~ (":" ~ ident)+ }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetLabelExpression {
    /// The node variable receiving the labels.
    pub subject: Ident,
    /// The labels to add.
    pub labels: Vec<Ident>,
}

/// `set_eq_member_access = { (("(" ~ ident ~ ")") | ident) ~ ("." ~ ident)* }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetEqMemberAccess {
    /// The root variable.
    pub root: Ident,
    /// Dot-separated member path (`n.a.b` → `["a", "b"]`).
    pub members: Vec<Ident>,
}

/// `remove_member_access = { (("(" ~ ident ~ ")") | ident) ~ ("." ~ ident)+ }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoveMemberAccess {
    /// The root variable.
    pub root: Ident,
    /// Dot-separated member path (at least one element required).
    pub members: Vec<Ident>,
}

/// Variants of the silent `set_expression` rule: `set_eq_expression | set_add_expression | set_label_expression`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SetExpr {
    /// `set_eq_expression`: `target = value`.
    Eq(SetEqExpression),
    /// `set_add_expression`: `target += value`.
    Add(SetAddExpression),
    /// `set_label_expression`: `n:Label`.
    Label(SetLabelExpression),
}

/// Variants of the silent `remove_expression` rule: `remove_member_access | set_label_expression`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoveExpr {
    /// `remove_member_access`: `REMOVE n.property`.
    MemberAccess(RemoveMemberAccess),
    /// `set_label_expression`: `REMOVE n:Label`.
    Label(SetLabelExpression),
}

// ─────────────────────────────────────────────────────────────────────────────
// MODIFIERS
// ─────────────────────────────────────────────────────────────────────────────

/// `order_by = { order_by_kw ~ (order_by_desc_expression | order_by_asc_expression) ~ ("," ~ ...)* }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderBy {
    /// The ordered list of sort keys.
    pub items: Vec<OrderByItem>,
}

/// A single sort key in an [`OrderBy`] clause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrderByItem {
    /// `order_by_asc_expression`: ascending (default) order.
    Asc(Expression),
    /// `order_by_desc_expression`: descending order.
    Desc(Expression),
}

/// `modifiers = { (limit ~ ((order_by ~ skip?) | (skip? ~ order_by?))) | ... }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Modifiers {
    /// Maximum number of results to return.
    pub limit: Option<Expression>,
    /// Sort order.
    pub order_by: Option<OrderBy>,
    /// Number of results to skip.
    pub skip: Option<Expression>,
}

// ─────────────────────────────────────────────────────────────────────────────
// STATEMENTS
// ─────────────────────────────────────────────────────────────────────────────

/// `statement = { optional_match_statement | match_statement | return_statement | call_statement | with_statement | unwind_statement | set_statement }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Statement {
    /// `optional_match_statement`
    OptionalMatch(OptionalMatchStatement),
    /// `match_statement`
    Match(MatchStatement),
    /// `return_statement`
    Return(ReturnStatement),
    /// `call_statement`
    Call(CallStatement),
    /// `with_statement`
    With(WithStatement),
    /// `unwind_statement`
    Unwind(UnwindStatement),
    /// `set_statement`
    Set(SetStatement),
}

/// `path_mode = { walk_kw | trail_kw | simple_kw | acyclic_kw }`
///
/// The ISO GQL *path mode* (restrictor): which paths are legal at all. Absent
/// from a prefix it defaults to [`PathRestrictor::Walk`], per the standard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PathRestrictor {
    /// `WALK` — no restriction; nodes and edges may repeat.
    #[default]
    Walk,
    /// `TRAIL` — no edge repeated on a path.
    Trail,
    /// `SIMPLE` — no node repeated, except that the first may equal the last.
    Simple,
    /// `ACYCLIC` — no node repeated at all.
    Acyclic,
}

/// `path_search_prefix = { all_shortest_search | any_shortest_search | … }`
///
/// The ISO GQL *path search prefix* (selector): which of the legal paths are
/// returned. Absent from a prefix it defaults to [`PathSelector::All`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathSelector {
    /// `ALL` — every path admitted by the restrictor.
    All,
    /// `ANY` / `ANY <k>` — an arbitrary path (or `k` of them) per endpoint pair.
    Any(Option<u64>),
    /// `ALL SHORTEST` — every minimum-length path per endpoint pair.
    AllShortest,
    /// `ANY SHORTEST` — one arbitrary minimum-length path per endpoint pair.
    AnyShortest,
    /// `SHORTEST <k>` (`GROUP`/`GROUPS` sets `group`) — the `k` shortest paths,
    /// or the paths in the `k` shortest length groups, per endpoint pair.
    CountedShortest {
        /// The path count `k`, or the group count when `group` is set.
        count: u64,
        /// Whether `GROUP`/`GROUPS` was given.
        group: bool,
    },
}

/// `path_pattern_prefix = { path_search_prefix | path_mode_prefix }`
///
/// Either component may be absent; each then takes its standard default. The
/// *prefix as a whole* being absent is distinct and is represented by
/// [`PathPattern::prefix`] being `None` — see there for why.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathPatternPrefix {
    /// The search prefix; `None` for a bare mode prefix, meaning `ALL`.
    pub selector: Option<PathSelector>,
    /// The path mode; `None` means `WALK`.
    pub restrictor: Option<PathRestrictor>,
}

/// `path_pattern = { path_pattern_prefix? ~ path_pattern_expression }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathPattern {
    /// The prefix, if written.
    ///
    /// `None` means no prefix at all, which this engine resolves to
    /// [`PathMode::Any`](crate::pmr::PathMode::Any) — the cheap one-path-per-pair
    /// route — rather than to the standard's `ALL WALK`. That is why absence has
    /// to stay distinguishable from an explicitly written `ALL WALK`.
    pub prefix: Option<PathPatternPrefix>,
    /// The pattern itself.
    pub expr: PathPatternExpression,
}

/// `match_statement = { "MATCH" ~ path_pattern ~ ("," ~ path_pattern)* ~ where_modifier? }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchStatement {
    /// The comma-separated path patterns, each with its own optional prefix.
    pub patterns: Vec<PathPattern>,
    /// Optional `WHERE` filter expression.
    pub where_clause: Option<Expression>,
}

/// `optional_match_statement = { "OPTIONAL" ~ match_statement }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OptionalMatchStatement {
    /// The wrapped match statement.
    pub inner: MatchStatement,
}

/// `return_statement = { "RETURN" ~ (star | named_expression) ~ ("," ~ named_expression)* ~ modifiers? }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReturnStatement {
    /// The projected items.
    pub items: ReturnItems,
    /// Optional `ORDER BY`, `LIMIT`, `SKIP`.
    pub modifiers: Option<Modifiers>,
}

/// Items in a `RETURN` or `WITH` clause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReturnItems {
    /// `RETURN *` or `WITH *`.
    Star,
    /// One or more named projection expressions.
    Expressions(Vec<NamedExpression>),
}

/// `call_statement = { "CALL" ~ function_name ~ "()" }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallStatement {
    /// The function being called.
    pub function: FunctionName,
}

/// `with_statement = { "WITH" ~ (star | named_expression) ~ ("," ~ named_expression)* ~ where_modifier? ~ modifiers? }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WithStatement {
    /// The projected items.
    pub items: ReturnItems,
    /// Optional `WHERE` filter expression.
    pub where_clause: Option<Expression>,
    /// Optional `ORDER BY`, `LIMIT`, `SKIP`.
    pub modifiers: Option<Modifiers>,
}

/// `unwind_statement = { "UNWIND" ~ named_expression }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnwindStatement {
    /// The list expression to unwind, together with its `AS` alias.
    pub expression: NamedExpression,
}

/// `set_statement = { "SET" ~ set_expression ~ ("," ~ set_expression)* }`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetStatement {
    /// The individual set sub-expressions.
    pub expressions: Vec<SetExpr>,
}

// ─────────────────────────────────────────────────────────────────────────────
// TOP-LEVEL QUERY
// ─────────────────────────────────────────────────────────────────────────────

/// `query = { statement* }`
///
/// Root node of a single GQL query. Multiple semicolon-separated queries are
/// handled by the silent `queries` entry-point rule; each produces one [`Query`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Query {
    /// The statements making up the query.
    pub statements: Vec<Statement>,
}

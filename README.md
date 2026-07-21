# PathExtractor

PathExtractor is an open-source graph engine for **evaluating regular path
queries (RPQs) and extracting the nodes and edges along matched paths**. It
accepts a Cypher-/GQL-style syntax, supports capture (group) variables with
arbitrary regular expressions, and can return whole paths or sublists of the
elements on them. It is written in Rust on top of
[Apache DataFusion](https://datafusion.apache.org/) and stores graphs in a
columnar on-disk format.

> The crate and the compiled binary are named `path-extractor`. Everything below
> uses that binary name.

This README explains how to

1. build the project,
2. create property graphs for **Wikidata** and **IMDB** using the publicly available datasets, and
3. run example queries on these datasets.

---

## 1. Building

```bash
cargo build --release
```

The binary is written to `target/release/path-extractor`. Use `--release` for the
large real-world datasets — the debug build is much too slow.

The general shape of every invocation is:

```bash
path-extractor -d <database-dir> <subcommand> [options]
```

`-d`/`--database-dir` (default: `wikidata`) is the folder a graph is **written
to** by the `create-*` commands and **loaded from** by the query commands.

| Subcommand                   | Purpose                                                 |
|------------------------------|---------------------------------------------------------|
| `create-property-graph`      | Build a property graph from a Wikidata JSON dump        |
| `create-imdb-property-graph` | Build a property graph from the IMDB TSV files          |
| `add-node-labels`            | Add reachability-based node labels to an existing graph |
| `add-node-properties`        | Add edge-derived node properties to an existing graph   |
| `gql-tui`                    | Interactive GQL terminal                                |
| `gql-server`                 | HTTP query endpoint (actix, default port 8005)          |

A tiny sample dataset lives at `tests/data/snak-test-data.json` if you just want
to smoke-test the pipeline without downloading anything:

```bash
path-extractor -d /tmp/sampledb create-property-graph --file tests/data/snak-test-data.json
path-extractor -d /tmp/sampledb gql-tui
```

---

## 2. Creating the Wikidata property graph

### Download the dataset

Wikidata publishes full JSON dumps at

<https://dumps.wikimedia.org/wikidatawiki/entities/>

Download `latest-all.json.gz` (or `.bz2`). The importer reads the **standard
Wikidata JSON dump format** — a JSON array with one entity per line — so no
preprocessing is needed beyond decompression.

> ⚠️ The full dump is very large (well over 1 TB uncompressed). Make sure you
> have the disk space, and definitely use the `--release` build.

### Import

Point the importer at a decompressed file:

```bash
path-extractor -d wikidata create-property-graph --file latest-all.json
```

or stream a compressed dump straight in without unpacking it to disk by passing
`--file -` (read from stdin):

```bash
bzcat latest-all.json.bz2 | path-extractor -d wikidata create-property-graph --file -
```

Useful options for `create-property-graph`:

| Option            | Effect                                                                                                                         |
|-------------------|--------------------------------------------------------------------------------------------------------------------------------|
| `--file <path>`   | JSON dump to read (`-` = stdin)                                                                                                |
| `--lang en de …`  | specify the priority list for the language used for the label property of nodes                                                |
| `--all-edges`     | Emit **every** statement as an edge (all ranks, incl. deprecated). Default: only truthy (best-rank, non-deprecated) statements |
| `--no-qualifiers` | Do not store qualifier snaks                                                                                                   |

### How Wikidata maps to the graph

* every `wd:Q<num>` entity becomes a **node whose label is `Q<num>`** (so a
  pattern like `(:Q801394)` matches exactly that entity);
* every truthy `wdt:P<num>` statement becomes an **edge with label `P<num>`**;
* qualifier snaks are stored as **properties on the corresponding edge**.

### Optional: enrich the graph

Node labels/properties are not part of the base Wikidata graph but can be added
afterwards:

```bash
# Label every node that is (P31) an instance of a (P279*) subclass of Q55488
# (railway station) with the label "Station":
path-extractor -d wikidata add-node-labels --label Station=Q55488

# Give every node with an outgoing P17 (country) edge a `country` property
# equal to that edge's target:
path-extractor -d wikidata add-node-properties --property country=P17
```

`add-node-labels` labels every node reaching the target along one `P31` edge
followed by zero or more `P279` edges. Both commands also accept a `--file`
with one `name,id` pair per line.

---

## 3. Creating the IMDB property graph

### Download the dataset

Download the IMDB non-commercial datasets from

<https://datasets.imdbws.com/>

and **gunzip** the `.tsv.gz` files into a directory (e.g. `./imdb`):

```bash
mkdir imdb && cd imdb
for f in name.basics title.basics title.ratings title.akas \
         title.crew title.episode title.principals; do
  curl -O "https://datasets.imdbws.com/$f.tsv.gz" && gunzip "$f.tsv.gz"
done
cd ..
```

Any missing file is skipped with a warning, so you can load a subset.

### Import

```bash
path-extractor -d imdb create-imdb-property-graph --dir ./imdb
```

### How IMDB maps to the graph

| Source file        | Graph                                                                                                                                                                                  |
|--------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `title.basics`     | **Title** node (`id` = `tconst`), labels `Title` + type (`Movie`, `TVSeries`, `TVEpisode`, …); `primaryTitle` → `title`, `runtimeMinutes` → `runtime`; `genres` → multi-valued `genre` |
| `title.ratings`    | `rating` (float) / `votes` (int) properties on the Title                                                                                                                               |
| `name.basics`      | **Person** node (`id` = `nconst`), label `Person`; `primaryName` → `name`, plus `birthYear`, …; `knownForTitles` → `KnownFor` edges                                                    |
| `title.principals` | `Person -[:ActedIn]-> Title` (actor/actress), plus `Produced`, `Composed`, `Edited`, … per role                                                                                        |
| `title.crew`       | `Person -[:Directed]-> Title` / `Person -[:Wrote]-> Title`                                                                                                                             |
| `title.episode`    | `Title -[:EpisodeOf]-> Title`                                                                                                                                                          |
| `title.akas`       | `Title -[:HasAka]-> AkaTitle`                                                                                                                                                          |

Names follow the demo paper: an actor node has label `Person` and a `name`
property, a film has labels `Title` + `Movie` with `title` and `rating`
properties, and acting is an `ActedIn` edge from person to title.

---

## 4. Running queries

### Interactive terminal

```bash
path-extractor -d wikidata gql-tui      # or:  -d imdb gql-tui
```

* Type a query over one or more lines, then an **empty line** to run it.
* `exit` or `Ctrl-D` quits.
* Handy commands: `:limit <n>` (row cap), `:ast` / `:logical` / `:physical`
  (toggle plan printing), `:ufa-dir <path>` (dump the query automaton as
  Graphviz), `:file <path>` (run a query from a file).

### Path modes and path selectors

Each path pattern in a `MATCH` may carry an ISO GQL prefix, combining a **path
mode** (`WALK`, `TRAIL`, `SIMPLE`, `ACYCLIC` — which paths are legal) with a
**path search prefix** (`ALL`, `ANY`, `ALL SHORTEST`, `ANY SHORTEST`,
`SHORTEST <k>` — which of the legal paths are returned). The prefix binds to its
own pattern, so `MATCH ALL TRAIL (a)-[e]->*(b), ANY (c)-[f]->*(d)` is valid.

These combinations execute:

| Prefix                                       | Result                                              |
|----------------------------------------------|-----------------------------------------------------|
| *(no prefix)*                                | one representative path per `(source, target)` pair |
| `ALL` / `WALK` / `ALL WALK`                  | every path                                          |
| `TRAIL` / `ALL TRAIL`                        | every path with no repeated edge                    |
| `SIMPLE` / `ACYCLIC` (with or without `ALL`) | every path with no repeated node                    |
| `ANY` / `ANY 1` / `ANY SHORTEST`             | one path per pair                                   |
| `ALL SHORTEST`                               | every minimum-length path per pair                  |

Any other combination — `ANY TRAIL`, `ALL SHORTEST ACYCLIC`, `ANY <k>` for
`k > 1`, `SHORTEST <k>`, `SHORTEST <k> GROUP` — parses but reports a
not-implemented error. `PATH`/`PATHS` may be appended anywhere the standard
allows and is ignored.

Two deliberate deviations from the standard:

* **No prefix means one path per pair**, not the standard's `ALL WALK`. That is
  the cheap reachability route and the right default for this engine; write
  `ALL WALK` explicitly for standard behaviour.
* **`SIMPLE` is accepted for `ACYCLIC`'s semantics.** The engine forbids
  revisiting the start node, so a closed path whose first node equals its last —
  legal under the standard's `SIMPLE` — is not returned.

### HTTP endpoint

```bash
path-extractor -d wikidata gql-server --port 8005
```

Then send the query as a `query` parameter to `/query/` (GET or POST); the
response is JSON:

```bash
curl -G 'http://localhost:8005/query/' \
     --data-urlencode 'query=MATCH (a)-[e]->(b) RETURN a, b'
```

---

## 5. Example queries

Paste each query into `gql-tui` and press Enter on a blank line to run it.

### Query 1 — stations along a Paris train route (Wikidata)

Starting at *Saint-Michel–Notre-Dame* (`Q801394`), follow "adjacent station"
edges (`P197`) to *Aéroport Charles de Gaulle 1* (`Q742238`) and collect every
station `s` on the way.

**Form A** uses a `Station` label, so first create it (once):

```bash
path-extractor -d wikidata add-node-labels --label Station=Q55488
```

```
MATCH ALL SHORTEST
(:Q801394) ( () -[:P197]-> (s:Station) )* (:Q742238)
RETURN s
```

**Form B** needs no extra label — it tests "is `s` a railway station?" inline
with a nested-star `EXISTS` subquery (`s` is `P31` an instance of a `P279*`
subclass of railway station `Q55488`):

```
MATCH ALL SHORTEST
(:Q801394)
( () -[:P197]-> (s WHERE EXISTS { (s)-[:P31]->( ()-[:P279]-> )* (:Q55488) }) )*
(:Q742238)
RETURN s
```

Both return the list of ~13 stations from Saint-Michel–Notre-Dame to Aéroport
Charles de Gaulle 1. Form B illustrates PathExtractor's support for **nesting
Kleene stars** inside an RPQ.

### Query 2 — Bacon numbers via B-movies (IMDB)

Find actors connected to Kevin Bacon by a chain of shared films, where **every**
film on the path is a "B-movie" (a `Movie` rated below 5.0), and return each
actor `a` together with the list `L` of bad movies on the path:

```
MATCH ALL SHORTEST
(a:Person)
( () -[:ActedIn]-> (L:Movie WHERE L.rating < 5.0) <-[:ActedIn]- () )*
(:Person {name: 'Kevin Bacon'})
RETURN a, L
```

`L` is a capture variable, so each answer row pairs an actor with the *sublist*
of poorly-rated movies linking them to Kevin Bacon — even though the full paths
also contain the `Person` nodes and `ActedIn` edges. If several people share
the name "Kevin Bacon", anchor on his IMDB id instead with
`(:Person {id: 'nm0000102'})`.

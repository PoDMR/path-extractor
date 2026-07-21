//! Regression test for the external-string shard-hash seed bug.
//!
//! Long property keys/values are sharded across `ExtStringStorage` subtables by a
//! hash of their content. If that hash uses a per-process random seed, a database
//! built in one process cannot be queried in another: `get_id_for_long_string`
//! recomputes the shard with a different seed, looks in the wrong subtable, and
//! returns nothing — so e.g. `MATCH (p:Person) RETURN p.name` yields no rows.
//!
//! This must be a **cross-process** test: within a single process ahash caches its
//! seed, so an in-process build+reload would agree even with the buggy hasher and
//! would not catch the regression. We therefore drive the compiled binary twice —
//! once to build the database, once to query it.

use std::io::Write;
use std::process::{Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_path-extractor");

/// Minimal IMDB fixture: a handful of people (with long names) and
/// the movie they acted in. Mirrors the fixture used by the `tsv_import` unit tests.
fn write_fixture(dir: &std::path::Path) {
    let write = |name: &str, rows: &[&str]| {
        std::fs::write(dir.join(name), rows.join("\n")).unwrap();
    };
    write(
        "name.basics.tsv",
        &[
            "nconst\tprimaryName\tbirthYear\tdeathYear\tprimaryProfession\tknownForTitles",
            "nm0000206\tKeanu Reeves\t1964\t\\N\tactor,producer\ttt0133093",
            "nm0000401\tLaurence Fishburne\t1961\t\\N\tactor\ttt0133093",
        ],
    );
    write(
        "title.basics.tsv",
        &[
            "tconst\ttitleType\tprimaryTitle\toriginalTitle\tisAdult\tstartYear\tendYear\truntimeMinutes\tgenres",
            "tt0133093\tmovie\tThe Matrix\tThe Matrix\t0\t1999\t\\N\t136\tAction,Sci-Fi",
        ],
    );
    write(
        "title.principals.tsv",
        &[
            "tconst\tordering\tnconst\tcategory\tjob\tcharacters",
            "tt0133093\t1\tnm0000206\tactor\t\\N\t[\"Neo\"]",
            "tt0133093\t2\tnm0000401\tactor\t\\N\t[\"Morpheus\"]",
        ],
    );
    // Files the importer also reads; empty (header-only) is fine.
    write("title.ratings.tsv", &["tconst\taverageRating\tnumVotes"]);
    write(
        "title.akas.tsv",
        &["titleId\tordering\ttitle\tregion\tlanguage\ttypes\tattributes\tisOriginalTitle"],
    );
    write("title.crew.tsv", &["tconst\tdirectors\twriters"]);
    write(
        "title.episode.tsv",
        &["tconst\tparentTconst\tseasonNumber\tepisodeNumber"],
    );
}

#[test]
fn long_key_property_survives_reload() {
    let tmp = tempfile::tempdir().unwrap();
    let data = tmp.path().join("data");
    let db = tmp.path().join("db");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::create_dir_all(&db).unwrap();
    write_fixture(&data);

    // Process 1: build the property-graph database.
    let build = Command::new(BIN)
        .arg("--database-dir")
        .arg(&db)
        .arg("create-imdb-property-graph")
        .arg("--dir")
        .arg(&data)
        .output()
        .expect("run build");
    assert!(
        build.status.success(),
        "build failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr),
    );

    // Process 2: reload from disk and query a long property key.
    let mut query = Command::new(BIN)
        .arg("--database-dir")
        .arg(&db)
        .arg("gql-tui")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn query");
    query
        .stdin
        .take()
        .unwrap()
        .write_all(b"MATCH (p:Person) RETURN p.name\n\nexit\n")
        .unwrap();
    let out = query.wait_with_output().expect("query output");
    let stdout = String::from_utf8_lossy(&out.stdout);

    assert!(
        stdout.contains("Keanu Reeves") && stdout.contains("Laurence Fishburne"),
        "long-key property lookup returned no rows after reload — shard hash seed is \
         not stable across processes.\nstdout:\n{stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr),
    );
}

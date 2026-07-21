//! HTTP server that answers queries for any [`QueryBackend`].
use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
    time::Duration,
};

use crate::storage::query_engine::{DebugOptions, Engine, QueryBackend};
use actix_cors::Cors;
use actix_web::{
    App, HttpResponse, HttpServer, Responder,
    web::{self, Data},
};
use tokio::runtime::{Builder, Runtime};

/// Process-wide, multi-threaded Tokio runtime dedicated to query execution.
///
/// Actix spawns its request handlers on `actix-rt` worker threads backed by
/// **current-thread** Tokio runtimes. Some physical operators (notably
/// [`PathExec`](crate::datafusion::operator_path) constraint materialisation) call
/// `tokio::task::block_in_place`, which panics unless it runs on a multi-threaded
/// runtime. To honour that invariant we execute every query on this dedicated
/// multi-threaded runtime instead of the actix worker.
fn query_runtime() -> &'static Runtime {
    static RT: OnceLock<Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("failed to build query runtime")
    })
}

/// Run the query HTTP server on the given port.
///
/// The `debug` options control which intermediate representations are printed
/// to stdout for every incoming query.
///
/// # Panics
/// Panics if the server cannot bind to the requested port.
pub async fn run_server<B: QueryBackend + Send + Sync + 'static>(
    port: u16,
    engine: Engine<B>,
    debug: DebugOptions,
    timeout: Duration,
) {
    let engine = Data::new(engine);
    let debug = Data::new(debug);
    let timeout = Data::new(timeout);

    println!("Starting server on port {port}");
    HttpServer::new(move || {
        let cors = Cors::permissive();
        App::new()
            .wrap(cors)
            .app_data(engine.clone())
            .app_data(debug.clone())
            .app_data(timeout.clone())
            .service(
                web::resource("/query/")
                    .route(web::get().to(get_query::<B>))
                    .route(web::post().to(post_query::<B>)),
            )
            .route("query", web::get().to(get_query::<B>))
    })
    .bind(("127.0.0.1", port))
    .unwrap()
    .run()
    .await
    .unwrap();
}

/// Handle a GET /query request.
async fn get_query<B: QueryBackend + Send + Sync + 'static>(
    http_query: web::Query<HashMap<String, String>>,
    engine: Data<Engine<B>>,
    debug: Data<DebugOptions>,
    timeout: Data<Duration>,
) -> impl Responder {
    compute_query(
        engine.into_inner(),
        debug.into_inner(),
        *timeout.into_inner(),
        http_query.get("query").unwrap().clone(),
    )
    .await
}

/// Handle a POST /query request.
async fn post_query<B: QueryBackend + Send + Sync + 'static>(
    http_query: web::Form<HashMap<String, String>>,
    engine: Data<Engine<B>>,
    debug: Data<DebugOptions>,
    timeout: Data<Duration>,
) -> impl Responder {
    compute_query(
        engine.into_inner(),
        debug.into_inner(),
        *timeout.into_inner(),
        http_query.get("query").unwrap().clone(),
    )
    .await
}

/// Execute the query and return a JSON HTTP response.
///
/// The query runs on the dedicated multi-threaded [`query_runtime`] rather than the
/// current-thread actix worker, so operators relying on `block_in_place` do not panic.
async fn compute_query<B: QueryBackend + Send + Sync + 'static>(
    engine: Arc<Engine<B>>,
    debug: Arc<DebugOptions>,
    timeout: Duration,
    query_string: String,
) -> impl Responder + use<B> {
    println!("Incoming query: {query_string}");

    // TODO: this only bounds the async portion of execution. A path query whose
    // heavy work runs synchronously inside `PathExec::execute` (see
    // `datafusion/operator_path.rs`) keeps running on `query_runtime` after we
    // return here — a hard timeout for those requires rewriting the operator to
    // streaming style so it yields at `.await` points.
    let handle =
        query_runtime().spawn(async move { engine.query_to_json(&query_string, &debug).await });
    let abort = handle.abort_handle();

    let result = match tokio::time::timeout(timeout, handle).await {
        Ok(join) => join.expect("query task panicked"),
        Err(_elapsed) => {
            // Ask the task to stop; it unwinds at the next async yield point
            // (which may be only after synchronous PathExec work completes —
            // see TODO above).
            abort.abort();
            return HttpResponse::GatewayTimeout()
                .body(format!("Query timed out after {}s", timeout.as_secs()));
        }
    };

    match result {
        Ok(result) => {
            let body = serde_json::to_string(&result).unwrap();
            HttpResponse::Ok()
                .content_type("application/json")
                .body(body)
        }
        Err(e) => {
            println!("{e:?}");
            HttpResponse::InternalServerError().body(format!("{e:?}"))
        }
    }
}

use crate::{
    App,
    api::{self, ApiError, Result, Sampling},
    backend::{Backend, Generation, Submit, Subscription, Think, Token},
    engine::Change,
    fim, ipc, loras, responses,
    text::{Detokenizer, StopText, ToolText},
    vision,
};
use axum::{
    Json, Router,
    extract::{
        DefaultBodyLimit, Path, Query, State, WebSocketUpgrade,
        rejection::JsonRejection,
        ws::{Message, WebSocket},
    },
    http::{StatusCode, header},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use futures_util::{SinkExt, Stream, StreamExt};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    convert::Infallible,
    pin::Pin,
    sync::{Arc, atomic::Ordering},
    time::{Duration, Instant},
};

pub type JsonBody = std::result::Result<Json<Value>, JsonRejection>;
type Output = Pin<Box<dyn Stream<Item = Result<Value>> + Send>>;

pub fn router(app: Arc<App>) -> Router {
    Router::new()
        .route("/", get(|| async { asset("index.html") }))
        .route(
            "/ui/{name}",
            get(|Path(name): Path<String>| async move { asset(&name) }),
        )
        .route("/health", get(health))
        .route("/v1/models", get(models))
        .route("/props", get(props))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/v1/responses", post(responses))
        .route("/infill", post(infill))
        .route("/v1/images/generations", post(crate::images::generate))
        .route("/ws", get(websocket))
        .route("/engine", get(engine_get).post(engine_post))
        .route("/catalog", get(catalog_get).post(catalog_post))
        .route("/loras", get(loras_get).post(loras_post))
        .route("/loras/search", get(loras_search))
        .route("/loras/about", get(loras_about))
        .route("/paths", post(paths_post))
        .route("/server", get(server_get).post(server_post))
        .route("/pick-folder", post(pick_folder))
        .route("/update", post(update_post))
        .route("/restart", post(restart))
        .route("/settings", get(settings_get).post(settings_post))
        .route("/snapshot", post(snapshot))
        .route("/heap", post(heap_snapshot))
        .route("/tensor", post(tensor_sample))
        .route("/test", post(test_query))
        .route("/chats", get(chats_get))
        .route("/chats/{id}", get(chat_get).put(chat_put).delete(chat_delete))
        .route("/chat/tokens", post(chat_tokens))
        .route(
            "/speed-test",
            get(speed_get).post(speed_start).delete(speed_stop),
        )
        .fallback(|method: axum::http::Method, uri: axum::http::Uri| async move {
            ApiError {
                status: StatusCode::NOT_FOUND,
                ..ApiError::bad(format!("No endpoint {method} {}", uri.path()), "")
            }
        })
        .layer(DefaultBodyLimit::max(64 << 20))
        .with_state(app)
}

pub fn body(body: JsonBody) -> Result<Value> {
    let Json(value) = body.map_err(|_| ApiError::bad("Invalid JSON request body", ""))?;
    if !value.is_object() {
        return Err(ApiError::bad("Request body must be an object", ""));
    }
    Ok(value)
}

async fn health(State(app): State<Arc<App>>) -> Response {
    if app.backend.up().is_ok() {
        Json(json!({"status":"ok"})).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"status":"unavailable"})),
        )
            .into_response()
    }
}
async fn models(State(app): State<Arc<App>>) -> Result<Json<Value>> {
    let (session, meta) = app.backend.up()?;
    let model = Some(session.model.as_str()).filter(|m| !m.is_empty());
    let image = session.image.as_ref().map(|(name, _)| name.as_str());
    Ok(Json(model_list(model, image, crate::paths::ALIASES.map(crate::paths::alias), &meta["ctx"])))
}
// the loaded language model's name and the image model's, each with the alias that names whichever is loaded; a
// request's model field does not select a model: every request goes to the loaded one, one for an image to the loaded
// image model
pub fn model_list(model: Option<&str>, image: Option<&str>, aliases: [Option<String>; 2], ctx: &Value) -> Value {
    let [model_alias, image_alias] = aliases;
    let names = |name: Option<&str>, alias: Option<String>| {
        let name = name.map(str::to_owned);
        let alias = alias.filter(|_| name.is_some()).filter(|a| Some(a) != name.as_ref());
        name.into_iter().chain(alias)
    };
    let models = names(model, model_alias).map(|id| json!({"id":id,"object":"model","created":0,"owned_by":"flashbang",
        "context_length":ctx,"meta":{"n_ctx":ctx,"n_ctx_train":ctx}}));
    let images = names(image, image_alias).map(|id| json!({"id":id,"object":"model","created":0,"owned_by":"flashbang"}));
    json!({"object":"list","data":models.chain(images).collect::<Vec<_>>()})
}
// llama.cpp's server properties, which llama.cpp-style clients read for the context length; n_predict -1: the
// output may run to the end of the context (clients like oh-my-pi otherwise assume a 32k output limit)
async fn props(State(app): State<Arc<App>>) -> Result<Json<Value>> {
    let (_, meta) = app.backend.ready()?;
    Ok(Json(json!({"default_generation_settings":{"n_ctx":meta["ctx"],"params":{"n_predict":-1}},
        "modalities":{"vision":meta["vision"].as_u64().unwrap_or(0) > 0}})))
}

async fn select(app: Arc<App>, change: Change) -> Result<()> {
    tokio::spawn(async move { app.engine.lock().await.select(change).await })
        .await
        .map_err(|e| ApiError::unavailable(e.to_string()))?
}
async fn engine_get(State(app): State<Arc<App>>) -> Json<Value> {
    Json(app.engine.lock().await.state())
}
async fn engine_post(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    // a package's key loads it (beside the other kind's model), null unloads the language model, or the image model
    let request = body(request)?;
    let image = request.get("model").is_none();
    let change = match request.get("model").or(request.get("image")) {
        Some(Value::Null) => Change::Unload { image },
        Some(Value::String(key)) => Change::Load(vec![key.clone()]),
        _ => return Err(ApiError::bad("Expected model or image: a package key or null", "model")),
    };
    select(app.clone(), change).await?;
    Ok(Json(app.engine.lock().await.state()))
}
// the model packages: the catalog with their state here; a download started or cancelled, a package deleted
async fn catalog_get(State(app): State<Arc<App>>) -> Json<Value> {
    let loaded = {
        let engine = app.engine.lock().await;
        [engine.model.clone(), engine.image.clone()]
    };
    let mut status = crate::catalog::status(&app.downloads, &loaded);
    status["version"] = json!(crate::update::VERSION);
    status["update"] = json!(crate::update::available().map(|r| r.version));
    Json(status)
}
// install the newer release: the app quits once its installer runs, which starts it again
async fn update_post(State(app): State<Arc<App>>) -> Result<Json<Value>> {
    if crate::update::available().is_none() {
        return Err(ApiError::bad("No update available", ""));
    }
    let _ = app.actions.send(crate::Action::Update);
    Ok(Json(json!({"ok":true})))
}
async fn catalog_post(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    let key = request["key"].as_str().ok_or_else(|| ApiError::bad("Expected a package key", "key"))?;
    match request["action"].as_str() {
        Some("download") => app.downloads.start(key).map_err(|e| ApiError::bad(format!("{e:#}"), "key"))?,
        Some("cancel") => app.downloads.cancel(key),
        Some("delete") => {
            let engine = app.engine.lock().await;
            if [&engine.model, &engine.image].iter().any(|k| k.as_deref() == Some(key)) {
                return Err(ApiError::bad("Unload the model before deleting its package", "key"));
            }
            drop(engine);
            app.downloads.cancel(key);
            crate::catalog::delete(key).map_err(|e| ApiError::bad(format!("{e:#}"), "key"))?;
        }
        _ => return Err(ApiError::bad("Expected action download, cancel or delete", "action")),
    }
    Ok(catalog_get(State(app)).await)
}
// the image model's LoRAs: the files here and the set in force; one into it or out of it (its strength: null for the usual),
// downloaded from Civitai, deleted or looked up there; the API key its downloads take
async fn loras_get(State(app): State<Arc<App>>) -> Json<Value> {
    let engine = app.backend.lock().frames.get(&ipc::LORAS).and_then(|r| serde_json::from_slice(&r.body).ok());
    Json(loras::status(&app.lora_downloads, engine))
}
async fn loras_post(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    let file = request["file"].as_str().unwrap_or_default();
    let version = request["version"].as_u64().unwrap_or(0);
    let done = match request["action"].as_str() {
        Some("set") => loras::set(file, request["on"].as_bool(), request.get("strength")),
        Some("delete") => loras::delete(file).await,
        Some("look_up") => loras::look_up(file).await,
        Some("download") => loras::download(&app.lora_downloads, request["model"].as_u64().unwrap_or(0), version).await,
        Some("cancel") => Ok(app.lora_downloads.cancel(&version.to_string())),
        Some("key") => loras::set_key(request["key"].as_str().unwrap_or_default()),
        _ => return Err(ApiError::bad("Expected action set, delete, look_up, download, cancel or key", "action")),
    };
    done.map_err(|e| ApiError::bad(format!("{e:#}"), ""))?;
    if matches!(request["action"].as_str(), Some("set" | "delete" | "look_up")) {
        loras::send(&app.backend);
    }
    Ok(loras_get(State(app)).await)
}
async fn loras_search(Query(q): Query<HashMap<String, String>>) -> Result<Json<Value>> {
    let text = |key: &str| q.get(key).map(String::as_str).unwrap_or_default();
    let found = loras::search(text("q"), text("nsfw") == "true", text("cursor")).await;
    Ok(Json(found.map_err(|e| ApiError::unavailable(format!("{e:#}")))?))
}
async fn loras_about(Query(q): Query<HashMap<String, String>>) -> Result<Json<Value>> {
    let text = |key: &str| q.get(key).map(String::as_str).unwrap_or_default();
    Ok(Json(loras::known(text("file"), text("nsfw") == "true").map_err(|e| ApiError::bad(format!("{e:#}"), "file"))?))
}
// a folder: models_dir (packages already in the old folder stay there) or kv_dir (from the engine's next start);
// empty: the default
async fn paths_post(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    let key = request["key"].as_str().filter(|k| ["models_dir", "kv_dir"].contains(k));
    let (Some(key), Some(dir)) = (key, request["dir"].as_str()) else {
        return Err(ApiError::bad("Expected key models_dir or kv_dir, and dir", "key"));
    };
    if key == "models_dir" && (app.downloads.active().is_some() || app.lora_downloads.active().is_some()) {
        return Err(ApiError::bad("Wait for the download to finish or cancel it first", "dir"));
    }
    if !dir.is_empty() {
        std::fs::create_dir_all(dir).map_err(|e| ApiError::bad(format!("Cannot use {dir}: {e}"), "dir"))?;
    }
    let value = if dir.is_empty() { Value::Null } else { json!(dir) };
    crate::paths::set(key, value).map_err(|e| ApiError::unavailable(e.to_string()))?;
    Ok(catalog_get(State(app)).await)
}
// the server settings (desktop.json): the port, the aliases /v1/models lists, the models to load at the start, and the
// Chat page's history
async fn server_get(State(app): State<Arc<App>>) -> Json<Value> {
    let session = app.backend.up().ok().map(|(s, _)| s);
    let model = session.as_ref().map(|s| &s.model).filter(|m| !m.is_empty());
    let image = session.as_ref().and_then(|s| s.image.as_ref()).map(|(name, _)| name);
    let [model_alias, image_alias] = crate::paths::ALIASES.map(|a| crate::paths::alias(a).unwrap_or_default());
    let config = app.engine.lock().await.config.clone();
    let mut command = vec![std::env::current_exe().unwrap_or_default()]; // what starts this app again
    let mut args = std::env::args_os().skip_while(|a| a != "--root");
    if let (Some(flag), Some(root)) = (args.next(), args.next()) {
        command.extend([flag.into(), root.into()]);
    }
    if config != crate::paths::data().join("flashbang.yaml") {
        command.extend(["--config".into(), config]);
    }
    Json(json!({"command":command, "port":crate::paths::port(), "serving":app.port.load(Ordering::Relaxed), "flag":app.port_flag,
        "model_alias":model_alias, "image_alias":image_alias, "model":model, "image":image,
        "auto_load":crate::paths::setting("auto_load") == Some(json!(true)), "chat_history":crate::chats::enabled(),
        "chats_dir":crate::chats::dir(), "chats_default":crate::paths::setting("chats_dir").is_none()}))
}
// the aliases ("" for none); auto_load on or off; chat history on or off, its folder ("" for the default); a port,
// served at once (requests in flight finish on the old one) unless --port holds it
async fn server_post(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    let save = |key, value| crate::paths::set(key, value).map_err(|e| ApiError::unavailable(e.to_string()));
    for (key, default) in crate::paths::ALIASES {
        if let Some(alias) = request.get(key) {
            let alias = alias.as_str().ok_or_else(|| ApiError::bad("Expected an alias", key))?.trim();
            save(key, if alias == default { Value::Null } else { json!(alias) })?;
        }
    }
    for key in ["chat_history", "auto_load"] {
        if let Some(on) = request.get(key) {
            let on = on.as_bool().ok_or_else(|| ApiError::bad("Expected true or false", key))?;
            save(key, if on { json!(true) } else { Value::Null })?;
        }
    }
    if let Some(dir) = request.get("chats_dir") {
        let dir = dir.as_str().ok_or_else(|| ApiError::bad("Expected a folder", "chats_dir"))?.trim();
        if !dir.is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| ApiError::bad(format!("Cannot use {dir}: {e}"), "chats_dir"))?;
        }
        save("chats_dir", if dir.is_empty() { Value::Null } else { json!(dir) })?;
    }
    if let Some(port) = request.get("port") {
        let port = port.as_u64().and_then(|n| u16::try_from(n).ok()).filter(|&n| n > 0);
        let port = port.ok_or_else(|| ApiError::bad("Expected a port from 1 to 65535", "port"))?;
        let listener = if !app.port_flag && port != app.port.load(Ordering::Relaxed) {
            let bound = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, port)).await;
            Some(bound.map_err(|e| ApiError::bad(format!("Cannot serve on port {port}: {e}"), "port"))?)
        } else {
            None
        };
        save("port", if port == crate::paths::PORT { Value::Null } else { json!(port) })?;
        if let Some(listener) = listener {
            let _ = app.actions.send(crate::Action::Serve(listener));
            app.port.store(port, Ordering::Relaxed);
        }
    }
    Ok(server_get(State(app)).await)
}
// a folder from the desktop's own dialog (null: cancelled)
async fn pick_folder(request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    let start = std::path::PathBuf::from(request["start"].as_str().unwrap_or_default());
    let picked = tokio::task::spawn_blocking(move || crate::desktop::pick_folder(&start))
        .await
        .map_err(|e| ApiError::unavailable(e.to_string()))?;
    Ok(Json(json!({"path":picked})))
}
// the selected models again (after an error: started again); {"undo":true}: first the settings it last ran with
// until the engine has taken the setting changes sent: between steps, after its start or a rebuild of its memory
async fn applied(app: &App) {
    let wait = async {
        while let Ok((session, _)) = app.backend.up() {
            let sent = session.sets.load(Ordering::Relaxed);
            let config = app.backend.lock().frames.get(&ipc::CONFIG).and_then(|r| serde_json::from_slice::<Value>(&r.body).ok());
            if sent == 0 || config.is_some_and(|c| c["applied"].as_u64() >= Some(sent)) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
    };
    let _ = tokio::time::timeout(Duration::from_secs(60), wait).await;
}
async fn restart(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    applied(&app).await;
    {
        let mut engine = app.engine.lock().await;
        if request.is_ok_and(|Json(r)| r["undo"] == true) && !engine.running() {
            engine.restore().await.map_err(|e| ApiError::unavailable(format!("{e:#}")))?;
        }
        if engine.model.is_none() && engine.image.is_none() {
            return Err(ApiError::unavailable("No model loaded"));
        }
    }
    select(app, Change::Restart).await?;
    Ok(Json(json!({"ok":true})))
}
async fn settings_get(State(app): State<Arc<App>>) -> Json<Value> {
    Json(
        app.backend
            .lock()
            .frames
            .get(&ipc::CONFIG)
            .and_then(|r| serde_json::from_slice(&r.body).ok())
            .unwrap_or(json!({"error":"no settings from the backend yet"})),
    )
}
async fn heap_snapshot(State(app): State<Arc<App>>) -> Result<Json<Value>> {
    let (session, _) = app.backend.up()?;
    session
        .memory
        .send(ipc::HEAP, &[])
        .map_err(|e| ApiError::unavailable(e.to_string()))?;
    Ok(Json(json!({"ok":true})))
}
async fn tensor_sample(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    let name = request["name"]
        .as_str()
        .filter(|s| !s.is_empty() && s.len() < 256)
        .ok_or_else(|| ApiError::bad("Expected a tensor name", "name"))?;
    let (session, _) = app.backend.ready()?;
    session
        .memory
        .send(ipc::TENSOR, name.as_bytes())
        .map_err(|e| ApiError::unavailable(e.to_string()))?;
    Ok(Json(json!({"ok":true})))
}
async fn settings_post(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    if ["model", "image_model", "image_loras", "ipc"].iter().any(|k| request.get(k).is_some()) {
        return Err(ApiError::bad(
            "Select the models on the Model page; the frontend manages the engine transport",
            "",
        ));
    }
    let values = request
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| {
            (
                k.clone(),
                json!(
                    v.as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| v.to_string())
                ),
            )
        })
        .collect();
    {
        let mut engine = app.engine.lock().await;
        if !engine.running() {   // no engine (none loaded, or it stopped): the file, for its next start
            engine.offline(Some(&Value::Object(values))).await.map_err(|e| ApiError::unavailable(format!("{e:#}")))?;
            engine.publish();
            return Ok(Json(json!({"ok":true})));
        }
    }
    let (session, _) = app.backend.up()?;
    session
        .memory
        .send(
            ipc::SET,
            &serde_json::to_vec(&Value::Object(values)).unwrap(),
        )
        .map_err(|e| ApiError::unavailable(e.to_string()))?;
    session.sets.fetch_add(1, Ordering::Relaxed);
    applied(&app).await;
    Ok(Json(json!({"ok":true})))
}

fn chat_chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: Value,
    finish: Value,
    usage: bool,
) -> Value {
    let mut value = json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,
        "choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
    if usage {
        value["usage"] = Value::Null;
    }
    value
}

async fn chat(State(app): State<Arc<App>>, request: JsonBody) -> Result<Response> {
    let request = body(request)?;
    let stream = request["stream"] == true;
    let include_usage = request["stream_options"]["include_usage"] == true;
    respond(chat_output(&app, request).await?.0, stream, include_usage, OutputKind::Chat).await
}

async fn responses(State(app): State<Arc<App>>, request: JsonBody) -> Result<Response> {
    let request = body(request)?;
    let chat = responses::to_chat(&request)?;
    let (mut output, recommended) = chat_output(&app, chat).await.map_err(responses::rename)?;
    let mut encoder = responses::Encoder::new(&request);
    for key in ["temperature", "top_p"].into_iter().filter(|k| request[k].is_null() && !recommended[k].is_null()) {
        encoder.response[key] = recommended[key].clone();
    }
    if request["stream"] != true {
        while let Some(value) = output.next().await {
            encoder.push(&value?);
            encoder.events.clear();
        }
        return Ok(Json(encoder.response).into_response());
    }
    let events = async_stream::stream! {
        while let Some(value) = output.next().await {
            match value {
                Ok(value) => encoder.push(&value),
                Err(error) => encoder.fail(&error),
            }
            for event in encoder.events.drain(..) {
                yield Ok::<_, Infallible>(Event::default().event(event["type"].as_str().unwrap()).data(event.to_string()));
            }
        }
    };
    Ok(Sse::new(events)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response())
}

// a chat request's chunks, then its chat.completion (or an error): what /v1/chat/completions and /v1/responses send;
// and the sampling defaults it took (api::recommended)
async fn chat_output(app: &App, request: Value) -> Result<(Output, Value)> {
    let (session, meta) = app.backend.ready()?;
    let options = api::chat_options(&request, session.tokens.kind)?;
    let stops = api::stop_strings(&request)?;
    let effort = options.template.get("reasoning_effort").and_then(Value::as_str).unwrap_or("xhigh").to_owned();
    let tokens = session.tokens.clone();
    let (prompt, mut ids) = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
        let prompt = tokens.render(options.messages, options.template)?;
        let ids = tokens.encode(&prompt)?;
        Ok((prompt, ids))
    })
    .await
    .map_err(|e| ApiError::bad(e.to_string(), "messages"))?
    .map_err(|e| ApiError::bad(e.to_string(), "messages"))?;
    // the model card's sampling for what the request leaves out, thinking or not as the template decided
    let recommended = api::recommended(&session.id, crate::tokenizer::Tokens::opens_thinking(&prompt));
    let sampling = Sampling::parse(&request, session.tokens.vocab, &recommended)?;
    let mut pictures = pictures(&request, &meta, session.tokens.kind).await?;
    let pad = session.tokens.kind.pad();
    if !pictures.is_empty() {
        if ids.iter().filter(|&&n| n == pad).count() != pictures.len() {
            return Err(ApiError::bad(
                "image pads in the prompt do not match the images",
                "messages",
            ));
        }
        let mut expanded = Vec::new();
        let mut next = pictures.iter_mut();
        for token in ids {
            if token == pad {
                let picture = next.next().unwrap();
                picture.position = expanded.len();
                expanded.extend(std::iter::repeat_n(
                    token,
                    (picture.nx * picture.ny) as usize,
                ));
            } else {
                expanded.push(token);
            }
        }
        ids = expanded;
    }
    // without an output limit, as llama.cpp (n_predict -1 in /props): the rest of the context
    let context = meta["ctx"].as_u64().unwrap_or(0) as usize;
    let maximum = api::limits(&request, ids.len(), context, context)?;
    let stop_ids = api::token_stops(
        &request,
        session.tokens.vocab,
        session.tokens.eos.iter().copied(),
    )?;
    // the reasoning budget settings, from the engine's last settings frame ("" before one: auto)
    let config: Value = app
        .backend
        .lock()
        .frames
        .get(&ipc::CONFIG)
        .and_then(|r| serde_json::from_slice(&r.body).ok())
        .unwrap_or_default();
    let setting = ["reasoning_budget", "reasoning_budget_percent", "reasoning_budget_levels"].map(|key| {
        let item = config["items"].as_array().into_iter().flatten().find(|s| s["key"] == key);
        item.and_then(|s| s["value"].as_str()).unwrap_or("")
    });
    let think = match session.tokens.tokenizer.token_to_id("</think>") {
        Some(end) if crate::tokenizer::Tokens::opens_thinking(&prompt) => {
            api::reasoning_budget(&request, setting, &effort, maximum)?.map(|budget| Think {
                budget: budget as u32,
                end,
                close: session.tokens.encode(&api::thinking_close(!options.tools.is_empty(), session.tokens.kind)).unwrap(),
            })
        }
        _ => None,
    };
    let mut generation = app.backend.submit(
        &session,
        Submit {
            ids: &ids,
            maximum,
            sampling: &sampling,
            stops: &stop_ids,
            pictures: &pictures,
            keep: &session.tokens.chat_keeps(&ids),
            think: think.as_ref(),
        },
    )?;
    let include_usage = request["stream_options"]["include_usage"] == true;
    let output: Output = Box::pin(async_stream::try_stream! {
        let id = format!(
            "chatcmpl-{}",
            &uuid::Uuid::new_v4().simple().to_string()[..24]
        );
        let created = crate::unix_nanos() / 1_000_000_000;
        let mut detok = Detokenizer::new(session.tokens.clone(), crate::tokenizer::Tokens::opens_thinking(&prompt));
        let mut stopper = StopText::new(stops);
        let mut output = ToolText::new(options.tools, session.tokens.kind);
        let (mut count, mut reasoning_tokens) = (0, 0);
        let mut finish = "stop";
        yield chat_chunk(
            &id,
            created,
            &session.model,
            json!({"role":"assistant","content":""}),
            Value::Null,
            include_usage,
        );
        loop {
            match generation.next().await? {
                Token::Done(reason) => {
                    if reason == 2 || reason == 4 {
                        finish = "length";
                    }
                    break;
                }
                Token::Id(token) => {
                    count += 1;
                    if session.tokens.eos.contains(&token) {
                        continue;
                    }
                    if detok.thinking {
                        reasoning_tokens += 1;
                    }
                    let raw = detok.decode(token);
                    let text = if count > sampling.min_tokens {
                        stopper.push(&raw, false)
                    } else {
                        raw
                    };
                    let (reasoning, content) = detok.route(&text, false);
                    let (content, calls) = output.push(&content, false).map_err(|e| output.log(e))?;
                    let delta = delta(&reasoning, &content, calls);
                    if !delta.as_object().unwrap().is_empty() {
                        yield chat_chunk(
                            &id,
                            created,
                            &session.model,
                            delta,
                            Value::Null,
                            include_usage,
                        );
                    }
                    if stopper.hit {
                        generation.cancel();
                        break;
                    }
                }
                Token::Failed(_) => unreachable!(),
            }
        }
        // reasoning past its budget is the engine's close: the model did not end it on its own
        if let Some(think) = &think
            && reasoning_tokens > think.budget as usize
        {
            crate::note(&format!(
                "reasoning budget: reasoning closed after {} tokens (reasoning_effort {effort}, output limit {maximum})",
                think.budget
            ));
        }
        let tail = detok.flush();
        let (reasoning, content) = detok.route(&stopper.push(&tail, true), true);
        let (content, calls) = output.finish(&content, finish == "length").map_err(|e| output.log(e))?;
        let delta = delta(&reasoning, &content, calls);
        if !delta.as_object().unwrap().is_empty() {
            yield chat_chunk(
                &id,
                created,
                &session.model,
                delta,
                Value::Null,
                include_usage,
            );
        }
        if finish != "length" && options.required && output.calls.is_empty() {
            Err(ApiError::model(
                "Model did not produce the required tool call",
            ))?;
        }
        if request["parallel_tool_calls"] == false && output.calls.len() > 1 {
            Err(ApiError::model(
                "Model produced multiple calls with parallel_tool_calls disabled",
            ))?;
        }
        if finish != "length" && !output.calls.is_empty() {
            finish = "tool_calls";
        }
        let mut message = json!({"role":"assistant","content":if output.content.is_empty() && !output.calls.is_empty() { Value::Null } else { json!(output.content) }});
        if !detok.reasoning.is_empty() {
            message["reasoning_content"] = json!(detok.reasoning);
        }
        if !output.calls.is_empty() {
            message["tool_calls"] = json!(output.calls);
        }
        yield json!({"id":id,"object":"chat.completion","created":created,"model":session.model,
            "choices":[{"index":0,"message":message,"finish_reason":finish}],
            "usage":{"prompt_tokens":ids.len(),"completion_tokens":count,"total_tokens":ids.len()+count as usize,
            "completion_tokens_details":{"reasoning_tokens":reasoning_tokens}}});
    });
    Ok((output, recommended))
}

// a chat request's images in prompt order, read and planned for the vision encoder
async fn pictures(request: &Value, meta: &Value, kind: vision::Kind) -> Result<Vec<vision::Picture>> {
    let mut pictures = Vec::new();
    for message in request["messages"].as_array().unwrap() {
        if let Some(parts) = message["content"].as_array() {
            for part in parts.iter().filter(|p| {
                p.get("image").is_some() || p.get("image_url").is_some() || p["type"] == "image"
            }) {
                let maximum = meta["vision"].as_u64().unwrap_or(0) as usize;
                if maximum == 0 {
                    return Err(ApiError::bad(
                        "no vision encoder in the backend",
                        "messages",
                    ));
                }
                pictures.push(vision::prepare(part, maximum, kind).await.map_err(|e| {
                    ApiError::bad(format!("cannot read an image: {e}"), "messages")
                })?);
            }
        }
    }
    Ok(pictures)
}

// the tokens a chat request's prompt takes, its images' included, and the context: the Chat page's meter
async fn chat_tokens(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let request = body(request)?;
    let (session, meta) = app.backend.ready()?;
    let options = api::chat_options(&request, session.tokens.kind)?;
    let tokens = session.tokens.clone();
    let ids = tokio::task::spawn_blocking(move || tokens.encode(&tokens.render(options.messages, options.template)?))
        .await
        .map_err(|e| ApiError::bad(e.to_string(), "messages"))?
        .map_err(|e| ApiError::bad(e.to_string(), "messages"))?;
    let pad = session.tokens.kind.pad();
    let images: usize = pictures(&request, &meta, session.tokens.kind).await?.iter().map(|p| (p.nx * p.ny) as usize).sum();
    Ok(Json(json!({"tokens":ids.iter().filter(|&&n| n != pad).count() + images, "context":meta["ctx"]})))
}

// the Chat page's saved chats (chats.rs), only while chat_history is on
fn history() -> Result<std::path::PathBuf> {
    if !crate::chats::enabled() {
        return Err(ApiError { status: StatusCode::CONFLICT, ..ApiError::bad("Chat history is off", "") });
    }
    Ok(crate::chats::dir())
}
async fn chats_get() -> Json<Value> {
    let (on, dir) = (crate::chats::enabled(), crate::chats::dir());
    let list = if on {
        let dir = dir.clone();
        tokio::task::spawn_blocking(move || crate::chats::list(&dir)).await.unwrap_or_default()
    } else {
        Vec::new()
    };
    Json(json!({"enabled":on, "dir":dir, "chats":list}))
}
async fn chat_get(Path(id): Path<String>) -> Result<Response> {
    let dir = history()?;
    let bytes = tokio::task::spawn_blocking(move || crate::chats::read(&dir, &id))
        .await
        .map_err(|e| ApiError::unavailable(e.to_string()))?
        .map_err(|e| ApiError { status: StatusCode::NOT_FOUND, ..ApiError::bad(format!("{e:#}"), "id") })?;
    Ok(([(header::CONTENT_TYPE, "application/json")], bytes).into_response())
}
async fn chat_put(Path(id): Path<String>, request: JsonBody) -> Result<Json<Value>> {
    let chat = body(request)?;
    let dir = history()?;
    let bytes = tokio::task::spawn_blocking(move || crate::chats::write(&dir, &id, chat))
        .await
        .map_err(|e| ApiError::unavailable(e.to_string()))?
        .map_err(|e| ApiError::bad(format!("{e:#}"), ""))?;
    Ok(Json(json!({"ok":true, "bytes":bytes})))
}
async fn chat_delete(Path(id): Path<String>) -> Result<Json<Value>> {
    let dir = history()?;
    tokio::task::spawn_blocking(move || crate::chats::delete(&dir, &id))
        .await
        .map_err(|e| ApiError::unavailable(e.to_string()))?
        .map_err(|e| ApiError::bad(format!("{e:#}"), "id"))?;
    Ok(Json(json!({"ok":true})))
}

fn delta(reasoning: &str, content: &str, calls: Vec<Value>) -> Value {
    let mut delta = json!({});
    if !reasoning.is_empty() {
        delta["reasoning_content"] = json!(reasoning);
    }
    if !content.is_empty() {
        delta["content"] = json!(content);
    }
    if !calls.is_empty() {
        delta["tool_calls"] = json!(calls);
    }
    delta
}

enum OutputKind {
    Chat,
    Completion,
    Infill,
}
async fn respond(
    mut output: Output,
    stream: bool,
    include_usage: bool,
    kind: OutputKind,
) -> Result<Response> {
    if !stream {
        let mut last = Value::Null;
        while let Some(value) = output.next().await {
            last = value?;
        }
        return Ok(Json(last).into_response());
    }
    let events = async_stream::stream! {
        while let Some(value) = output.next().await {
            let mut value = match value {
                Ok(value) => value,
                Err(error) => { yield Ok::<_, Infallible>(Event::default().data(error.body().to_string())); break; }
            };
            match kind {
                OutputKind::Chat if value["object"] == "chat.completion" => {
                    yield Ok(Event::default().data(chat_chunk(value["id"].as_str().unwrap(), value["created"].as_u64().unwrap(), value["model"].as_str().unwrap(), json!({}), value["choices"][0]["finish_reason"].clone(), include_usage).to_string()));
                    if include_usage {
                        value["object"] = json!("chat.completion.chunk"); value["choices"] = json!([]);
                        yield Ok(Event::default().data(value.to_string()));
                    }
                    continue;
                }
                OutputKind::Completion if value.get("usage").is_some() => {
                    value["choices"][0]["text"] = json!("");
                    if !include_usage { value.as_object_mut().unwrap().remove("usage"); }
                }
                OutputKind::Infill if value["stop"] == true => { value["content"] = json!(""); }
                _ => {}
            }
            yield Ok(Event::default().data(value.to_string()));
        }
        if !matches!(kind, OutputKind::Infill) { yield Ok(Event::default().data("[DONE]")); }
    };
    Ok(Sse::new(events)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("keep-alive"),
        )
        .into_response())
}

struct CompletionRun {
    generation: Option<Generation>,
    tokens: Arc<crate::tokenizer::Tokens>,
    stops: Vec<String>,
    cut: Option<fim::Cut>,
    min_tokens: u32,
    indent: usize,
    timeout: f64,
}
struct Piece {
    text: String,
    finish: Option<&'static str>,
    count: usize,
    first: Option<Instant>,
}

fn completion_text(mut run: CompletionRun) -> impl Stream<Item = Result<Piece>> + Send {
    async_stream::try_stream! {
        let mut detok = Detokenizer::new(run.tokens.clone(), false);
        let (mut text, mut sent, mut count, mut eligible) = (String::new(), 0, 0, 0);
        let mut first = None;
        let hold = run
            .stops
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(1)
            .saturating_sub(1);
        loop {
            let token = match &mut run.generation {
                Some(g) => g.next().await?,
                None => Token::Done(2),
            };
            let done = match token {
                Token::Id(token) => {
                    count += 1;
                    first.get_or_insert_with(Instant::now);
                    if run.tokens.eos.contains(&token) || fim::STOPS.contains(&token) {
                        continue;
                    }
                    text.push_str(&detok.decode(token));
                    if count <= run.min_tokens as usize {
                        eligible = text.len();
                    }
                    None
                }
                Token::Done(reason) => {
                    text.push_str(&detok.flush());
                    Some(if reason == 2 || reason == 4 {
                        "length"
                    } else {
                        "eos"
                    })
                }
                Token::Failed(_) => unreachable!(),
            };
            let mut end = run
                .stops
                .iter()
                .filter_map(|s| text[eligible..].find(s).map(|i| eligible + i))
                .min();
            if count > run.min_tokens as usize {
                let mut cut = run.cut.as_ref().and_then(|c| c.end(&text));
                if cut.is_none() && run.indent > 0 {
                    cut = text
                        .match_indices('\n')
                        .find(|(at, _)| {
                            let line = text[at + 1..].split('\n').next().unwrap_or("");
                            let body = line.trim_start_matches([' ', '\t']);
                            !body.is_empty() && line.len() - body.len() < run.indent
                        })
                        .map(|(at, _)| at);
                }
                if cut.is_none()
                    && run.timeout > 0.
                    && first.is_some_and(|t| t.elapsed().as_secs_f64() * 1000. > run.timeout)
                    && text.contains('\n')
                {
                    cut = Some(text.len());
                }
                end = end.into_iter().chain(cut).min();
            }
            if let Some(end) = end {
                if let Some(g) = &run.generation {
                    g.cancel();
                }
                yield Piece {
                    text: text[sent..end.max(sent)].into(),
                    finish: Some("cut"),
                    count,
                    first,
                };
                break;
            }
            if let Some(finish) = done {
                yield Piece {
                    text: text[sent..].into(),
                    finish: Some(finish),
                    count,
                    first,
                };
                break;
            }
            let safe = text
                .char_indices()
                .rev()
                .nth(hold.saturating_sub(1))
                .map(|(i, _)| if hold == 0 { text.len() } else { i })
                .unwrap_or(if hold == 0 { text.len() } else { 0 });
            let safe = if run.cut.is_some() {
                safe.min(text.rfind('\n').map(|i| i + 1).unwrap_or(0))
            } else {
                safe
            };
            let safe = safe.max(sent);
            if safe > sent {
                yield Piece {
                    text: text[sent..safe].into(),
                    finish: None,
                    count,
                    first,
                };
                sent = safe;
            }
        }
    }
}

async fn completions(State(app): State<Arc<App>>, request: JsonBody) -> Result<Response> {
    let mut request = body(request)?;
    if request.get("n").is_some_and(|n| n != 1) {
        return Err(ApiError::bad("Only n=1 is supported", "n"));
    }
    if !request["logprobs"].is_null() {
        return Err(ApiError::bad(
            "Log probabilities are not supported",
            "logprobs",
        ));
    }
    let (session, meta) = app.backend.ready()?;
    let context = meta["ctx"].as_u64().unwrap_or(0) as usize;
    let mut maximum = api::number(&request, "max_tokens", 256., 0., context as f64, true)? as usize;
    let mut prompt = request.get("prompt").cloned().unwrap_or(json!(""));
    if let Some(array) = prompt.as_array()
        && array.first().is_some_and(|v| !v.is_number())
    {
        if array.len() != 1 {
            return Err(ApiError::bad(
                "Only one prompt per request is supported",
                "prompt",
            ));
        }
        prompt = array[0].clone();
    }
    let suffix = request.get("suffix").filter(|v| !v.is_null());
    if suffix.is_some_and(|s| !s.is_string()) {
        return Err(ApiError::bad("suffix must be text", "suffix"));
    }
    let (mut ids, text) = if let Some(array) = prompt.as_array() {
        let ids = array
            .iter()
            .map(|v| {
                v.as_u64()
                    .filter(|n| *n < session.tokens.vocab as u64)
                    .map(|n| n as u32)
                    .ok_or_else(|| ApiError::bad("Invalid prompt token IDs", "prompt"))
            })
            .collect::<Result<Vec<_>>>()?;
        let text = session.tokens.decode(&ids);
        (ids, text)
    } else if let Some(text) = prompt.as_str() {
        let ids = if suffix.is_some() {
            fim::prompt(
                &session.tokens,
                text,
                context.saturating_sub(maximum.min(context / 4) + 1),
                &[],
                "",
            )?
        } else {
            session
                .tokens
                .encode(text)
                .map_err(|e| ApiError::bad(e.to_string(), "prompt"))?
        };
        (ids, text.to_owned())
    } else {
        return Err(ApiError::bad("prompt must be text or token IDs", "prompt"));
    };
    let cut = if let Some(suffix) = suffix {
        Some(fim::Cut::new(
            prompt.as_str().unwrap_or(""),
            suffix.as_str().unwrap(),
        ))
    } else {
        fim::unsuffix(&session.tokens, &mut ids).map(|(p, s)| fim::Cut::new(&p, &s))
    };
    if ids.is_empty() {
        return Err(ApiError::bad("The prompt is empty", "prompt"));
    }
    if maximum > 0 {
        maximum = api::limits(&request, ids.len(), context, 256)?;
    }
    if request["min_tokens"].is_null() {
        request["min_tokens"] = json!(u32::from(ids.contains(&fim::SUFFIX) && maximum > 0));
    }
    let sampling = Sampling::parse(&request, session.tokens.vocab, &Value::Null)?;
    if sampling.min_tokens as usize > maximum {
        return Err(ApiError::bad(
            "min_tokens exceeds the output limit",
            "min_tokens",
        ));
    }
    let stops = api::stop_strings(&request)?;
    let stop_ids = api::token_stops(
        &request,
        session.tokens.vocab,
        session.tokens.eos.iter().copied().chain(fim::STOPS),
    )?;
    let generation = if maximum > 0 {
        Some(app.backend.submit(
            &session,
            Submit {
                ids: &ids,
                maximum,
                sampling: &sampling,
                stops: &stop_ids,
                pictures: &[],
                keep: &fim::keeps(&session.tokens, &ids),
                think: None,
            },
        )?)
    } else {
        None
    };
    let stream = request["stream"] == true;
    let include_usage = request["stream_options"]["include_usage"] == true;
    let output: Output = Box::pin(async_stream::try_stream! {
        let id = format!("cmpl-{}", &uuid::Uuid::new_v4().simple().to_string()[..24]);
        let created = crate::unix_nanos() / 1_000_000_000;
        let piece = |text: &str, finish: Value| {
            json!({"id":id,"object":"text_completion","created":created,"model":session.model,
            "choices":[{"text":text,"index":0,"logprobs":null,"finish_reason":finish}]})
        };
        let mut out = if request["echo"] == true {
            text
        } else {
            String::new()
        };
        if !out.is_empty() {
            yield piece(&out, Value::Null);
        }
        let pieces = completion_text(CompletionRun {
            generation,
            tokens: session.tokens.clone(),
            stops,
            cut,
            min_tokens: sampling.min_tokens,
            indent: 0,
            timeout: 0.,
        });
        futures_util::pin_mut!(pieces);
        while let Some(item) = pieces.next().await {
            let item = item?;
            out.push_str(&item.text);
            if !item.text.is_empty() {
                yield piece(&item.text, Value::Null);
            }
            if let Some(finish) = item.finish {
                let mut result = piece(
                    &out,
                    json!(if finish == "length" { "length" } else { "stop" }),
                );
                result["usage"] = json!({"prompt_tokens":ids.len(),"completion_tokens":item.count,"total_tokens":ids.len()+item.count});
                yield result;
            }
        }
    });
    respond(output, stream, include_usage, OutputKind::Completion).await
}

async fn infill(State(app): State<Arc<App>>, request: JsonBody) -> Result<Response> {
    let mut request = body(request)?;
    let (session, meta) = app.backend.ready()?;
    let context = meta["ctx"].as_u64().unwrap_or(0) as usize;
    let predict = api::number(&request, "n_predict", -1., -1., context as f64, true)? as i64;
    let mut maximum = match predict {
        -1 => 256,
        0 => 1,
        n => n as usize,
    };
    let prefix = request["input_prefix"].as_str().unwrap_or("");
    let middle = request["prompt"].as_str().unwrap_or("");
    let ids = fim::prompt(
        &session.tokens,
        prefix,
        context.saturating_sub(maximum.min(context / 4) + 1),
        request["input_extra"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]),
        middle,
    )?;
    let cut = Some(fim::Cut::new(
        &format!("{prefix}{middle}"),
        request["input_suffix"].as_str().unwrap_or(""),
    ));
    maximum = maximum.min(context.saturating_sub(1 + ids.len()));
    if maximum == 0 {
        return Err(ApiError::bad(
            "The prompt exceeds the maximum context length",
            "input_prefix",
        ));
    }
    for (key, value) in [
        ("temperature", json!(0.8)),
        ("top_k", json!(40)),
        ("min_tokens", json!(1)),
    ] {
        request.as_object_mut().unwrap().entry(key).or_insert(value);
    }
    let sampling = Sampling::parse(&request, session.tokens.vocab, &Value::Null)?;
    if sampling.min_tokens as usize > maximum {
        return Err(ApiError::bad(
            "min_tokens exceeds the output limit",
            "min_tokens",
        ));
    }
    let stops = api::stop_strings(&request)?;
    let stop_ids = api::token_stops(
        &request,
        session.tokens.vocab,
        session.tokens.eos.iter().copied().chain(fim::STOPS),
    )?;
    let generation = Some(app.backend.submit(
        &session,
        Submit {
            ids: &ids,
            maximum,
            sampling: &sampling,
            stops: &stop_ids,
            pictures: &[],
            keep: &fim::keeps(&session.tokens, &ids),
            think: None,
        },
    )?);
    let indent = api::number(&request, "n_indent", 0., 0., 1048576., true)? as usize;
    let timeout = api::number(&request, "t_max_predict_ms", 0., 0., f64::MAX, false)?;
    let stream = request["stream"] == true;
    let output: Output = Box::pin(async_stream::try_stream! {
        let started = Instant::now();
        let mut out = String::new();
        let pieces = completion_text(CompletionRun {
            generation,
            tokens: session.tokens.clone(),
            stops,
            cut,
            min_tokens: sampling.min_tokens,
            indent,
            timeout,
        });
        futures_util::pin_mut!(pieces);
        while let Some(item) = pieces.next().await {
            let mut item = item?;
            if predict == 0 {
                item.text.clear();
            }
            out.push_str(&item.text);
            if !item.text.is_empty() {
                yield json!({"content":item.text,"stop":false});
            }
            if let Some(finish) = item.finish {
                let now = Instant::now();
                let first = item.first.unwrap_or(now);
                let seconds = now.duration_since(first).as_secs_f64();
                yield json!({"content":out,"stop":true,"stop_type":match finish {"eos"=>"eos","length"=>"limit",_=>"word"},
                    "model":session.model,"tokens_predicted":item.count,"tokens_evaluated":ids.len(),"truncated":false,
                    "timings":{"prompt_n":ids.len(),"prompt_ms":first.duration_since(started).as_secs_f64()*1000.,"predicted_n":item.count,
                    "predicted_ms":seconds*1000.,"predicted_per_second":item.count as f64/seconds.max(1e-6)}});
            }
        }
    });
    respond(output, stream, false, OutputKind::Infill).await
}

async fn websocket(
    State(app): State<Arc<App>>,
    Query(query): Query<HashMap<String, String>>,
    upgrade: WebSocketUpgrade,
) -> Response {
    upgrade.max_message_size(1024).on_upgrade(move |socket| {
        browser(
            socket,
            app.backend.clone(),
            query.get("batch").is_some_and(|v| v == "1"),
        )
    })
}
async fn browser(socket: WebSocket, backend: Arc<Backend>, batch: bool) {
    let Subscription {
        id,
        replay,
        mut receiver,
        bytes,
    } = backend.subscribe();
    let (mut sender, mut reader) = socket.split();
    let send = async {
        for frame in replay {
            sender.send(Message::Binary(frame.into())).await?;
        }
        let mut heartbeat = tokio::time::interval(Duration::from_secs(30));
        loop {
            tokio::select! {
                message = reader.next() => match message { None | Some(Err(_)) | Some(Ok(Message::Close(_))) => break, _ => {} },
                _ = heartbeat.tick() => { sender.send(Message::Ping(Vec::new().into())).await?; }
                frame = receiver.recv() => {
                    let Some(frame) = frame else { break; };
                    bytes.fetch_sub(frame.len(), Ordering::Relaxed);
                    let mut data = (*frame).clone();
                    if batch {
                        tokio::time::sleep(Duration::from_secs_f64(1. / 30.)).await;
                        while let Ok(frame) = receiver.try_recv() { bytes.fetch_sub(frame.len(), Ordering::Relaxed); data.extend_from_slice(&frame); }
                    }
                    if !matches!(tokio::time::timeout(Duration::from_secs(1), sender.send(Message::Binary(data.into()))).await, Ok(Ok(()))) { break; }
                }
            }
        }
        Ok::<_, axum::Error>(())
    };
    let _ = send.await;
    backend.unsubscribe(id);
    let _ = sender.close().await;
}

async fn snapshot(State(app): State<Arc<App>>) -> Result<Json<Value>> {
    let app_copy = app.clone();
    let result =
        tokio::spawn(
            async move { crate::snapshot::capture(&app_copy.backend, &app_copy.root).await },
        )
        .await
        .map_err(|e| ApiError::unavailable(e.to_string()))??;
    Ok(Json(result))
}
// a long prompt that no cache has, for one token: RUNTIME.md from a paragraph on, after a line of its own. A slow model is
// stopped after half a minute
fn test_prefill(app: &App) -> Result<Json<Value>> {
    const TEXT: &str = include_str!("../../RUNTIME.md");
    let (session, meta) = app.backend.ready()?;
    let now = crate::unix_nanos();
    let starts = TEXT.match_indices("\n\n").map(|(i, _)| i).collect::<Vec<_>>();
    let (end, start) = TEXT.split_at(starts[(now / 1000) as usize % starts.len()]);
    let prompt = session
        .tokens
        .render(json!([{"role":"user", "content":format!("Notes, copy {now}:{start}\n{end}")}]), Default::default())
        .map_err(|e| ApiError::bad(e.to_string(), ""))?;
    let mut ids = session.tokens.encode(&prompt).map_err(|e| ApiError::bad(e.to_string(), ""))?;
    ids.truncate((meta["ctx"].as_u64().unwrap_or(0) as usize).saturating_sub(2).min(32768));
    let sampling = Sampling::parse(&json!({"temperature":0}), session.tokens.vocab, &Value::Null)?;
    let mut generation = app.backend.submit(
        &session,
        Submit {
            ids: &ids,
            maximum: 1,
            sampling: &sampling,
            stops: &[],
            pictures: &[],
            keep: &[ids.len() as u32 + 1], // past its end: no snapshot of it is taken
            think: None,
        },
    )?;
    let id = generation.id;
    tokio::spawn(async move {
        let read = async { while matches!(generation.next().await, Ok(Token::Id(_))) {} };
        let _ = tokio::time::timeout(Duration::from_secs(30), read).await;
    });
    Ok(Json(json!({"id":id, "prompt":ids.len()})))
}
// the chat template's options for a reply without reasoning: Inkling's and GLM's have no thinking switch (their least effort:
// none, low)
fn plain(session: &crate::backend::Session) -> serde_json::Map<String, Value> {
    let effort = match session.tokens.kind {
        vision::Kind::Inkling => Some("none"),
        vision::Kind::Glm => Some("low"),
        _ => None,
    };
    [("enable_thinking".into(), json!(false))]
        .into_iter()
        .chain(effort.map(|e| ("reasoning_effort".into(), json!(e))))
        .collect()
}

// stories about cats back to back, each in another scene, until Loop story is turned off; a model that is loading or
// was changed is waited for
async fn stories(backend: Arc<Backend>) {
    let scenes = include_str!("stories.txt").lines().collect::<Vec<_>>();
    let mut next = (crate::unix_nanos() / 1000) as usize;
    loop {
        next += 7; // (no divisor of their number: all of them before one comes again)
        if let Ok(mut generation) = story(&backend, scenes[next % scenes.len()]) {
            while matches!(generation.next().await, Ok(Token::Id(_))) {}
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}
fn story(backend: &Arc<Backend>, scene: &str) -> Result<crate::backend::Generation> {
    let (session, meta) = backend.ready()?;
    let ask = format!(
        concat!(
            "Tell me a very long story about cats: {}. Cats doing cat things, and no people. Keep to what can be seen: ",
            "every sentence says which cat, what it looks like, what it does and where. Plain paragraphs, no headings. ",
            "Just keep going."
        ),
        scene
    );
    let prompt = session
        .tokens
        .render(json!([{"role":"user", "content":ask}]), plain(&session))
        .map_err(|e| ApiError::bad(e.to_string(), ""))?;
    let ids = session.tokens.encode(&prompt).map_err(|e| ApiError::bad(e.to_string(), ""))?;
    let sampling = Sampling::parse(&json!({"temperature":0.9}), session.tokens.vocab, &Value::Null)?;
    backend.submit(
        &session,
        Submit {
            ids: &ids,
            maximum: (meta["ctx"].as_u64().unwrap_or(0) as usize / 2).min(3000),
            sampling: &sampling,
            stops: &session.tokens.eos.iter().copied().collect::<Vec<_>>(),
            pictures: &[],
            keep: &[],
            think: None,
        },
    )
}

// a story, or with {"prefill":true} a long prompt, with {"image":true} a picture, with {"stories":true|false} Loop story
// on or off
async fn test_query(State(app): State<Arc<App>>, request: JsonBody) -> Result<Json<Value>> {
    let what = body(request).unwrap_or_default();
    if what["image"] == true {
        crate::images::test(app)?;
        return Ok(Json(json!({"ok":true})));
    }
    if what["prefill"] == true {
        return test_prefill(&app);
    }
    if let Some(on) = what["stories"].as_bool() {
        let mut task = app.backend.stories.lock().unwrap();
        if !on {
            if let Some(t) = task.take() {
                t.abort(); // its reply ends with it
            }
        } else if task.is_none() {
            app.backend.ready()?;
            *task = Some(tokio::spawn(stories(app.backend.clone())));
        }
        return Ok(Json(json!({"stories":on})));
    }
    let (session, _) = app.backend.ready()?;
    let number = app.test_number.fetch_add(1, Ordering::Relaxed);
    let ideas = [
        "a cat who runs a tiny bakery",
        "a lighthouse keeper's cat",
        "a cat who learns to sail",
        "a cat detective in Paris",
        "a cat living on a space station",
        "a cat and a very old tortoise",
        "a cat who collects buttons",
        "a cat orchestra",
        "a cat who is afraid of mice",
        "a cat mayor of a small town",
        "a cat who writes letters",
        "a cat at the opera",
        "a dog who guards a library",
        "a fox who repairs clocks",
        "an owl who teaches night school",
        "a goat on a mountain railway",
        "a heron who runs a ferry",
        "a badger who bakes bread for the whole valley",
        "two rabbits who open a hotel",
        "a hedgehog postmaster",
        "a crow who keeps a museum of lost things",
        "a bear who tends a lighthouse garden",
        "a mouse who sails a walnut shell",
        "an otter who forecasts the weather",
    ];
    let system = format!(
        concat!(
            "You are a storyteller. Tell long, rambling, cheerful stories with many small digressions, ",
            "named side characters, food, weather and the sounds of the place. Write plain paragraphs: no lists, no headings, ",
            "no morals at the end. Let the story wander from one place to the next, and come back to where it started only ",
            "at the very end, when everyone sits down to supper. Ideas to draw on: {}."
        ),
        ideas.join("; ")
    );
    let messages = json!([
        {"role":"system", "content":system},
        {"role":"user", "content":"Tell me a long story."}
    ]);
    // Inkling's template ends before the model's turn, whose header the model writes itself: an opening without one is
    // text outside any message, which it answers with babble. GLM's opens the reasoning: an opening ends it first.
    let inkling = session.tokens.kind == vision::Kind::Inkling;
    let glm = session.tokens.kind == vision::Kind::Glm;
    let prompt = session
        .tokens
        .render(messages, plain(&session))
        .map_err(|e| ApiError::bad(e.to_string(), ""))?;
    let mut ids = session
        .tokens
        .encode(&prompt)
        .map_err(|e| ApiError::bad(e.to_string(), ""))?;
    if number > 0 {
        let opening = format!(
            "{}Once upon a time, there was {}.",
            if inkling { "<|message_model|><|content_text|>" } else if glm { "</think>" } else { "" },
            ideas[(number + 1) % ideas.len()]
        );
        // Keep the base prompt's tokens intact so later clicks reuse its snapshot.
        ids.extend(
            session
                .tokens
                .encode(&opening)
                .map_err(|e| ApiError::bad(e.to_string(), ""))?,
        );
    }
    let sampling = Sampling::parse(&json!({"temperature":0.8}), session.tokens.vocab, &Value::Null)?;
    let mut generation = app.backend.submit(
        &session,
        Submit {
            ids: &ids,
            maximum: 600,
            sampling: &sampling,
            stops: &session.tokens.eos.iter().copied().collect::<Vec<_>>(),
            pictures: &[],
            keep: &[],
            think: None,
        },
    )?;
    let id = generation.id;
    tokio::spawn(async move { while matches!(generation.next().await, Ok(Token::Id(_))) {} });
    let running = {
        let state = app.backend.lock();
        state.waiting.len() + state.seqs.len()
    };
    Ok(Json(json!({"id":id,"prompt":ids.len(),"running":running})))
}

async fn speed_get(State(app): State<Arc<App>>) -> Json<Value> {
    Json(app.speed.state.lock().unwrap().clone())
}
async fn speed_start(State(app): State<Arc<App>>) -> Result<Json<Value>> {
    Ok(Json(app.speed.start(app.backend.clone())?))
}
async fn speed_stop(State(app): State<Arc<App>>) -> Json<Value> {
    app.speed.stop();
    Json(json!({"ok":true}))
}

fn asset(name: &str) -> Response {
    macro_rules! assets { ($($file:literal),*) => { match name { $($file => Some(include_bytes!(concat!("../../ui/", $file)).as_slice()),)* _ => None } }; }
    let data = assets!(
        "index.html",
        "app.js",
        "brand.js",
        "chat.js",
        "dream.js",
        "heatmap.js",
        "markdown.js",
        "kvmap.js",
        "loras.js",
        "memory.js",
        "models.js",
        "tensors.js",
        "speed.js",
        "memory-plan.js",
        "settings.js",
        "state.js",
        "streams.js",
        "strip.js",
        "terminal.js",
        "timeline.js",
        "TerminalFont-9x16.png"
    );
    match data {
        Some(data) => (
            [(
                header::CONTENT_TYPE,
                if name.ends_with(".js") {
                    "text/javascript; charset=utf-8"
                } else if name.ends_with(".png") {
                    "image/png"
                } else {
                    "text/html; charset=utf-8"
                },
            )],
            data,
        )
            .into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

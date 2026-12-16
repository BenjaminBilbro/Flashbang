// /v1/images/generations: OpenAI's image API on the loaded image model. Beyond it: steps and seed (an image's seed comes
// back with it), and with progress true a stream also has an image_generation.progress event a step
use crate::{
    App,
    api::{self, ApiError, Result},
    backend::{Draw, Shot},
    http::{JsonBody, body},
};
use axum::{
    Json,
    extract::State,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
};
use base64::{Engine, engine::general_purpose::STANDARD};
use futures_util::{Stream, StreamExt};
use image::{ExtendedColorType, ImageEncoder, codecs};
use serde_json::{Value, json};
use std::{convert::Infallible, sync::Arc, time::Duration};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Format {
    Png,
    Jpeg(u8), // its quality
    Webp,
}

impl Format {
    fn name(self) -> &'static str {
        match self {
            Format::Png => "png",
            Format::Jpeg(_) => "jpeg",
            Format::Webp => "webp",
        }
    }

    fn encode(self, rgb: &[u8], w: u32, h: u32) -> image::ImageResult<Vec<u8>> {
        let (mut out, color) = (Vec::new(), ExtendedColorType::Rgb8);
        match self {
            Format::Png => codecs::png::PngEncoder::new(&mut out).write_image(rgb, w, h, color)?,
            Format::Jpeg(q) => codecs::jpeg::JpegEncoder::new_with_quality(&mut out, q).write_image(rgb, w, h, color)?,
            Format::Webp => codecs::webp::WebPEncoder::new_lossless(&mut out).write_image(rgb, w, h, color)?,
        }
        Ok(out)
    }
}

#[derive(Debug)]
struct Options {
    prompt: String,
    n: u64,
    w: u32,
    h: u32,
    quality: &'static str,
    steps: u32,
    seed: u64,
    format: Format,
    url: bool, // data: URLs instead of b64_json
    stream: bool,
    previews: u32,
    progress: bool, // a stream's
}

// a request's options for the image model the engine's hello describes
fn options(request: &Value, model: &Value) -> Result<Options> {
    let text = |key: &str| match &request[key] {
        Value::Null => Ok(""),
        Value::String(s) => Ok(s.as_str()),
        _ => Err(ApiError::bad(format!("Invalid {key}"), key)),
    };
    let prompt = text("prompt")?;
    if prompt.trim().is_empty() {
        return Err(ApiError::bad("Expected a prompt", "prompt"));
    }
    let max = model["max_pixels"].as_u64().unwrap_or(0);
    let (w, h) = match text("size")? {
        "" | "auto" => {
            let side = 1024.min((max as f64).sqrt() as u32 / 16 * 16);
            (side, side)
        }
        size => size
            .split_once('x')
            .and_then(|(w, h)| Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?)))
            .ok_or_else(|| ApiError::bad("Expected a size like 1024x1024, or auto", "size"))?,
    };
    if w.min(h) < 64 || w.max(h) > 8192 || w % 16 != 0 || h % 16 != 0 {
        return Err(ApiError::bad("The sides of an image must be multiples of 16 from 64 to 8192", "size"));
    }
    if w as u64 * h as u64 > max {
        return Err(ApiError::bad(
            format!("{w}x{h} is larger than the image model was loaded for, {max} pixels (the image_max_mp setting)"),
            "size",
        ));
    }
    let standard = model["steps"].as_u64().unwrap_or(16) as f64;
    let (quality, steps) = match text("quality")? {
        "" | "auto" => ("auto", standard),
        "high" | "hd" => ("high", standard),
        "medium" | "standard" => ("medium", (standard / 2.).max(3.)),   // (fewer than 3: noise)
        "low" => ("low", (standard / 4.).max(3.)),
        _ => return Err(ApiError::bad("Expected quality low, medium, high or auto", "quality")),
    };
    let compression = api::number(request, "output_compression", 100., 0., 100., true)? as u8;
    let format = match text("output_format")? {
        "" | "png" => Format::Png,
        "jpeg" | "jpg" => Format::Jpeg(compression.max(1)),
        "webp" => Format::Webp,
        _ => return Err(ApiError::bad("Expected output_format png, jpeg or webp", "output_format")),
    };
    if text("background")? == "transparent" {
        return Err(ApiError::bad("The image model makes no transparent backgrounds", "background"));
    }
    let url = match text("response_format")? {
        "" | "b64_json" => false,
        "url" => true,
        _ => return Err(ApiError::bad("Expected response_format b64_json or url", "response_format")),
    };
    let seed = match request["seed"].as_u64() {
        Some(seed) => seed,
        None if request["seed"].is_null() => uuid::Uuid::new_v4().as_u128() as u32 as u64,
        None => return Err(ApiError::bad("Invalid seed", "seed")),
    };
    Ok(Options {
        prompt: prompt.to_owned(),
        n: api::number(request, "n", 1., 1., 10., true)? as u64,
        w,
        h,
        quality,
        steps: api::number(request, "steps", steps.round(), 1., 100., true)? as u32,
        seed,
        format,
        url,
        stream: request["stream"] == true,
        previews: api::number(request, "partial_images", 0., 0., 3., true)? as u32,
        progress: request["stream"] == true && request["progress"] == true,
    })
}

pub async fn generate(State(app): State<Arc<App>>, request: JsonBody) -> Result<Response> {
    let request = body(request)?;
    let (session, meta) = app.backend.up()?;
    let Some((name, tokens)) = &session.image else {
        return Err(ApiError::unavailable("No image model is loaded"));
    };
    let mut model = meta["image"].clone();
    if let Some(steps) = crate::loras::steps() {
        model["steps"] = steps.into(); // a distillation LoRA's, in force
    }
    let options = options(&request, &model)?;
    let messages = json!([{"role":"user", "content":options.prompt}]);
    let ids = tokens
        .render(messages, Default::default())
        .and_then(|text| tokens.encode(&text))
        .map_err(|e| ApiError::bad(e.to_string(), "prompt"))?;
    let most = meta["image"]["max_tokens"].as_u64().unwrap_or(0) as usize;
    if ids.len() > most {
        return Err(ApiError::bad(format!("The prompt is {} tokens, at most {most} fit the image model", ids.len()), "prompt"));
    }

    let Options { n, w, h, format, stream, url, quality, previews, progress, steps, seed, .. } = options;
    let (prompt_tokens, image_tokens) = (ids.len() as u64, w as u64 * h as u64 / 256);
    let size = format!("{w}x{h}");
    let created = crate::unix_nanos() / 1_000_000_000;
    let usage = move |images: u64| {
        json!({"input_tokens":prompt_tokens, "input_tokens_details":{"text_tokens":prompt_tokens, "image_tokens":0},
            "output_tokens":images * image_tokens, "total_tokens":prompt_tokens + images * image_tokens})
    };
    let common = json!({"created_at":created, "model":name, "size":size, "quality":quality, "background":"opaque", "output_format":format.name()});
    let (session, facts) = (session.clone(), common.clone());

    // the stream's events; an image_generation.completed an image
    let events = async_stream::try_stream! {
        for i in 0..n {
            let seed = seed.wrapping_add(i);
            let previews = if stream { previews } else { 0 };
            let mut drawing = app.backend.draw(&session, Draw { ids: &ids, width: w, height: h, steps, previews, seed })?;
            let mut partial = 0;
            loop {
                let (kind, rgb) = match drawing.next().await? {
                    Shot::Step(done) => {
                        if progress {
                            yield json!({"type":"image_generation.progress", "image":i, "step":done, "steps":steps});
                        }
                        continue;
                    }
                    Shot::Preview(rgb) => ("partial_image", rgb),
                    Shot::Done(rgb) => ("completed", rgb),
                    Shot::Failed(_) => unreachable!(),
                };
                let (backend, id) = (app.backend.clone(), drawing.id);
                let encode = move || {
                    backend.show(id, &rgb, w, h);
                    format.encode(&rgb, w, h)
                };
                let file = tokio::task::spawn_blocking(encode)
                    .await
                    .map_err(|e| ApiError::unavailable(e.to_string()))?
                    .map_err(|e| ApiError::unavailable(e.to_string()))?;
                let mut event = facts.clone();
                event["type"] = json!(format!("image_generation.{kind}"));
                event["b64_json"] = json!(STANDARD.encode(file));
                if kind == "completed" {
                    event["seed"] = json!(seed);
                    event["usage"] = usage(1);
                    yield event;
                    break;
                }
                event["partial_image_index"] = json!(partial);
                partial += 1;
                yield event;
            }
        }
    };
    if stream {
        return Ok(sse(events));
    }
    let mut data = Vec::new();
    futures_util::pin_mut!(events);
    while let Some(event) = events.next().await {
        let mut event = event?;
        let b64 = event["b64_json"].take();
        data.push(if url {
            json!({"url":format!("data:image/{};base64,{}", format.name(), b64.as_str().unwrap()), "seed":event["seed"]})
        } else {
            json!({"b64_json":b64, "seed":event["seed"]})
        });
    }
    let mut response = json!({"created":created, "data":data, "usage":usage(n)});
    for key in ["model", "size", "quality", "background", "output_format"] {
        response[key] = common[key].clone();
    }
    Ok(Json(response).into_response())
}

// the dashboard's Test image: a 512 x 512 cat, its coat, what it does and the style drawn by lot
pub fn test(app: Arc<App>) -> Result<()> {
    const CATS: [&str; 16] = [
        "ginger tabby cat", "black cat", "fluffy white cat", "grey tabby cat", "calico cat", "Siamese cat", "tuxedo cat", "Maine Coon cat",
        "Russian Blue cat", "tortoiseshell cat", "hairless Sphynx cat", "Bengal cat", "Persian cat", "Scottish Fold cat", "tiny ginger kitten",
        "chubby orange cat",
    ];
    const SCENES: [&str; 28] = [
        "asleep in a basket of warm laundry", "captaining a small wooden sailboat in a storm", "kneading dough in a village bakery at dawn",
        "floating in a space station, the Earth in the window", "reading a newspaper in a Paris cafe", "peeking out of a cardboard box",
        "leaping after a butterfly in a wildflower meadow", "playing a grand piano on a concert stage", "riding a scooter through Rome",
        "wearing a detective's hat under a street lamp in the fog", "sitting on a throne in a velvet cape and a crown",
        "watching the rain from a windowsill full of plants", "on a surfboard on a huge turquoise wave", "in a wizard's library among floating candles",
        "fishing from a pier at sunset", "curled up on top of a warm old television", "exploring a jungle temple with a lantern",
        "in a knitted scarf in falling snow", "at the controls of a steam locomotive", "painting at an easel in a messy studio",
        "walking along a neon lit Tokyo alley at night", "in a hot air balloon over green valleys", "serving noodles at a street food stall",
        "in a field of giant sunflowers", "as an astronaut planting a flag on the moon", "guarding a pile of gold coins like a dragon",
        "in a bathtub full of bubbles with a rubber duck", "on a mossy rock beside a waterfall",
    ];
    const STYLES: [&str; 12] = [
        "A photo", "A cinematic film still, dramatic light,", "A loose watercolor painting", "A thick oil painting in the Dutch Golden Age manner",
        "A Japanese woodblock print", "16-bit pixel art", "A children's book illustration", "A claymation still", "A 1930s travel poster",
        "A stained glass window", "A charcoal sketch", "A cheerful 3D animated film frame",
    ];
    if app.backend.up()?.0.image.is_none() {
        return Err(ApiError::unavailable("No image model is loaded"));
    }
    let lot = uuid::Uuid::new_v4().into_bytes();
    let pick = |from: &[&'static str], i: usize| from[lot[i] as usize % from.len()];
    let prompt = format!("{} of a {} {}", pick(&STYLES, 0), pick(&CATS, 1), pick(&SCENES, 2));
    tokio::spawn(generate(State(app), Ok(Json(json!({"prompt":prompt, "size":"512x512"})))));
    Ok(())
}

fn sse(events: impl Stream<Item = Result<Value>> + Send + 'static) -> Response {
    let events = events.map(|event| {
        let event = event.unwrap_or_else(|error| {
            let mut value = error.body();
            value["type"] = json!("error");
            value
        });
        Ok::<_, Infallible>(Event::default().event(event["type"].as_str().unwrap()).data(event.to_string()))
    });
    Sse::new(events).keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("keep-alive")).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_become_options() {
        let model = json!({"steps":16, "max_pixels":1677721});
        let o = options(&json!({"prompt":"a cat"}), &model).unwrap();
        assert_eq!((o.w, o.h, o.n, o.steps, o.format), (1024, 1024, 1, 16, Format::Png));
        let o = options(
            &json!({"prompt":"a cat", "size":"1536x1024", "quality":"low", "n":2, "seed":7, "output_format":"jpeg", "output_compression":80}),
            &model,
        )
        .unwrap();
        assert_eq!((o.w, o.h, o.n, o.steps, o.seed, o.format), (1536, 1024, 2, 4, 7, Format::Jpeg(80)));
        for (bad, param) in [
            (json!({}), "prompt"),
            (json!({"prompt":" "}), "prompt"),
            (json!({"prompt":"a cat", "size":"1000x1000"}), "size"),
            (json!({"prompt":"a cat", "size":"2048x2048"}), "size"),
            (json!({"prompt":"a cat", "size":"8208x64"}), "size"),
            (json!({"prompt":"a cat", "size":"big"}), "size"),
            (json!({"prompt":"a cat", "n":11}), "n"),
            (json!({"prompt":"a cat", "seed":-1}), "seed"),
            (json!({"prompt":"a cat", "quality":"best"}), "quality"),
            (json!({"prompt":"a cat", "partial_images":4}), "partial_images"),
            (json!({"prompt":"a cat", "background":"transparent"}), "background"),
        ] {
            assert_eq!(options(&bad, &model).unwrap_err().param.as_deref(), Some(param), "{bad}");
        }
        for (stream, progress) in [(true, true), (false, false)] {
            let o = options(&json!({"prompt":"a cat", "stream":stream, "progress":true}), &model).unwrap();
            assert_eq!(o.progress, progress);
        }
        let small = json!({"steps":16, "max_pixels":262144});
        assert_eq!(options(&json!({"prompt":"a cat"}), &small).unwrap().w, 512);
        let few = json!({"steps":4, "max_pixels":1677721});
        assert_eq!(options(&json!({"prompt":"a cat", "quality":"low"}), &few).unwrap().steps, 3);
    }

    #[test]
    fn pictures_encode() {
        let rgb = [200u8, 120, 40].repeat(64 * 48);
        for format in [Format::Png, Format::Jpeg(90), Format::Webp] {
            let picture = image::load_from_memory(&format.encode(&rgb, 64, 48).unwrap()).unwrap().to_rgb8();
            assert_eq!(picture.dimensions(), (64, 48));
            assert!(picture.get_pixel(5, 5).0.iter().zip([200u8, 120, 40]).all(|(a, b)| a.abs_diff(b) < 4));
        }
    }
}

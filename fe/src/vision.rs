use anyhow::{Result, ensure};
use base64::Engine;
use image::RgbImage;
use serde_json::Value;

pub const IMAGE_PAD: u32 = 248056;
// DeepSeek's <｜deepseek_image｜>: an image's whole block of tokens ([start] rows and newlines [end])
pub const DEEPSEEK_IMAGE: u32 = 129264;
// Inkling's <|unused_200054|>, after <|content_image|>
pub const INKLING_IMAGE: u32 = 200054;
// GLM's <|image|>, between <|begin_of_image|> and <|end_of_image|>
pub const GLM_IMAGE: u32 = 154854;
// Mistral 5's [IMG]: an image's whole block ([IMG] x wt [IMG_BREAK]) x ht, the last break [IMG_END], as pads (the encoder's
// rows replace every one, the breaks' included)
pub const MISTRAL_IMAGE: u32 = 10;

// whose chat format (its replies' reasoning and tool calls) and image plan and pad token a model takes (from its chat
// template)
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Qwen,
    Qwen4, // Qwen's, its reasoning compact (<think>reasoning</think>answer) and its efforts low, high, xhigh and off
    DeepSeek,
    Inkling,
    Glm, // compact reasoning as Qwen4's, <arg_key> / <arg_value> tool calls, efforts low, high and max
    Mistral, // Mistral 5's special tokens: [THINK]reasoning[/THINK] the model opens, [TOOL_CALLS]name[ARGS]{..} calls;
             // efforts low, high and max
}

impl Kind {
    pub fn pad(self) -> u32 {
        match self {
            Kind::Qwen | Kind::Qwen4 => IMAGE_PAD,
            Kind::DeepSeek => DEEPSEEK_IMAGE,
            Kind::Inkling => INKLING_IMAGE,
            Kind::Glm => GLM_IMAGE,
            Kind::Mistral => MISTRAL_IMAGE,
        }
    }
}

// an image's tokens in the prompt from position on: nx x ny (DeepSeek: nx, ny 1), for a w x h RGB image
pub struct Picture {
    pub position: usize,
    pub nx: u32,
    pub ny: u32,
    pub w: u32,
    pub h: u32,
    pub rgb: Vec<u8>,
}

// DeepSeek V4.1's plan (its inference/image_processor.py, llama.cpp's deepseek41v): at least 544 x 544 pixels, sides
// rounded up to 14, shrunk until [start] (lw [image] [newline]) x lh [end] fits in maximum tokens (lw, lh: the 3 x 3
// patch merge's grid); the image resized to fit inside and centered on gray 127
fn deepseek_plan(image: &RgbImage, maximum: usize) -> Picture {
    const P: f64 = 14.;
    const R: f64 = 3.;
    let tokens = |bh: u32, bw: u32| {
        let (lh, lw) = (((bh / 14) as f64 / R).ceil() as u32, ((bw / 14) as f64 / R).ceil() as u32);
        lh * (lw + 1) + 2
    };
    let (mut w, mut h) = (image.width() as f64, image.height() as f64);
    let min_pixels = 295936.;
    if w * h < min_pixels {
        let ratio = (min_pixels / (w * h)).sqrt();
        w = (w * ratio).floor();
        h = (h * ratio).floor();
    }
    let (mut bw, mut bh) = (((w / P).ceil() * P) as u32, ((h / P).ceil() * P) as u32);
    let maximum = maximum as f64;
    if tokens(bh, bw) as f64 > maximum {
        let ratio = h / w;
        let max_w = ((maximum - 2.) / ratio + 0.25).sqrt() - 0.5;
        let max_h = max_w * ratio;
        let cell = P * R;
        if max_w < 1. {
            (bh, bw) = ((((maximum - 2.) / 2.).floor() * cell) as u32, cell as u32);
        } else if max_h < 1. {
            (bh, bw) = (cell as u32, ((maximum - 3.) * cell) as u32);
        } else {
            let beta = (max_w.floor() * cell / w).min(max_h.floor() * cell / h);
            (bh, bw) = (((h * beta / P).floor() * P) as u32, ((w * beta / P).floor() * P) as u32);
        }
    }
    // PIL's ImageOps.pad: the image contained (round half to even), pasted centered
    let (iw, ih) = (image.width() as f64, image.height() as f64);
    let (mut nw, mut nh) = (bw, bh);
    if iw / ih > bw as f64 / bh as f64 {
        nh = (ih / iw * bw as f64).round_ties_even() as u32;
    } else if iw / ih < bw as f64 / bh as f64 {
        nw = (iw / ih * bh as f64).round_ties_even() as u32;
    }
    let inner = resize(image, nw.max(1), nh.max(1));
    let (ox, oy) = (((bw - nw.max(1)) as f64 * 0.5).round_ties_even() as usize, ((bh - nh.max(1)) as f64 * 0.5).round_ties_even() as usize);
    let mut rgb = vec![127u8; bw as usize * bh as usize * 3];
    for y in 0..nh.max(1) as usize {
        let row = &inner[y * nw.max(1) as usize * 3..(y + 1) * nw.max(1) as usize * 3];
        let at = ((y + oy) * bw as usize + ox) * 3;
        rgb[at..at + row.len()].copy_from_slice(row);
    }
    Picture {
        position: 0,
        nx: tokens(bh, bw),
        ny: 1,
        w: bw,
        h: bh,
        rgb,
    }
}

// Inkling 2's plan (llama.cpp's inkling2v): the image as it is, (w / 40) x (h / 40) tokens rounded up (the encoder pads
// it right and bottom); one of more tokens than maximum is first resized to sides of multiples of 40 that fit (as
// llama.cpp's calc_size_preserved_ratio)
fn inkling_plan(image: &RgbImage, maximum: usize) -> Picture {
    let (w, h) = image.dimensions();
    let tokens = |w: u32, h: u32| w.div_ceil(40) as usize * h.div_ceil(40) as usize;
    let (mut nw, mut nh) = (w, h);
    if tokens(w, h) > maximum {
        let side = |v: f64| (v / 40.).round().max(1.) as u32 * 40;
        (nw, nh) = (side(w as f64), side(h as f64));
        if tokens(nw, nh) > maximum {
            let beta = (w as f64 * h as f64 / (maximum as f64 * 1600.)).sqrt();
            let side = |v: f64| (v / beta / 40.).floor().max(1.) as u32 * 40;
            (nw, nh) = (side(w as f64), side(h as f64));
        }
        // (a very long image's short side of 40 can still make too many)
        nh = nh.min(maximum as u32 * 40);
        nw = nw.min((maximum / (nh / 40) as usize) as u32 * 40);
    }
    Picture {
        position: 0,
        nx: nw.div_ceil(40),
        ny: nh.div_ceil(40),
        w: nw,
        h: nh,
        rgb: if (nw, nh) == (w, h) { image.as_raw().clone() } else { resize(image, nw, nh) },
    }
}

// GLM 5.3's plan (llama.cpp's glm5v): a canvas of the image's sides rounded up to 28 (14-pixel patches, 2 x 2 merge),
// (w / 28) x (h / 28) tokens, kept within 16 to maximum tokens (and the model's 8000): below, its sides scaled up;
// past it, the canvas of the largest image height (the width in proportion) that fits. The image, scaled to fit the
// canvas (never up but to reach the minimum), at its top left on black
fn glm_plan(image: &RgbImage, maximum: usize) -> Picture {
    const F: i64 = 28;
    let align = |v: i64| (v + F - 1) / F * F;
    let (w, h) = (image.width() as i64, image.height() as i64);
    let max_px = maximum.min(8000) as i64 * F * F;
    let min_px = (16 * F * F).min(max_px);
    let (mut cw, mut ch) = (align(w), align(h));
    if cw * ch < min_px {
        let scale = (min_px as f64 / (w * h) as f64).sqrt();
        ch = align(((h as f64 * scale).ceil() as i64).max(1));
        cw = align(((w as f64 * scale).ceil() as i64).max(1));
    }
    if cw * ch > max_px {
        let (mut lo, mut hi) = (1, h);
        (cw, ch) = (F, F);
        while lo <= hi {
            let mid = (lo + hi) / 2;
            let (aw, ah) = (align((w * mid / h).max(1)), align(mid));
            if aw * ah <= max_px {
                (cw, ch) = (aw, ah);
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
    }
    let mut scale = (ch as f64 / h as f64).min(cw as f64 / w as f64);
    if w * h >= min_px {
        scale = scale.min(1.);
    }
    let nw = ((w as f64 * scale).floor() as i64).min(cw).max(1) as u32;
    let nh = ((h as f64 * scale).floor() as i64).min(ch).max(1) as u32;
    let (cw, ch) = (cw as usize, ch as usize);
    let mut rgb = vec![0u8; cw * ch * 3];
    for (y, row) in resize(image, nw, nh).chunks(nw as usize * 3).enumerate() {
        rgb[y * cw * 3..][..row.len()].copy_from_slice(row);
    }
    Picture {
        position: 0,
        nx: cw as u32 / 28,
        ny: ch as u32 / 28,
        w: cw as u32,
        h: ch as u32,
        rgb,
    }
}

// Mistral 5's plan (mistral-common's, the model's spec A3.1): sides scaled together to 1540 at most (rounded half to
// even), wt x ht tokens of 28 pixels (14-pixel patches, 2 x 2 merge) rounded up, the image resized to wt * 28 x ht * 28;
// past maximum tokens, the cap lowered until they fit. Its block in the prompt, a row of wt [IMG] and a break per token
// row, is nx = (wt + 1) ht pads (ny 1): the encoder writes the breaks' rows too
fn mistral_plan(image: &RgbImage, maximum: usize) -> Picture {
    let (w, h) = (image.width() as f64, image.height() as f64);
    let grid = |side: f64| {
        let ratio = (w / side).max(h / side);
        let (w, h) = if ratio > 1. {
            ((w / ratio).round_ties_even().max(1.), (h / ratio).round_ties_even().max(1.))
        } else {
            (w, h)
        };
        ((w / 28.).ceil() as u32, (h / 28.).ceil() as u32)
    };
    let mut side = w.max(h).min(1540.);
    let (mut wt, mut ht) = grid(side);
    while wt as usize * ht as usize > maximum {
        side -= 1.;
        (wt, ht) = grid(side);
    }
    Picture {
        position: 0,
        nx: (wt + 1) * ht,
        ny: 1,
        w: wt * 28,
        h: ht * 28,
        rgb: resize(image, wt * 28, ht * 28),
    }
}

// a transparent image over white (Pillow's blend, as mistral-common and vLLM convert one)
fn over_white(image: &image::RgbaImage) -> RgbImage {
    RgbImage::from_fn(image.width(), image.height(), |x, y| {
        let [r, g, b, a] = image.get_pixel(x, y).0.map(u32::from);
        image::Rgb([r, g, b].map(|c| {
            let v = 255 * (255 - a) + c * a + 128;
            ((v + (v >> 8)) >> 8) as u8
        }))
    })
}

// a chat's messages in the order Mistral's template writes their images: a run of tool results sorted (stably) by their
// calls' places among those of the assistant messages since the previous run, results without one last (mistral-common's
// order; the template's ties as it breaks them)
pub fn mistral_order(messages: &mut [&Value]) {
    let (mut calls, mut i) = (Vec::new(), 0);
    while i < messages.len() {
        if messages[i]["role"] != "tool" {
            for call in messages[i]["tool_calls"].as_array().filter(|_| messages[i]["role"] == "assistant").into_iter().flatten() {
                calls.push(call["id"].as_str().unwrap_or("null"));
            }
            i += 1;
            continue;
        }
        let end = messages[i..].iter().position(|m| m["role"] != "tool").map_or(messages.len(), |n| i + n);
        let run = messages[i..end].to_vec();
        let key = |m: &Value| {
            let id = m["tool_call_id"].as_str().filter(|s| !s.is_empty()).unwrap_or("null");
            let call = calls.iter().rposition(|c| *c == id).unwrap_or(usize::MAX);
            (call, run.iter().rposition(|r| r["tool_call_id"] == m["tool_call_id"]))
        };
        messages[i..end].sort_by_key(|m| key(m));
        calls.clear();
        i = end;
    }
}

pub async fn prepare(part: &Value, maximum: usize, kind: Kind) -> Result<Picture> {
    let url = part
        .get("image_url")
        .or_else(|| part.get("image"))
        .unwrap_or(&Value::Null);
    let url = url
        .as_str()
        .or_else(|| url["url"].as_str())
        .ok_or_else(|| anyhow::anyhow!("Missing image URL"))?;
    let data = if url.starts_with("data:") {
        base64::engine::general_purpose::STANDARD.decode(
            url.split_once(',')
                .ok_or_else(|| anyhow::anyhow!("Invalid image data URL"))?
                .1,
        )?
    } else if url.starts_with("http://") || url.starts_with("https://") {
        reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(30))
            .build()?
            .get(url)
            .send()
            .await?
            .error_for_status()?
            .bytes()
            .await?
            .to_vec()
    } else {
        tokio::fs::read(url.trim_start_matches("file://")).await?
    };
    tokio::task::spawn_blocking(move || {
        let image = image::load_from_memory(&data)?;
        let image = if kind == Kind::Mistral && image.color().has_alpha() {
            over_white(&image.to_rgba8())
        } else {
            image.to_rgb8()
        };
        let (w, h) = image.dimensions();
        ensure!(
            w > 0 && h > 0 && maximum >= 8,
            "Invalid image dimensions or token limit"
        );
        match kind {
            Kind::DeepSeek => return Ok(deepseek_plan(&image, maximum)),
            Kind::Inkling => return Ok(inkling_plan(&image, maximum)),
            Kind::Glm => return Ok(glm_plan(&image, maximum)),
            Kind::Mistral => return Ok(mistral_plan(&image, maximum)),
            Kind::Qwen | Kind::Qwen4 => {}
        }
        let (w, h) = (w as f64, h as f64);
        let (mut wb, mut hb) = (
            ((w / 32. + 0.5).floor() as u32).max(1) * 32,
            ((h / 32. + 0.5).floor() as u32).max(1) * 32,
        );
        if wb as u64 * hb as u64 > maximum as u64 * 1024 {
            let scale = (w * h / (maximum as f64 * 1024.)).sqrt();
            wb = ((w / scale / 32.).floor() as u32).max(1) * 32;
            hb = ((h / scale / 32.).floor() as u32).max(1) * 32;
        } else if wb * hb < 8 * 1024 {
            let scale = (8. * 1024. / (w * h)).sqrt();
            wb = (w * scale / 32.).ceil() as u32 * 32;
            hb = (h * scale / 32.).ceil() as u32 * 32;
        }
        Ok(Picture {
            position: 0,
            nx: wb / 32,
            ny: hb / 32,
            w: wb,
            h: hb,
            rgb: resize(&image, wb, hb),
        })
    })
    .await?
}

fn cubic(mut x: f64) -> f64 {
    x = x.abs();
    if x < 1. {
        ((1.5 * x - 2.5) * x) * x + 1.
    } else if x < 2. {
        ((-0.5 * x + 2.5) * x - 4.) * x + 2.
    } else {
        0.
    }
}

fn coefficients(input: u32, output: u32) -> Vec<(usize, Vec<i32>)> {
    let scale = input as f64 / output as f64;
    let filter = scale.max(1.);
    (0..output)
        .map(|x| {
            let center = (x as f64 + 0.5) * scale;
            let start = ((center - 2. * filter + 0.5) as i64).max(0) as usize;
            let end = ((center + 2. * filter + 0.5) as u32).min(input) as usize;
            let weights: Vec<_> = (start..end)
                .map(|i| cubic((i as f64 - center + 0.5) / filter))
                .collect();
            let sum: f64 = weights.iter().sum();
            (
                start,
                weights
                    .iter()
                    .map(|v| (v / sum * (1 << 22) as f64).round() as i32)
                    .collect(),
            )
        })
        .collect()
}

// Pillow's RGB bicubic path rounds to 8 bits after each separable pass, with 22-bit coefficients.
pub fn resize(image: &RgbImage, width: u32, height: u32) -> Vec<u8> {
    let mut pixels = image.as_raw().clone();
    if width != image.width() {
        let weights = coefficients(image.width(), width);
        let mut horizontal = vec![0; width as usize * image.height() as usize * 3];
        for y in 0..image.height() as usize {
            for (x, (start, weights)) in weights.iter().enumerate() {
                for c in 0..3 {
                    let sum = weights
                        .iter()
                        .enumerate()
                        .fold(1 << 21, |sum, (i, weight)| {
                            sum + pixels[(y * image.width() as usize + start + i) * 3 + c] as i32
                                * weight
                        });
                    horizontal[(y * width as usize + x) * 3 + c] = (sum >> 22).clamp(0, 255) as u8;
                }
            }
        }
        pixels = horizontal;
    }
    if height != image.height() {
        let mut vertical = vec![0; width as usize * height as usize * 3];
        for (y, (start, weights)) in coefficients(image.height(), height).iter().enumerate() {
            for x in 0..width as usize * 3 {
                let sum = weights
                    .iter()
                    .enumerate()
                    .fold(1 << 21, |sum, (i, weight)| {
                        sum + pixels[(start + i) * width as usize * 3 + x] as i32 * weight
                    });
                vertical[y * width as usize * 3 + x] = (sum >> 22).clamp(0, 255) as u8;
            }
        }
        pixels = vertical;
    }
    pixels
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inkling_plans() {
        let plan = |w, h, maximum| {
            let p = inkling_plan(&RgbImage::new(w, h), maximum);
            assert_eq!(p.rgb.len(), (p.w * p.h * 3) as usize);
            (p.nx, p.ny, p.w, p.h)
        };
        assert_eq!(plan(640, 488, 1024), (16, 13, 640, 488)); // as it is: the encoder pads it
        assert_eq!(plan(1, 1, 8), (1, 1, 1, 1));
        assert_eq!(plan(2000, 1000, 1024), (45, 22, 1800, 880));
        assert_eq!(plan(100000, 10, 8), (8, 1, 320, 40));
    }

    // llama.cpp's glm5v sizes: tokens, canvas, and the image inside it (its top left; the rest black)
    #[test]
    fn glm_plans() {
        let plan = |w, h, maximum| {
            let p = glm_plan(&RgbImage::from_pixel(w, h, image::Rgb([255, 255, 255])), maximum);
            assert_eq!(p.rgb.len(), (p.w * p.h * 3) as usize);
            let white = |x: u32, y: u32| p.rgb[((y * p.w + x) * 3) as usize] == 255;
            let iw = (0..p.w).take_while(|&x| white(x, 0)).count() as u32;
            let ih = (0..p.h).take_while(|&y| white(0, y)).count() as u32;
            assert!((0..p.w).all(|x| white(x, ih - 1) == (x < iw)) && (0..p.h).all(|y| white(iw - 1, y) == (y < ih)));
            (p.nx, p.ny, p.w, p.h, iw, ih)
        };
        assert_eq!(plan(640, 480, 1024), (23, 18, 644, 504, 640, 480)); // as it is, padded
        assert_eq!(plan(448, 448, 1024), (16, 16, 448, 448, 448, 448));
        assert_eq!(plan(30, 20, 1024), (5, 4, 140, 112, 140, 93)); // up to 16 tokens
        assert_eq!(plan(50, 40, 1024), (5, 4, 140, 112, 140, 112));
        assert_eq!(plan(4000, 3000, 1024), (36, 27, 1008, 756, 1008, 756));
        assert_eq!(plan(1920, 1080, 1024), (42, 24, 1176, 672, 1176, 661));
        assert_eq!(plan(1920, 1080, 16384), (69, 39, 1932, 1092, 1920, 1080)); // the model's 8000 at most
        assert_eq!(plan(100, 3000, 64), (2, 32, 56, 896, 29, 896));
        assert_eq!(plan(1, 1, 8), (1, 1, 28, 28, 28, 28));
        assert_eq!(plan(100000, 10, 8), (1, 1, 28, 28, 27, 1));
    }

    // the Mistral 5 spec's grids (A3.1, mistral-common's resize targets): pads (wt + 1) ht, the resized size; then
    // fewer tokens than the image wants
    #[test]
    fn mistral_plans() {
        let plan = |w, h, maximum| {
            let p = mistral_plan(&RgbImage::new(w, h), maximum);
            assert_eq!(p.rgb.len(), (p.w * p.h * 3) as usize);
            assert!(p.w % 28 == 0 && p.h % 28 == 0 && (p.w / 28 * (p.h / 28)) as usize <= maximum && p.ny == 1);
            assert_eq!(p.nx, (p.w / 28 + 1) * (p.h / 28));
            (p.nx, p.w, p.h)
        };
        for (w, h, nx, rw, rh) in [(4, 4, 2, 28, 28), (100, 60, 15, 112, 84), (1000, 700, 925, 1008, 700),
                                   (1920, 1080, 1736, 1540, 868), (1080, 1920, 1760, 868, 1540), (4000, 3000, 2352, 1540, 1176),
                                   (2048, 1366, 2072, 1540, 1036), (3850, 70, 56, 1540, 28), (4000, 20, 56, 1540, 28),
                                   (1540, 1540, 3080, 1540, 1540), (1541, 1541, 3080, 1540, 1540)] {
            assert_eq!(plan(w, h, 3025), (nx, rw, rh), "{w}x{h}");
        }
        assert_eq!(plan(1920, 1080, 1024), (43 * 24, 1176, 672));
        assert_eq!(plan(100000, 10, 8), (9, 224, 28));
        // a transparent pixel over white, an opaque one as it is
        let rgba = image::RgbaImage::from_fn(2, 1, |x, _| image::Rgba([0, 100, 200, if x == 0 { 0 } else { 255 }]));
        assert_eq!(over_white(&rgba).into_raw(), [255, 255, 255, 0, 100, 200]);
    }

    // Mistral's template's tool results in their calls' order, results without a pending call last
    #[test]
    fn mistral_tool_order() {
        let messages = serde_json::json!([
            {"role":"user","content":"u"},
            {"role":"assistant","content":"","tool_calls":[{"id":"a"},{"id":"b"}]},
            {"role":"tool","tool_call_id":"x","content":"3"},
            {"role":"tool","tool_call_id":"b","content":"2"},
            {"role":"tool","tool_call_id":"a","content":"1"},
            {"role":"user","content":"v"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c"}]},
            {"role":"tool","tool_call_id":"a","content":"5"},
            {"role":"tool","tool_call_id":"c","content":"4"},
        ]);
        let mut order = messages.as_array().unwrap().iter().collect::<Vec<_>>();
        mistral_order(&mut order);
        let text = order.iter().map(|m| m["content"].as_str().unwrap()).collect::<String>();
        assert_eq!(text, "u123v45");
    }
}

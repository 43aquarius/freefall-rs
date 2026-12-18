//! Overlay renderer, RGBA/JPEG compositing, PNG/JPEG encoding, and direct
//! `freefall_lines::draw` command adapter.

use std::io::Cursor;

use freefall_lines::commands::{Command, Parsed, parse_line};
use freefall_lines::draw::{base_verb, is_any_draw_verb, to_frame};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::PngEncoder;
use image::{ImageEncoder, ImageFormat, RgbImage, Rgba, RgbaImage};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::color::{Color, ThemePalette, blend_over};
use crate::primitives::{
    FONT_LINE_STEP_Y, draw_arrow, draw_glow_halo, draw_polyline, draw_rect_halo, draw_text, draw_thick_line,
    draw_underline, draw_virtual_cursor, fill_circle, fill_rounded_rect, measure_text, stroke_circle, stroke_ellipse,
    stroke_rounded_rect, wrap_text,
};
use crate::scene::{Annotation, AnnotationKind, OverlayScene, Rect, TimingConfig};

/// Errors returned by overlay command conversion or image encoding/decoding.
#[derive(Debug, Error)]
pub enum OverlayError {
    #[error("unsupported draw command verb: {0}")]
    UnsupportedCommand(String),
    #[error("invalid draw command: {0}")]
    InvalidCommand(String),
    #[error("image codec error: {0}")]
    Image(#[from] image::ImageError),
}

/// High-level scene mutation derived from a `freefall_lines::Command`.
#[derive(Debug, Clone, PartialEq)]
pub enum DrawAction {
    Add(Annotation),
    Clear,
    EraseById(String),
    EraseRect(Rect),
}

fn arg_f32(args: &Map<String, Value>, key: &str) -> Option<f32> {
    args.get(key).and_then(Value::as_f64).map(|v| v as f32)
}

fn arg_str<'a>(args: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

fn arg_bool(args: &Map<String, Value>, key: &str) -> bool {
    args.get(key).and_then(Value::as_bool).unwrap_or(false)
}

/// Extract `(x, y, w, h)` from an `el_*` command's embedded `element` object if present.
fn extract_element_rect(args: &Map<String, Value>) -> Option<(f32, f32, f32, f32)> {
    let el = args.get("element")?.as_object()?;
    if let (Some(x), Some(y), Some(w), Some(h)) = (
        arg_f32(el, "x"),
        arg_f32(el, "y"),
        arg_f32(el, "w").or_else(|| arg_f32(el, "width")),
        arg_f32(el, "h").or_else(|| arg_f32(el, "height")),
    ) {
        return Some((x, y, w, h));
    }
    if let Some(bbox) = el.get("bbox").and_then(Value::as_array)
        && bbox.len() == 4
    {
        let x = bbox[0].as_f64()? as f32;
        let y = bbox[1].as_f64()? as f32;
        let w = bbox[2].as_f64()? as f32;
        let h = bbox[3].as_f64()? as f32;
        return Some((x, y, w, h));
    }
    None
}

/// Convert a parsed `freefall_lines::Command` (already in frame pixels) into a `DrawAction`.
pub fn command_to_draw_action(
    cmd: &Command,
    scene_width: u32,
    scene_height: u32,
    palette: &ThemePalette,
    timing: TimingConfig,
    now_ms: u64,
) -> Result<DrawAction, OverlayError> {
    if !is_any_draw_verb(&cmd.verb) {
        return Err(OverlayError::UnsupportedCommand(cmd.verb.clone()));
    }
    let verb = base_verb(&cmd.verb);
    let args = &cmd.args;

    if verb == "clear" {
        return Ok(DrawAction::Clear);
    }

    if verb == "erase" {
        if let Some(id) = arg_str(args, "id") {
            return Ok(DrawAction::EraseById(id.to_string()));
        }
        let x = arg_f32(args, "x").ok_or_else(|| OverlayError::InvalidCommand("erase missing x".into()))?;
        let y = arg_f32(args, "y").ok_or_else(|| OverlayError::InvalidCommand("erase missing y".into()))?;
        let w = arg_f32(args, "w").ok_or_else(|| OverlayError::InvalidCommand("erase missing w".into()))?;
        let h = arg_f32(args, "h").ok_or_else(|| OverlayError::InvalidCommand("erase missing h".into()))?;
        return Ok(DrawAction::EraseRect(Rect::new(
            x.floor() as i32,
            y.floor() as i32,
            w.ceil().max(1.0) as u32,
            h.ceil().max(1.0) as u32,
        )));
    }

    let resolved_color = arg_str(args, "color").and_then(|c| palette.resolve_color(c));
    let id = arg_str(args, "id").map(str::to_string);
    let keep = arg_bool(args, "keep");
    let label = arg_str(args, "label").map(str::to_string);
    let text = arg_str(args, "text").map(str::to_string);
    let explicit_width = arg_f32(args, "width");
    let el_rect = extract_element_rect(args);

    let (kind, default_width) = match verb {
        "box" => {
            let (x, y, w, h) = if let Some(r) = el_rect {
                r
            } else {
                (
                    arg_f32(args, "x").ok_or_else(|| OverlayError::InvalidCommand("box missing x".into()))?,
                    arg_f32(args, "y").ok_or_else(|| OverlayError::InvalidCommand("box missing y".into()))?,
                    arg_f32(args, "w").ok_or_else(|| OverlayError::InvalidCommand("box missing w".into()))?,
                    arg_f32(args, "h").ok_or_else(|| OverlayError::InvalidCommand("box missing h".into()))?,
                )
            };
            (
                AnnotationKind::Box {
                    x,
                    y,
                    w,
                    h,
                    radius: 8.0,
                    label,
                },
                3.5,
            )
        }
        "highlight" => {
            let (x, y, w, h) = if let Some(r) = el_rect {
                r
            } else {
                (
                    arg_f32(args, "x").ok_or_else(|| OverlayError::InvalidCommand("highlight missing x".into()))?,
                    arg_f32(args, "y").ok_or_else(|| OverlayError::InvalidCommand("highlight missing y".into()))?,
                    arg_f32(args, "w").ok_or_else(|| OverlayError::InvalidCommand("highlight missing w".into()))?,
                    arg_f32(args, "h").ok_or_else(|| OverlayError::InvalidCommand("highlight missing h".into()))?,
                )
            };
            (AnnotationKind::Highlight { x, y, w, h, label }, 2.5)
        }
        "circle" => {
            let (x, y, r) = if let Some((ex, ey, ew, eh)) = el_rect {
                (ex + ew * 0.5, ey + eh * 0.5, (ew.max(eh) * 0.5).max(8.0))
            } else {
                (
                    arg_f32(args, "x").ok_or_else(|| OverlayError::InvalidCommand("circle missing x".into()))?,
                    arg_f32(args, "y").ok_or_else(|| OverlayError::InvalidCommand("circle missing y".into()))?,
                    arg_f32(args, "r").ok_or_else(|| OverlayError::InvalidCommand("circle missing r".into()))?,
                )
            };
            (AnnotationKind::Circle { x, y, r, label }, 3.5)
        }
        "ellipse" => {
            let (x, y, w, h) = if let Some(r) = el_rect {
                r
            } else {
                (
                    arg_f32(args, "x").ok_or_else(|| OverlayError::InvalidCommand("ellipse missing x".into()))?,
                    arg_f32(args, "y").ok_or_else(|| OverlayError::InvalidCommand("ellipse missing y".into()))?,
                    arg_f32(args, "w").ok_or_else(|| OverlayError::InvalidCommand("ellipse missing w".into()))?,
                    arg_f32(args, "h").ok_or_else(|| OverlayError::InvalidCommand("ellipse missing h".into()))?,
                )
            };
            (AnnotationKind::Ellipse { x, y, w, h, label }, 3.5)
        }
        "line" => {
            let x1 = arg_f32(args, "x1").ok_or_else(|| OverlayError::InvalidCommand("line missing x1".into()))?;
            let y1 = arg_f32(args, "y1").ok_or_else(|| OverlayError::InvalidCommand("line missing y1".into()))?;
            let x2 = arg_f32(args, "x2").ok_or_else(|| OverlayError::InvalidCommand("line missing x2".into()))?;
            let y2 = arg_f32(args, "y2").ok_or_else(|| OverlayError::InvalidCommand("line missing y2".into()))?;
            (AnnotationKind::Line { x1, y1, x2, y2 }, 3.0)
        }
        "arrow" => {
            let (x1, y1, x2, y2) = if let Some((ex, ey, ew, eh)) = el_rect {
                let tx = ex + ew * 0.5;
                let ty = ey + eh * 0.5;
                let sx = (tx - 64.0).max(12.0);
                let sy = (ty - 48.0).max(12.0);
                (sx, sy, tx, ty)
            } else {
                (
                    arg_f32(args, "x1").ok_or_else(|| OverlayError::InvalidCommand("arrow missing x1".into()))?,
                    arg_f32(args, "y1").ok_or_else(|| OverlayError::InvalidCommand("arrow missing y1".into()))?,
                    arg_f32(args, "x2").ok_or_else(|| OverlayError::InvalidCommand("arrow missing x2".into()))?,
                    arg_f32(args, "y2").ok_or_else(|| OverlayError::InvalidCommand("arrow missing y2".into()))?,
                )
            };
            let straight = arg_bool(args, "straight");
            (
                AnnotationKind::Arrow {
                    x1,
                    y1,
                    x2,
                    y2,
                    label,
                    straight,
                },
                4.0,
            )
        }
        "stroke" => {
            let pts_val = args
                .get("pts")
                .and_then(Value::as_array)
                .ok_or_else(|| OverlayError::InvalidCommand("stroke missing pts".into()))?;
            let mut points = Vec::with_capacity(pts_val.len());
            for p in pts_val {
                let pair = p
                    .as_array()
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| OverlayError::InvalidCommand("invalid stroke point".into()))?;
                let px = pair[0].as_f64().unwrap_or(0.0) as f32;
                let py = pair[1].as_f64().unwrap_or(0.0) as f32;
                points.push((px, py));
            }
            (
                AnnotationKind::Stroke {
                    points,
                    translucent: false,
                },
                4.0,
            )
        }
        "pen" | "marker" => {
            let mut cx = arg_f32(args, "x").ok_or_else(|| OverlayError::InvalidCommand(format!("{verb} missing x")))?;
            let mut cy = arg_f32(args, "y").ok_or_else(|| OverlayError::InvalidCommand(format!("{verb} missing y")))?;
            let moves = args
                .get("moves")
                .and_then(Value::as_array)
                .ok_or_else(|| OverlayError::InvalidCommand(format!("{verb} missing moves")))?;
            let mut points = Vec::with_capacity(moves.len() + 1);
            points.push((cx, cy));
            for m in moves {
                let pair = m
                    .as_array()
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| OverlayError::InvalidCommand(format!("invalid {verb} move")))?;
                cx += pair[0].as_f64().unwrap_or(0.0) as f32;
                cy += pair[1].as_f64().unwrap_or(0.0) as f32;
                points.push((cx, cy));
            }
            let is_marker = verb == "marker";
            (
                AnnotationKind::Stroke {
                    points,
                    translucent: is_marker,
                },
                if is_marker { 14.0 } else { 3.5 },
            )
        }
        "step" => {
            let n = args
                .get("n")
                .and_then(Value::as_u64)
                .ok_or_else(|| OverlayError::InvalidCommand("step missing n".into()))? as u32;
            let (x, y) = if let Some((ex, ey, _, _)) = el_rect {
                (ex, ey)
            } else {
                (
                    arg_f32(args, "x").ok_or_else(|| OverlayError::InvalidCommand("step missing x".into()))?,
                    arg_f32(args, "y").ok_or_else(|| OverlayError::InvalidCommand("step missing y".into()))?,
                )
            };
            (AnnotationKind::Step { n, x, y, label }, 2.5)
        }
        "label" | "text" => {
            let body = text.ok_or_else(|| OverlayError::InvalidCommand(format!("{verb} missing text")))?;
            let (x, y) = if let Some((ex, ey, _, _)) = el_rect {
                (ex, (ey - 28.0).max(4.0))
            } else {
                (
                    arg_f32(args, "x").ok_or_else(|| OverlayError::InvalidCommand(format!("{verb} missing x")))?,
                    arg_f32(args, "y").ok_or_else(|| OverlayError::InvalidCommand(format!("{verb} missing y")))?,
                )
            };
            (AnnotationKind::Label { x, y, text: body }, 2.0)
        }
        "card" | "answer" => {
            let body = text.ok_or_else(|| OverlayError::InvalidCommand(format!("{verb} missing text")))?;
            let (x, y) = if let Some((ex, ey, ew, _)) = el_rect {
                (ex + ew + 12.0, ey)
            } else if let (Some(x), Some(y)) = (arg_f32(args, "x"), arg_f32(args, "y")) {
                (x, y)
            } else {
                // Default anchored below the top-center companion pill
                let cx = ((scene_width as f32) * 0.5 - 150.0).max(16.0);
                let cy = (68.0_f32).min((scene_height as f32 - 60.0).max(16.0));
                (cx, cy)
            };
            (
                AnnotationKind::Card {
                    x,
                    y,
                    text: body,
                    title: if verb == "answer" {
                        Some("Answer".into())
                    } else {
                        None
                    },
                    interactive: verb == "answer",
                },
                2.0,
            )
        }
        other => return Err(OverlayError::UnsupportedCommand(other.to_string())),
    };

    let mut ann = Annotation::new(kind, now_ms)
        .with_stroke_width(explicit_width.unwrap_or(default_width))
        .with_timing(timing)
        .with_keep(keep);
    if let Some(id) = id {
        ann = ann.with_id(id);
    }
    if let Some(c) = resolved_color {
        ann = ann.with_color(c);
    }
    Ok(DrawAction::Add(ann))
}

/// Apply a `freefall_lines::Command` (already in frame pixel coordinates) to an `OverlayScene`.
pub fn apply_command(scene: &mut OverlayScene, cmd: &Command, now_ms: u64) -> Result<(), OverlayError> {
    let palette = scene.palette();
    let action = command_to_draw_action(cmd, scene.width, scene.height, &palette, scene.default_timing, now_ms)?;
    match action {
        DrawAction::Add(ann) => scene.add(ann),
        DrawAction::Clear => scene.clear(),
        DrawAction::EraseById(id) => {
            scene.erase_by_id(&id);
        }
        DrawAction::EraseRect(rect) => {
            scene.erase_in_rect(rect);
        }
    }
    Ok(())
}

/// Parse a raw `freefall-lines` draw command line on the 0..1000 grid, convert to
/// `scene`'s pixel dimensions via `freefall_lines::draw::to_frame`, and apply it to `scene`.
pub fn apply_draw_line(scene: &mut OverlayScene, line: &str, now_ms: u64) -> Result<(), OverlayError> {
    let parsed = parse_line(line, Some(1000), Some(1000), 0, None, false)
        .ok_or_else(|| OverlayError::InvalidCommand(format!("not a command line: {line}")))?;
    let cmd = match parsed {
        Parsed::Command(c) => c,
        Parsed::Rejected(r) => return Err(OverlayError::InvalidCommand(r.reason)),
    };
    let framed = to_frame(cmd, i64::from(scene.width), i64::from(scene.height));
    match framed {
        Parsed::Command(px_cmd) => apply_command(scene, &px_cmd, now_ms),
        Parsed::Rejected(r) => Err(OverlayError::InvalidCommand(r.reason)),
    }
}

/// Pure-Rust renderer turning an `OverlayScene` into transparent RGBA frames
/// or composited PNG/JPEG screenshots.
#[derive(Debug, Clone, Copy, Default)]
pub struct OverlayRenderer;

impl OverlayRenderer {
    pub const fn new() -> Self {
        Self
    }

    /// Render the `scene` at timestamp `now_ms` onto a fresh transparent `RgbaImage`.
    pub fn render_rgba(&self, scene: &OverlayScene, now_ms: u64) -> RgbaImage {
        let mut img = RgbaImage::from_pixel(scene.width, scene.height, Rgba([0, 0, 0, 0]));
        let palette = scene.palette();

        for ann in &scene.annotations {
            let opacity = ann.opacity_at(now_ms);
            if opacity <= 0.002 {
                continue;
            }
            self.render_annotation(&mut img, ann, opacity, &palette);
        }

        if let Some(cursor) = &scene.cursor
            && cursor.visible
        {
            draw_virtual_cursor(
                &mut img,
                cursor.x,
                cursor.y,
                cursor.clicking,
                palette.cursor_fill,
                palette.cursor_stroke,
            );
            if let Some(ref label) = cursor.label
                && !label.is_empty()
            {
                self.render_label_badge(&mut img, cursor.x + 16.0, cursor.y + 18.0, label, 1.0, &palette);
            }
        }

        if scene.pill.visible {
            self.render_companion_pill(&mut img, scene, &palette);
        }

        img
    }

    /// Composite the `scene` at `now_ms` over an existing `RgbaImage` screenshot.
    pub fn composite_over_rgba(&self, base: &RgbaImage, scene: &OverlayScene, now_ms: u64) -> RgbaImage {
        let overlay = self.render_rgba(scene, now_ms);
        let mut out = base.clone();
        let copy_w = out.width().min(overlay.width());
        let copy_h = out.height().min(overlay.height());

        for y in 0..copy_h {
            for x in 0..copy_w {
                let src = Color::from_pixel(*overlay.get_pixel(x, y));
                if src.a == 0 {
                    continue;
                }
                let dst = out.get_pixel(x, y).0;
                out.put_pixel(x, y, Rgba(blend_over(dst, src)));
            }
        }
        out
    }

    /// Decode a JPEG screenshot, composite the overlay at `now_ms`, and re-encode as JPEG.
    pub fn composite_over_jpeg(
        &self,
        jpeg_bytes: &[u8],
        scene: &OverlayScene,
        now_ms: u64,
        quality: u8,
    ) -> Result<Vec<u8>, OverlayError> {
        let base = image::load_from_memory_with_format(jpeg_bytes, ImageFormat::Jpeg)?.to_rgba8();
        let composited = self.composite_over_rgba(&base, scene, now_ms);
        self.encode_jpeg(&composited, quality)
    }

    /// Encode an `RgbaImage` as lossless PNG bytes.
    pub fn encode_png(&self, img: &RgbaImage) -> Result<Vec<u8>, OverlayError> {
        let mut buf = Vec::new();
        let encoder = PngEncoder::new(&mut buf);
        encoder.write_image(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgba8)?;
        Ok(buf)
    }

    /// Encode an `RgbaImage` as JPEG bytes (`quality` in `1..=100`), compositing transparent
    /// areas over solid dark slate so JPEG output has no undefined alpha artifacts.
    pub fn encode_jpeg(&self, img: &RgbaImage, quality: u8) -> Result<Vec<u8>, OverlayError> {
        let mut rgb = RgbImage::new(img.width(), img.height());
        let bg = [15u8, 23, 42, 255];
        for (x, y, px) in img.enumerate_pixels() {
            let blended = blend_over(bg, Color::from_pixel(*px));
            rgb.put_pixel(x, y, image::Rgb([blended[0], blended[1], blended[2]]));
        }
        let mut buf = Vec::new();
        let mut cursor = Cursor::new(&mut buf);
        let encoder = JpegEncoder::new_with_quality(&mut cursor, quality.clamp(1, 100));
        encoder.write_image(rgb.as_raw(), rgb.width(), rgb.height(), image::ExtendedColorType::Rgb8)?;
        Ok(buf)
    }

    fn render_annotation(&self, img: &mut RgbaImage, ann: &Annotation, opacity: f32, palette: &ThemePalette) {
        let base_color = ann.color.unwrap_or(match &ann.kind {
            AnnotationKind::Highlight { .. } | AnnotationKind::Halo { .. } => palette.accent_yellow,
            AnnotationKind::Underline { .. } | AnnotationKind::Box { .. } => palette.accent_amber,
            AnnotationKind::Circle { .. } | AnnotationKind::Ellipse { .. } => palette.crimson,
            AnnotationKind::Arrow { .. } | AnnotationKind::Step { .. } => palette.electric_blue,
            _ => palette.electric_blue,
        });
        let color = base_color.scale_alpha(opacity);

        match &ann.kind {
            AnnotationKind::Arrow {
                x1,
                y1,
                x2,
                y2,
                label,
                straight,
            } => {
                // Subtle drop-glow for legibility over bright or dark UI
                draw_arrow(
                    img,
                    *x1,
                    *y1,
                    *x2,
                    *y2,
                    ann.stroke_width + 2.0,
                    *straight,
                    Color::rgba(0, 0, 0, 70).scale_alpha(opacity),
                );
                draw_arrow(img, *x1, *y1, *x2, *y2, ann.stroke_width, *straight, color);
                if let Some(text) = label {
                    self.render_label_badge(img, *x1, (*y1 - 26.0).max(4.0), text, opacity, palette);
                }
            }
            AnnotationKind::Box {
                x,
                y,
                w,
                h,
                radius,
                label,
            } => {
                draw_rect_halo(img, *x, *y, *w, *h, *radius, 8.0, color.scale_alpha(0.32));
                stroke_rounded_rect(img, *x, *y, *w, *h, *radius, ann.stroke_width, color);
                if let Some(text) = label {
                    self.render_label_badge(img, *x, (*y - 28.0).max(4.0), text, opacity, palette);
                }
            }
            AnnotationKind::Highlight { x, y, w, h, label } => {
                let fill = color.scale_alpha(0.28);
                draw_rect_halo(img, *x, *y, *w, *h, 6.0, 10.0, color.scale_alpha(0.35));
                fill_rounded_rect(img, *x, *y, *w, *h, 6.0, fill);
                stroke_rounded_rect(img, *x, *y, *w, *h, 6.0, ann.stroke_width.min(2.5), color.scale_alpha(0.85));
                if let Some(text) = label {
                    self.render_label_badge(img, *x, (*y - 28.0).max(4.0), text, opacity, palette);
                }
            }
            AnnotationKind::Circle { x, y, r, label } => {
                draw_glow_halo(img, *x, *y, (*r - 2.0).max(0.0), *r + 10.0, color.scale_alpha(0.28));
                stroke_circle(img, *x, *y, *r, ann.stroke_width, color);
                if let Some(text) = label {
                    self.render_label_badge(img, (*x - *r).max(4.0), (*y - *r - 28.0).max(4.0), text, opacity, palette);
                }
            }
            AnnotationKind::Ellipse { x, y, w, h, label } => {
                stroke_ellipse(img, *x, *y, *w, *h, ann.stroke_width, color);
                if let Some(text) = label {
                    self.render_label_badge(img, *x, (*y - 28.0).max(4.0), text, opacity, palette);
                }
            }
            AnnotationKind::Line { x1, y1, x2, y2 } => {
                draw_thick_line(img, *x1, *y1, *x2, *y2, ann.stroke_width, color);
            }
            AnnotationKind::Underline { x, y, w, wavy } => {
                draw_underline(img, *x, *y, *w, ann.stroke_width, *wavy, color);
            }
            AnnotationKind::Stroke { points, translucent } => {
                let ink_color = if *translucent { color.scale_alpha(0.42) } else { color };
                draw_polyline(img, points, ann.stroke_width, ink_color);
            }
            AnnotationKind::Label { x, y, text } => {
                self.render_label_badge(img, *x, *y, text, opacity, palette);
            }
            AnnotationKind::Card { x, y, text, title, .. } => {
                self.render_card(img, *x, *y, title.as_deref(), text, color, opacity, palette);
            }
            AnnotationKind::Step { n, x, y, label } => {
                let r = 13.0_f32;
                draw_glow_halo(img, *x, *y, r, r + 8.0, color.scale_alpha(0.35));
                fill_circle(img, *x, *y, r, color);
                stroke_circle(img, *x, *y, r, 1.8, palette.white.scale_alpha(opacity * 0.9));
                let num_str = n.to_string();
                let scale = if *n < 10 { 2 } else { 1 };
                let (tw, th) = measure_text(&num_str, scale);
                let tx = (*x - tw as f32 * 0.5).round() as i32;
                let ty = (*y - th as f32 * 0.5).round() as i32;
                draw_text(img, tx, ty, &num_str, scale, palette.white.scale_alpha(opacity));
                if let Some(text) = label {
                    self.render_label_badge(img, *x + r + 8.0, *y - 12.0, text, opacity, palette);
                }
            }
            AnnotationKind::Halo { x, y, w, h, spread } => {
                draw_rect_halo(img, *x, *y, *w, *h, 10.0, *spread, color.scale_alpha(0.55));
            }
        }
    }

    fn render_label_badge(
        &self,
        img: &mut RgbaImage,
        x: f32,
        y: f32,
        text: &str,
        opacity: f32,
        palette: &ThemePalette,
    ) {
        let scale = 2u32;
        let (tw, th) = measure_text(text, scale);
        let pad_x = 8.0_f32;
        let pad_y = 5.0_f32;
        let w = tw as f32 + pad_x * 2.0;
        let h = th as f32 + pad_y * 2.0;
        let bx = x.clamp(4.0, (img.width() as f32 - w - 4.0).max(4.0));
        let by = y.clamp(4.0, (img.height() as f32 - h - 4.0).max(4.0));

        fill_rounded_rect(img, bx, by, w, h, 6.0, palette.label_bg.scale_alpha(opacity));
        stroke_rounded_rect(img, bx, by, w, h, 6.0, 1.25, palette.label_border.scale_alpha(opacity));
        draw_text(
            img,
            (bx + pad_x).round() as i32,
            (by + pad_y).round() as i32,
            text,
            scale,
            palette.label_text.scale_alpha(opacity),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn render_card(
        &self,
        img: &mut RgbaImage,
        x: f32,
        y: f32,
        title: Option<&str>,
        body: &str,
        accent: Color,
        opacity: f32,
        palette: &ThemePalette,
    ) {
        let scale = 2u32;
        let max_inner_w = 296u32.min(img.width().saturating_sub(48).max(96));
        let lines = wrap_text(body, max_inner_w, scale);
        let mut content_w = 0u32;
        for line in &lines {
            let (lw, _) = measure_text(line, scale);
            content_w = content_w.max(lw);
        }
        let title_h = if let Some(t) = title {
            let (tw, th) = measure_text(t, scale);
            content_w = content_w.max(tw);
            th + 8
        } else {
            0
        };
        let body_h = if lines.is_empty() {
            0
        } else {
            (lines.len() as u32) * FONT_LINE_STEP_Y * scale
        };

        let pad_x = 14.0_f32;
        let pad_y = 12.0_f32;
        let w = (content_w as f32 + pad_x * 2.0).max(120.0);
        let h = (title_h as f32 + body_h as f32 + pad_y * 2.0).max(42.0);
        let bx = x.clamp(6.0, (img.width() as f32 - w - 6.0).max(6.0));
        let by = y.clamp(6.0, (img.height() as f32 - h - 6.0).max(6.0));

        draw_rect_halo(img, bx, by, w, h, 10.0, 10.0, Color::rgba(0, 0, 0, 72).scale_alpha(opacity));
        fill_rounded_rect(img, bx, by, w, h, 10.0, palette.card_bg.scale_alpha(opacity));
        stroke_rounded_rect(img, bx, by, w, h, 10.0, 1.5, palette.card_border.scale_alpha(opacity));

        let mut cursor_y = (by + pad_y).round() as i32;
        let text_x = (bx + pad_x).round() as i32;
        if let Some(t) = title {
            draw_text(img, text_x, cursor_y, t, scale, accent);
            cursor_y += title_h as i32;
        }
        let text_color = palette.card_text.scale_alpha(opacity);
        for line in &lines {
            draw_text(img, text_x, cursor_y, line, scale, text_color);
            cursor_y += (FONT_LINE_STEP_Y * scale) as i32;
        }
    }

    fn render_companion_pill(&self, img: &mut RgbaImage, scene: &OverlayScene, palette: &ThemePalette) {
        let rect = scene.pill.compute_rect(scene.width, scene.height);
        let x = rect.x as f32;
        let y = rect.y as f32;
        let w = rect.w as f32;
        let h = rect.h as f32;
        let radius = h * 0.5;
        let state_color = scene.pill.state.accent_color(palette);

        // Soft ambient drop shadow & frosted pill surface
        draw_rect_halo(img, x, y + 2.0, w, h, radius, 8.0, Color::rgba(0, 0, 0, 68));
        fill_rounded_rect(img, x, y, w, h, radius, palette.pill_surface);
        stroke_rounded_rect(img, x, y, w, h, radius, 1.5, palette.pill_border);

        // Luminous state indicator dot with soft glow halo
        let dot_cx = x + 18.0;
        let dot_cy = y + h * 0.5;
        draw_glow_halo(img, dot_cx, dot_cy, 4.0, 11.0, state_color.scale_alpha(0.45));
        fill_circle(img, dot_cx, dot_cy, 5.0, state_color);

        // Pill status text
        let text = scene.pill.display_text();
        let (_, th) = measure_text(text, 2);
        let text_x = (x + 34.0).round() as i32;
        let text_y = (y + (h - th as f32) * 0.5).round() as i32;
        draw_text(img, text_x, text_y, text, 2, palette.pill_text);
    }
}

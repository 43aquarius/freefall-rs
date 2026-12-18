//! Pure-Rust anti-aliased 2D drawing primitives and embedded 5x7 bitmap pixel font.

use image::RgbaImage;

use crate::color::{Color, blend_pixel};

/// Smoothstep helper over `[edge0, edge1]`.
#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < f32::EPSILON {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Convert a signed distance `d` (negative = inside) to anti-aliased pixel coverage `[0.0, 1.0]`.
#[inline]
fn sdf_coverage(d: f32) -> f32 {
    (0.5 - d).clamp(0.0, 1.0)
}

/// Unsigned distance from point `(px, py)` to line segment `(x1, y1)-(x2, y2)`.
#[inline]
fn dist_to_segment(px: f32, py: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    let dx = x2 - x1;
    let dy = y2 - y1;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-8 {
        return ((px - x1).powi(2) + (py - y1).powi(2)).sqrt();
    }
    let t = (((px - x1) * dx + (py - y1) * dy) / len_sq).clamp(0.0, 1.0);
    let proj_x = x1 + t * dx;
    let proj_y = y1 + t * dy;
    ((px - proj_x).powi(2) + (py - proj_y).powi(2)).sqrt()
}

/// Signed distance from `(px, py)` to a rounded rectangle centered at `(cx, cy)`
/// with half-extents `(hx, hy)` and corner radius `r`.
#[inline]
fn sd_rounded_box(px: f32, py: f32, cx: f32, cy: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let r = r.clamp(0.0, hx.min(hy));
    let qx = (px - cx).abs() - (hx - r);
    let qy = (py - cy).abs() - (hy - r);
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let inside = qx.max(qy).min(0.0);
    outside + inside - r
}

/// Draw a 1-pixel anti-aliased line using Xiaolin Wu's algorithm.
pub fn draw_line_wu(img: &mut RgbaImage, mut x0: f32, mut y0: f32, mut x1: f32, mut y1: f32, color: Color) {
    if color.a == 0 {
        return;
    }
    let steep = (y1 - y0).abs() > (x1 - x0).abs();
    if steep {
        std::mem::swap(&mut x0, &mut y0);
        std::mem::swap(&mut x1, &mut y1);
    }
    if x0 > x1 {
        std::mem::swap(&mut x0, &mut x1);
        std::mem::swap(&mut y0, &mut y1);
    }

    let dx = x1 - x0;
    let dy = y1 - y0;
    let gradient = if dx.abs() < 1e-6 { 1.0 } else { dy / dx };

    let fpart = |v: f32| v - v.floor();
    let rfpart = |v: f32| 1.0 - (v - v.floor());

    let mut plot = |x: i32, y: i32, cov: f32| {
        if steep {
            blend_pixel(img, y, x, color, cov);
        } else {
            blend_pixel(img, x, y, color, cov);
        }
    };

    // First endpoint
    let xend = x0.round();
    let yend = y0 + gradient * (xend - x0);
    let xgap = rfpart(x0 + 0.5);
    let xpxl1 = xend as i32;
    let ypxl1 = yend.floor() as i32;
    plot(xpxl1, ypxl1, rfpart(yend) * xgap);
    plot(xpxl1, ypxl1 + 1, fpart(yend) * xgap);
    let mut intery = yend + gradient;

    // Second endpoint
    let xend2 = x1.round();
    let yend2 = y1 + gradient * (xend2 - x1);
    let xgap2 = fpart(x1 + 0.5);
    let xpxl2 = xend2 as i32;
    let ypxl2 = yend2.floor() as i32;
    plot(xpxl2, ypxl2, rfpart(yend2) * xgap2);
    plot(xpxl2, ypxl2 + 1, fpart(yend2) * xgap2);

    // Main loop
    for x in (xpxl1 + 1)..xpxl2 {
        let yi = intery.floor() as i32;
        plot(x, yi, rfpart(intery));
        plot(x, yi + 1, fpart(intery));
        intery += gradient;
    }
}

/// Draw an anti-aliased line segment with round caps and arbitrary stroke width.
/// Delegates to Xiaolin Wu for hairline (`width <= 1.1`) strokes.
pub fn draw_thick_line(img: &mut RgbaImage, x1: f32, y1: f32, x2: f32, y2: f32, width: f32, color: Color) {
    if color.a == 0 || width <= 0.0 {
        return;
    }
    if width <= 1.1 {
        draw_line_wu(img, x1, y1, x2, y2, color);
        return;
    }

    let radius = width * 0.5;
    let pad = radius + 1.5;
    let min_x = (x1.min(x2) - pad).floor().max(0.0) as i32;
    let max_x = (x1.max(x2) + pad).ceil().min((img.width().saturating_sub(1)) as f32) as i32;
    let min_y = (y1.min(y2) - pad).floor().max(0.0) as i32;
    let max_y = (y1.max(y2) + pad).ceil().min((img.height().saturating_sub(1)) as f32) as i32;

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let d = dist_to_segment(px, py, x1, y1, x2, y2) - radius;
            let cov = sdf_coverage(d);
            if cov > 0.0 {
                blend_pixel(img, x, y, color, cov);
            }
        }
    }
}

/// Draw a continuous anti-aliased polyline with round caps and uniform alpha
/// (zero overlap artifacts at segment joints, suitable for translucent highlighters).
pub fn draw_polyline(img: &mut RgbaImage, points: &[(f32, f32)], width: f32, color: Color) {
    if color.a == 0 || width <= 0.0 || points.is_empty() {
        return;
    }
    if points.len() == 1 {
        fill_circle(img, points[0].0, points[0].1, width * 0.5, color);
        return;
    }
    if points.len() == 2 {
        draw_thick_line(img, points[0].0, points[0].1, points[1].0, points[1].1, width, color);
        return;
    }

    let radius = width * 0.5;
    let pad = radius + 1.5;
    let mut min_xf = f32::INFINITY;
    let mut max_xf = f32::NEG_INFINITY;
    let mut min_yf = f32::INFINITY;
    let mut max_yf = f32::NEG_INFINITY;
    for &(x, y) in points {
        min_xf = min_xf.min(x);
        max_xf = max_xf.max(x);
        min_yf = min_yf.min(y);
        max_yf = max_yf.max(y);
    }

    let min_x = (min_xf - pad).floor().max(0.0) as i32;
    let max_x = (max_xf + pad).ceil().min((img.width().saturating_sub(1)) as f32) as i32;
    let min_y = (min_yf - pad).floor().max(0.0) as i32;
    let max_y = (max_yf + pad).ceil().min((img.height().saturating_sub(1)) as f32) as i32;

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let mut min_dist = f32::INFINITY;
            for seg in points.windows(2) {
                let d = dist_to_segment(px, py, seg[0].0, seg[0].1, seg[1].0, seg[1].1);
                if d < min_dist {
                    min_dist = d;
                }
            }
            let cov = sdf_coverage(min_dist - radius);
            if cov > 0.0 {
                blend_pixel(img, x, y, color, cov);
            }
        }
    }
}

/// Draw an anti-aliased filled triangle with vertices `p0`, `p1`, `p2`.
pub fn fill_triangle(img: &mut RgbaImage, p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), color: Color) {
    if color.a == 0 {
        return;
    }
    let min_x = (p0.0.min(p1.0).min(p2.0) - 1.5).floor().max(0.0) as i32;
    let max_x = (p0.0.max(p1.0).max(p2.0) + 1.5)
        .ceil()
        .min((img.width().saturating_sub(1)) as f32) as i32;
    let min_y = (p0.1.min(p1.1).min(p2.1) - 1.5).floor().max(0.0) as i32;
    let max_y = (p0.1.max(p1.1).max(p2.1) + 1.5)
        .ceil()
        .min((img.height().saturating_sub(1)) as f32) as i32;

    let cross = |a: (f32, f32), b: (f32, f32), c: (f32, f32)| -> f32 {
        (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
    };
    let area = cross(p0, p1, p2);
    if area.abs() < 1e-4 {
        return;
    }
    let sign = area.signum();

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let p = (px, py);
            let e0 = cross(p0, p1, p) * sign;
            let e1 = cross(p1, p2, p) * sign;
            let e2 = cross(p2, p0, p) * sign;

            let d0 = dist_to_segment(px, py, p0.0, p0.1, p1.0, p1.1);
            let d1 = dist_to_segment(px, py, p1.0, p1.1, p2.0, p2.1);
            let d2 = dist_to_segment(px, py, p2.0, p2.1, p0.0, p0.1);
            let edge_dist = d0.min(d1).min(d2);

            let inside = e0 >= 0.0 && e1 >= 0.0 && e2 >= 0.0;
            let signed_dist = if inside { -edge_dist } else { edge_dist };
            let cov = sdf_coverage(signed_dist);
            if cov > 0.0 {
                blend_pixel(img, x, y, color, cov);
            }
        }
    }
}

/// Draw an arrow from `(x1, y1)` to `(x2, y2)` with a filled triangular arrowhead.
/// When `straight` is `false`, renders a gentle quadratic arc toward the target.
#[allow(clippy::too_many_arguments)]
pub fn draw_arrow(
    img: &mut RgbaImage,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    width: f32,
    straight: bool,
    color: Color,
) {
    if color.a == 0 || width <= 0.0 {
        return;
    }
    let dx = x2 - x1;
    let dy = y2 - y1;
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1.0 {
        return;
    }

    let head_len = (width * 3.8).clamp(10.0, (len * 0.45).max(10.0));
    let head_half_w = (width * 2.1).clamp(5.5, head_len * 0.65);

    let (tangent_x, tangent_y) = if straight || len < 24.0 {
        let ux = dx / len;
        let uy = dy / len;
        let shaft_end_x = x2 - ux * (head_len * 0.72);
        let shaft_end_y = y2 - uy * (head_len * 0.72);
        draw_thick_line(img, x1, y1, shaft_end_x, shaft_end_y, width, color);
        (ux, uy)
    } else {
        // Gentle quadratic Bezier curve
        let mid_x = (x1 + x2) * 0.5;
        let mid_y = (y1 + y2) * 0.5;
        let nx = -dy / len;
        let ny = dx / len;
        let bow = (len * 0.14).clamp(6.0, 28.0);
        let cx = mid_x + nx * bow;
        let cy = mid_y + ny * bow;

        // Tangent at t=1 is proportional to (p2 - ctrl)
        let tx = x2 - cx;
        let ty = y2 - cy;
        let tlen = (tx * tx + ty * ty).sqrt().max(1e-5);
        let ux = tx / tlen;
        let uy = ty / tlen;

        // Sample points along curve, stopping slightly before tip
        let steps = (len / 8.0).clamp(8.0, 32.0) as usize;
        let stop_t = (1.0 - (head_len * 0.65) / len).clamp(0.4, 0.96);
        let mut pts = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let t = stop_t * (i as f32 / steps as f32);
            let inv = 1.0 - t;
            let px = inv * inv * x1 + 2.0 * inv * t * cx + t * t * x2;
            let py = inv * inv * y1 + 2.0 * inv * t * cy + t * t * y2;
            pts.push((px, py));
        }
        draw_polyline(img, &pts, width, color);
        (ux, uy)
    };

    let perp_x = -tangent_y;
    let perp_y = tangent_x;
    let base_x = x2 - tangent_x * head_len;
    let base_y = y2 - tangent_y * head_len;

    let tip = (x2, y2);
    let left = (base_x + perp_x * head_half_w, base_y + perp_y * head_half_w);
    let right = (base_x - perp_x * head_half_w, base_y - perp_y * head_half_w);
    fill_triangle(img, tip, left, right, color);
}

/// Fill an anti-aliased rounded rectangle at `(x, y)` with size `(w, h)` and corner `radius`.
pub fn fill_rounded_rect(img: &mut RgbaImage, x: f32, y: f32, w: f32, h: f32, radius: f32, color: Color) {
    if color.a == 0 || w <= 0.0 || h <= 0.0 {
        return;
    }
    let cx = x + w * 0.5;
    let cy = y + h * 0.5;
    let hx = w * 0.5;
    let hy = h * 0.5;

    let min_x = (x - 1.5).floor().max(0.0) as i32;
    let max_x = (x + w + 1.5).ceil().min((img.width().saturating_sub(1)) as f32) as i32;
    let min_y = (y - 1.5).floor().max(0.0) as i32;
    let max_y = (y + h + 1.5).ceil().min((img.height().saturating_sub(1)) as f32) as i32;

    for py_i in min_y..=max_y {
        let py = py_i as f32 + 0.5;
        for px_i in min_x..=max_x {
            let px = px_i as f32 + 0.5;
            let d = sd_rounded_box(px, py, cx, cy, hx, hy, radius);
            let cov = sdf_coverage(d);
            if cov > 0.0 {
                blend_pixel(img, px_i, py_i, color, cov);
            }
        }
    }
}

/// Stroke the outline of an anti-aliased rounded rectangle.
#[allow(clippy::too_many_arguments)]
pub fn stroke_rounded_rect(
    img: &mut RgbaImage,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    stroke_width: f32,
    color: Color,
) {
    if color.a == 0 || w <= 0.0 || h <= 0.0 || stroke_width <= 0.0 {
        return;
    }
    let cx = x + w * 0.5;
    let cy = y + h * 0.5;
    let hx = w * 0.5;
    let hy = h * 0.5;
    let half_stroke = stroke_width * 0.5;
    let pad = half_stroke + 1.5;

    let min_x = (x - pad).floor().max(0.0) as i32;
    let max_x = (x + w + pad).ceil().min((img.width().saturating_sub(1)) as f32) as i32;
    let min_y = (y - pad).floor().max(0.0) as i32;
    let max_y = (y + h + pad).ceil().min((img.height().saturating_sub(1)) as f32) as i32;

    for py_i in min_y..=max_y {
        let py = py_i as f32 + 0.5;
        for px_i in min_x..=max_x {
            let px = px_i as f32 + 0.5;
            let d = sd_rounded_box(px, py, cx, cy, hx, hy, radius).abs() - half_stroke;
            let cov = sdf_coverage(d);
            if cov > 0.0 {
                blend_pixel(img, px_i, py_i, color, cov);
            }
        }
    }
}

/// Fill an anti-aliased circle centered at `(cx, cy)` with radius `r`.
pub fn fill_circle(img: &mut RgbaImage, cx: f32, cy: f32, r: f32, color: Color) {
    if color.a == 0 || r <= 0.0 {
        return;
    }
    let pad = r + 1.5;
    let min_x = (cx - pad).floor().max(0.0) as i32;
    let max_x = (cx + pad).ceil().min((img.width().saturating_sub(1)) as f32) as i32;
    let min_y = (cy - pad).floor().max(0.0) as i32;
    let max_y = (cy + pad).ceil().min((img.height().saturating_sub(1)) as f32) as i32;

    for py_i in min_y..=max_y {
        let py = py_i as f32 + 0.5;
        for px_i in min_x..=max_x {
            let px = px_i as f32 + 0.5;
            let dist = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
            let cov = sdf_coverage(dist - r);
            if cov > 0.0 {
                blend_pixel(img, px_i, py_i, color, cov);
            }
        }
    }
}

/// Stroke an anti-aliased circle ring centered at `(cx, cy)` with radius `r`.
pub fn stroke_circle(img: &mut RgbaImage, cx: f32, cy: f32, r: f32, stroke_width: f32, color: Color) {
    if color.a == 0 || r <= 0.0 || stroke_width <= 0.0 {
        return;
    }
    let half_stroke = stroke_width * 0.5;
    let pad = r + half_stroke + 1.5;
    let min_x = (cx - pad).floor().max(0.0) as i32;
    let max_x = (cx + pad).ceil().min((img.width().saturating_sub(1)) as f32) as i32;
    let min_y = (cy - pad).floor().max(0.0) as i32;
    let max_y = (cy + pad).ceil().min((img.height().saturating_sub(1)) as f32) as i32;

    for py_i in min_y..=max_y {
        let py = py_i as f32 + 0.5;
        for px_i in min_x..=max_x {
            let px = px_i as f32 + 0.5;
            let dist = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
            let d = (dist - r).abs() - half_stroke;
            let cov = sdf_coverage(d);
            if cov > 0.0 {
                blend_pixel(img, px_i, py_i, color, cov);
            }
        }
    }
}

/// Stroke an anti-aliased ellipse inscribed in `(x, y, w, h)`.
pub fn stroke_ellipse(img: &mut RgbaImage, x: f32, y: f32, w: f32, h: f32, stroke_width: f32, color: Color) {
    if color.a == 0 || w <= 0.0 || h <= 0.0 || stroke_width <= 0.0 {
        return;
    }
    let rx = (w * 0.5).max(1.0);
    let ry = (h * 0.5).max(1.0);
    let cx = x + rx;
    let cy = y + ry;
    let half_stroke = stroke_width * 0.5;
    let pad = half_stroke + 2.0;

    let min_x = (x - pad).floor().max(0.0) as i32;
    let max_x = (x + w + pad).ceil().min((img.width().saturating_sub(1)) as f32) as i32;
    let min_y = (y - pad).floor().max(0.0) as i32;
    let max_y = (y + h + pad).ceil().min((img.height().saturating_sub(1)) as f32) as i32;

    for py_i in min_y..=max_y {
        let py = py_i as f32 + 0.5 - cy;
        for px_i in min_x..=max_x {
            let px = px_i as f32 + 0.5 - cx;
            // Normalized implicit function f(x,y) = (x/rx)^2 + (y/ry)^2 - 1
            let nx = px / rx;
            let ny = py / ry;
            let f = nx * nx + ny * ny - 1.0;
            let gx = 2.0 * px / (rx * rx);
            let gy = 2.0 * py / (ry * ry);
            let grad = (gx * gx + gy * gy).sqrt().max(1e-5);
            let approx_dist = (f / grad).abs() - half_stroke;
            let cov = sdf_coverage(approx_dist);
            if cov > 0.0 {
                blend_pixel(img, px_i, py_i, color, cov);
            }
        }
    }
}

/// Draw a clean horizontal underline (straight or subtly wavy) starting at `(x, y)` of length `width`.
pub fn draw_underline(
    img: &mut RgbaImage,
    x: f32,
    y: f32,
    width: f32,
    stroke_width: f32,
    wavy: bool,
    color: Color,
) {
    if color.a == 0 || width <= 0.0 || stroke_width <= 0.0 {
        return;
    }
    if !wavy || width < 8.0 {
        draw_thick_line(img, x, y, x + width, y, stroke_width, color);
        return;
    }
    let steps = (width / 4.0).clamp(6.0, 80.0) as usize;
    let amplitude = (stroke_width * 0.65).clamp(1.2, 3.0);
    let wavelength = 14.0_f32;
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let dx = width * (i as f32 / steps as f32);
        let dy = (dx / wavelength * std::f32::consts::TAU).sin() * amplitude;
        pts.push((x + dx, y + dy));
    }
    draw_polyline(img, &pts, stroke_width, color);
}

/// Draw a soft radial glow halo centered at `(cx, cy)` with `inner_radius` and `outer_radius`.
pub fn draw_glow_halo(img: &mut RgbaImage, cx: f32, cy: f32, inner_radius: f32, outer_radius: f32, color: Color) {
    if color.a == 0 || outer_radius <= 0.0 {
        return;
    }
    let pad = outer_radius + 1.0;
    let min_x = (cx - pad).floor().max(0.0) as i32;
    let max_x = (cx + pad).ceil().min((img.width().saturating_sub(1)) as f32) as i32;
    let min_y = (cy - pad).floor().max(0.0) as i32;
    let max_y = (cy + pad).ceil().min((img.height().saturating_sub(1)) as f32) as i32;

    for py_i in min_y..=max_y {
        let py = py_i as f32 + 0.5;
        for px_i in min_x..=max_x {
            let px = px_i as f32 + 0.5;
            let dist = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
            if dist >= outer_radius {
                continue;
            }
            let falloff = if dist <= inner_radius {
                1.0
            } else {
                let t = 1.0 - smoothstep(inner_radius, outer_radius, dist);
                t * t
            };
            if falloff > 0.002 {
                blend_pixel(img, px_i, py_i, color, falloff);
            }
        }
    }
}

/// Draw a soft outer glow halo around a rounded rectangle `(x, y, w, h)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_rect_halo(
    img: &mut RgbaImage,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    radius: f32,
    spread: f32,
    color: Color,
) {
    if color.a == 0 || w <= 0.0 || h <= 0.0 || spread <= 0.0 {
        return;
    }
    let cx = x + w * 0.5;
    let cy = y + h * 0.5;
    let hx = w * 0.5;
    let hy = h * 0.5;
    let pad = spread + 1.0;

    let min_x = (x - pad).floor().max(0.0) as i32;
    let max_x = (x + w + pad).ceil().min((img.width().saturating_sub(1)) as f32) as i32;
    let min_y = (y - pad).floor().max(0.0) as i32;
    let max_y = (y + h + pad).ceil().min((img.height().saturating_sub(1)) as f32) as i32;

    for py_i in min_y..=max_y {
        let py = py_i as f32 + 0.5;
        for px_i in min_x..=max_x {
            let px = px_i as f32 + 0.5;
            let d = sd_rounded_box(px, py, cx, cy, hx, hy, radius);
            if d >= spread {
                continue;
            }
            let falloff = if d <= 0.0 {
                // Soft inner wash
                0.28
            } else {
                let t = 1.0 - smoothstep(0.0, spread, d);
                t * t
            };
            if falloff > 0.002 {
                blend_pixel(img, px_i, py_i, color, falloff);
            }
        }
    }
}

/// Draw a clean virtual pointer cursor at `(x, y)` with optional click ripple ring.
pub fn draw_virtual_cursor(
    img: &mut RgbaImage,
    x: f32,
    y: f32,
    clicking: bool,
    fill: Color,
    stroke: Color,
) {
    if clicking {
        draw_glow_halo(img, x, y, 3.0, 18.0, fill.scale_alpha(0.45));
        stroke_circle(img, x, y, 10.0, 2.0, fill.scale_alpha(0.85));
    }

    // Classic crisp pointer arrow polygon decomposed into 2 triangles
    let tip = (x, y);
    let bottom_left = (x, y + 18.0);
    let inner_notch = (x + 5.2, y + 13.8);
    let right_wing = (x + 13.2, y + 13.2);

    // Contrasting outline via slightly expanded border lines
    draw_thick_line(img, tip.0, tip.1, bottom_left.0, bottom_left.1, 3.2, stroke);
    draw_thick_line(img, bottom_left.0, bottom_left.1, inner_notch.0, inner_notch.1, 3.2, stroke);
    draw_thick_line(img, inner_notch.0, inner_notch.1, right_wing.0, right_wing.1, 3.2, stroke);
    draw_thick_line(img, right_wing.0, right_wing.1, tip.0, tip.1, 3.2, stroke);

    // Inner filled pointer body
    fill_triangle(img, tip, bottom_left, inner_notch, fill);
    fill_triangle(img, tip, inner_notch, right_wing, fill);
}

// ============================================================================
// Embedded 5x7 Bitmap Pixel Font (Printable ASCII 0x20..=0x7E, zero external deps)
// ============================================================================

/// Width of one glyph cell in unscaled pixels.
pub const FONT_GLYPH_W: u32 = 5;
/// Height of one glyph cell in unscaled pixels.
pub const FONT_GLYPH_H: u32 = 7;
/// Horizontal advance between characters in unscaled pixels (`5 + 1` spacing).
pub const FONT_ADVANCE_X: u32 = 6;
/// Vertical line step in unscaled pixels (`7 + 2` leading).
pub const FONT_LINE_STEP_Y: u32 = 9;

/// Each glyph is 7 rows; the lower 5 bits of each byte represent columns 0..5 (MSB = left).
const FONT_5X7: [[u8; 7]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' ' (0x20)
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04], // '!'
    [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00], // '#'
    [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04], // '$'
    [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03], // '%'
    [0x08, 0x14, 0x14, 0x08, 0x15, 0x12, 0x0D], // '&'
    [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00], // '''
    [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02], // '('
    [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08], // ')'
    [0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00], // '*'
    [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08], // ','
    [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06], // '.'
    [0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10], // '/'
    [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E], // '0'
    [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E], // '1'
    [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F], // '2'
    [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E], // '3'
    [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02], // '4'
    [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E], // '5'
    [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E], // '6'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08], // '7'
    [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E], // '8'
    [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C], // '9'
    [0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00], // ':'
    [0x00, 0x06, 0x06, 0x00, 0x06, 0x04, 0x08], // ';'
    [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02], // '<'
    [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00], // '='
    [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08], // '>'
    [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04], // '?'
    [0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E], // '@'
    [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'A'
    [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E], // 'B'
    [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E], // 'C'
    [0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E], // 'D'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F], // 'E'
    [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10], // 'F'
    [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F], // 'G'
    [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11], // 'H'
    [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'I'
    [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C], // 'J'
    [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11], // 'K'
    [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F], // 'L'
    [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11], // 'M'
    [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11], // 'N'
    [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'O'
    [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10], // 'P'
    [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D], // 'Q'
    [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11], // 'R'
    [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E], // 'S'
    [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // 'T'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E], // 'U'
    [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'V'
    [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11], // 'W'
    [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11], // 'X'
    [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04], // 'Y'
    [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F], // 'Z'
    [0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E], // '['
    [0x10, 0x10, 0x08, 0x04, 0x02, 0x01, 0x01], // '\'
    [0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E], // ']'
    [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F], // '_'
    [0x08, 0x04, 0x02, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F], // 'a'
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E], // 'b'
    [0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E], // 'c'
    [0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F], // 'd'
    [0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E], // 'e'
    [0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08], // 'f'
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x0E], // 'g'
    [0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11], // 'h'
    [0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E], // 'i'
    [0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C], // 'j'
    [0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12], // 'k'
    [0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E], // 'l'
    [0x00, 0x00, 0x1A, 0x15, 0x15, 0x15, 0x11], // 'm'
    [0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11], // 'n'
    [0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E], // 'o'
    [0x00, 0x00, 0x1E, 0x11, 0x1E, 0x10, 0x10], // 'p'
    [0x00, 0x00, 0x0F, 0x11, 0x0F, 0x01, 0x01], // 'q'
    [0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10], // 'r'
    [0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E], // 's'
    [0x08, 0x08, 0x1C, 0x08, 0x08, 0x09, 0x06], // 't'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D], // 'u'
    [0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04], // 'v'
    [0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A], // 'w'
    [0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11], // 'x'
    [0x00, 0x00, 0x11, 0x11, 0x0F, 0x01, 0x0E], // 'y'
    [0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F], // 'z'
    [0x02, 0x04, 0x04, 0x08, 0x04, 0x04, 0x02], // '{'
    [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04], // '|'
    [0x08, 0x04, 0x04, 0x02, 0x04, 0x04, 0x08], // '}'
    [0x00, 0x08, 0x15, 0x02, 0x00, 0x00, 0x00], // '~'
];

/// Look up the 5x7 bitmap rows for a character (maps unsupported chars to `'?'`).
#[inline]
pub fn glyph_bitmap(ch: char) -> &'static [u8; 7] {
    let code = ch as u32;
    if (0x20..=0x7E).contains(&code) {
        &FONT_5X7[(code - 0x20) as usize]
    } else {
        &FONT_5X7[('?' as usize) - 0x20]
    }
}

/// Measure single-line or multi-line text rendered at integer `scale` (`>= 1`).
/// Returns `(width_px, height_px)`.
pub fn measure_text(text: &str, scale: u32) -> (u32, u32) {
    let scale = scale.max(1);
    if text.is_empty() {
        return (0, 0);
    }
    let mut max_w = 0u32;
    let mut line_count = 0u32;
    for line in text.lines() {
        line_count += 1;
        let chars = line.chars().count() as u32;
        let w = if chars == 0 {
            0
        } else {
            (chars * FONT_ADVANCE_X - 1) * scale
        };
        max_w = max_w.max(w);
    }
    if line_count == 0 {
        return (0, 0);
    }
    let total_h = ((line_count - 1) * FONT_LINE_STEP_Y + FONT_GLYPH_H) * scale;
    (max_w, total_h)
}

/// Draw crisp pixel text at `(x, y)` (top-left) using the embedded 5x7 font at integer `scale`.
pub fn draw_text(img: &mut RgbaImage, x: i32, y: i32, text: &str, scale: u32, color: Color) {
    if color.a == 0 || text.is_empty() {
        return;
    }
    let scale = scale.max(1) as i32;
    let mut cur_y = y;

    for line in text.lines() {
        let mut cur_x = x;
        for ch in line.chars() {
            let rows = glyph_bitmap(ch);
            for (row_idx, &bits) in rows.iter().enumerate() {
                for col_idx in 0..FONT_GLYPH_W as usize {
                    if (bits >> (4 - col_idx)) & 1 != 0 {
                        let px_base = cur_x + (col_idx as i32) * scale;
                        let py_base = cur_y + (row_idx as i32) * scale;
                        for sy in 0..scale {
                            for sx in 0..scale {
                                blend_pixel(img, px_base + sx, py_base + sy, color, 1.0);
                            }
                        }
                    }
                }
            }
            cur_x += (FONT_ADVANCE_X as i32) * scale;
        }
        cur_y += (FONT_LINE_STEP_Y as i32) * scale;
    }
}

/// Word-wrap `text` so each line fits within `max_width_px` at `scale`, returning the wrapped lines.
pub fn wrap_text(text: &str, max_width_px: u32, scale: u32) -> Vec<String> {
    let scale = scale.max(1);
    let char_w = FONT_ADVANCE_X * scale;
    let max_chars = (max_width_px / char_w).max(4) as usize;
    let mut lines = Vec::new();

    for paragraph in text.lines() {
        let trimmed = paragraph.trim();
        if trimmed.is_empty() {
            lines.push(String::new());
            continue;
        }
        let mut current = String::new();
        for word in trimmed.split_whitespace() {
            if current.is_empty() {
                if word.chars().count() <= max_chars {
                    current.push_str(word);
                } else {
                    for chunk in word.chars().collect::<Vec<_>>().chunks(max_chars) {
                        lines.push(chunk.iter().collect());
                    }
                }
            } else if current.chars().count() + 1 + word.chars().count() <= max_chars {
                current.push(' ');
                current.push_str(word);
            } else {
                lines.push(std::mem::take(&mut current));
                if word.chars().count() <= max_chars {
                    current.push_str(word);
                } else {
                    for chunk in word.chars().collect::<Vec<_>>().chunks(max_chars) {
                        lines.push(chunk.iter().collect());
                    }
                }
            }
        }
        if !current.is_empty() {
            lines.push(current);
        }
    }

    lines
}

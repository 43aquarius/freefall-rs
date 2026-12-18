//! Retina & multi-display coordinate mapping, bounding-box clamping, and
//! Private-mode window masking using the `image` crate.
//!
//! Pure Rust and testable on any OS. macOS Quartz / CoreGraphics global
//! coordinates are expressed in logical points (origin at top-left of the
//! primary display; secondary displays may have negative origins), whereas
//! `CGDisplayCreateImage` produces physical backing pixels scaled by the
//! display's Retina factor (`scale`, typically 1.0 or 2.0).

use std::io::Cursor;

use freefall_client_core::protocol::DisplayInfo;
use image::codecs::jpeg::JpegEncoder;
use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};

/// Geometry of one macOS display in both logical points and physical pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayGeometry {
    pub id: u32,
    /// Top-left origin in global logical points (may be negative on secondary displays).
    pub origin_pt: [f64; 2],
    /// Logical width and height in points.
    pub width_pt: f64,
    pub height_pt: f64,
    /// Backing scale factor (e.g. 2.0 for Retina, 1.0 for non-Retina).
    pub scale: f64,
}

impl DisplayGeometry {
    pub fn from_info(info: &DisplayInfo) -> Self {
        Self {
            id: info.id,
            origin_pt: info.origin,
            width_pt: info.width_pt,
            height_pt: info.height_pt,
            scale: if info.scale > 0.0 { info.scale } else { 1.0 },
        }
    }

    pub fn to_info(&self) -> DisplayInfo {
        DisplayInfo {
            id: self.id,
            width_pt: self.width_pt,
            height_pt: self.height_pt,
            scale: self.scale,
            origin: self.origin_pt,
        }
    }

    /// Global logical bounding box `[x, y, w, h]` in points.
    pub fn bounds_pt(&self) -> [f64; 4] {
        [self.origin_pt[0], self.origin_pt[1], self.width_pt, self.height_pt]
    }

    /// Physical backing pixel dimensions `[width_px, height_px]`.
    pub fn pixel_size(&self) -> [u32; 2] {
        [
            (self.width_pt * self.scale).round().max(0.0) as u32,
            (self.height_pt * self.scale).round().max(0.0) as u32,
        ]
    }

    /// True if the global logical point `(x, y)` lies inside this display.
    pub fn contains_point(&self, x: f64, y: f64) -> bool {
        x >= self.origin_pt[0]
            && y >= self.origin_pt[1]
            && x < self.origin_pt[0] + self.width_pt
            && y < self.origin_pt[1] + self.height_pt
    }

    /// Convert a global logical point `(x_pt, y_pt)` into display-local
    /// physical pixel coordinates `(px_x, px_y)`.
    pub fn point_to_pixel(&self, x_pt: f64, y_pt: f64) -> (i64, i64) {
        let lx = (x_pt - self.origin_pt[0]) * self.scale;
        let ly = (y_pt - self.origin_pt[1]) * self.scale;
        (lx.floor() as i64, ly.floor() as i64)
    }

    /// Convert display-local physical pixel coordinates `(px_x, px_y)` back
    /// into global logical points `(x_pt, y_pt)` (pixel center).
    pub fn pixel_to_point(&self, px_x: i64, px_y: i64) -> (f64, f64) {
        let inv = 1.0 / self.scale;
        (
            self.origin_pt[0] + (px_x as f64 + 0.5) * inv,
            self.origin_pt[1] + (px_y as f64 + 0.5) * inv,
        )
    }

    /// Convert a global logical rectangle `[x, y, w, h]` into a display-local
    /// physical pixel rectangle `[px_x, px_y, px_w, px_h]`.
    pub fn rect_to_pixels(&self, rect_pt: [f64; 4]) -> [i64; 4] {
        let x1 = ((rect_pt[0] - self.origin_pt[0]) * self.scale).floor() as i64;
        let y1 = ((rect_pt[1] - self.origin_pt[1]) * self.scale).floor() as i64;
        let x2 = ((rect_pt[0] + rect_pt[2] - self.origin_pt[0]) * self.scale).ceil() as i64;
        let y2 = ((rect_pt[1] + rect_pt[3] - self.origin_pt[1]) * self.scale).ceil() as i64;
        [x1, y1, (x2 - x1).max(0), (y2 - y1).max(0)]
    }
}

/// Map a global logical rectangle `rect_pt` into pixel coordinates of a frame
/// of size `frame_px` that displays logical `region_pt = [rx, ry, rw, rh]`.
pub fn rect_pt_to_frame_px(region_pt: [f64; 4], frame_px: [u32; 2], rect_pt: [f64; 4]) -> [i64; 4] {
    if region_pt[2] <= 0.0 || region_pt[3] <= 0.0 || frame_px[0] == 0 || frame_px[1] == 0 {
        return [0, 0, 0, 0];
    }
    let sx = frame_px[0] as f64 / region_pt[2];
    let sy = frame_px[1] as f64 / region_pt[3];
    let x1 = ((rect_pt[0] - region_pt[0]) * sx).floor() as i64;
    let y1 = ((rect_pt[1] - region_pt[1]) * sy).floor() as i64;
    let x2 = ((rect_pt[0] + rect_pt[2] - region_pt[0]) * sx).ceil() as i64;
    let y2 = ((rect_pt[1] + rect_pt[3] - region_pt[1]) * sy).ceil() as i64;
    [x1, y1, (x2 - x1).max(0), (y2 - y1).max(0)]
}

/// Clamp a signed pixel rectangle `[x, y, w, h]` to `[0..bounds_w, 0..bounds_h]`.
/// Returns `None` if the clamped rectangle has zero area.
pub fn clamp_pixel_rect(rect: [i64; 4], bounds_w: u32, bounds_h: u32) -> Option<[u32; 4]> {
    let x1 = rect[0].clamp(0, bounds_w as i64);
    let y1 = rect[1].clamp(0, bounds_h as i64);
    let x2 = (rect[0].saturating_add(rect[2])).clamp(0, bounds_w as i64);
    let y2 = (rect[1].saturating_add(rect[3])).clamp(0, bounds_h as i64);
    if x2 <= x1 || y2 <= y1 {
        return None;
    }
    Some([x1 as u32, y1 as u32, (x2 - x1) as u32, (y2 - y1) as u32])
}

/// Clamp a global logical point `(x, y)` to remain inside `bounds = [bx, by, bw, bh]`.
pub fn clamp_point(x: f64, y: f64, bounds: [f64; 4]) -> (f64, f64) {
    let max_x = bounds[0] + bounds[2].max(0.0);
    let max_y = bounds[1] + bounds[3].max(0.0);
    (x.clamp(bounds[0], max_x), y.clamp(bounds[1], max_y))
}

/// Find the display containing the global logical point `(x, y)`.
pub fn display_for_point(displays: &[DisplayGeometry], x: f64, y: f64) -> Option<&DisplayGeometry> {
    displays.iter().find(|d| d.contains_point(x, y))
}

/// Private-mode window masking: black out every pixel of `img` whose location
/// falls outside all `keep_rects_pt` (expressed in global logical points, where
/// `img` covers `region_pt`).
///
/// Fails closed: if `keep_rects_pt` is empty or none intersect `region_pt`,
/// every pixel in `img` is set to black (`[0, 0, 0]`).
pub fn mask_private_frame(img: &mut RgbImage, region_pt: [f64; 4], keep_rects_pt: &[[f64; 4]]) {
    let (w, h) = img.dimensions();
    let keep_px: Vec<[u32; 4]> = keep_rects_pt
        .iter()
        .filter_map(|r| clamp_pixel_rect(rect_pt_to_frame_px(region_pt, [w, h], *r), w, h))
        .collect();

    if keep_px.is_empty() {
        for p in img.pixels_mut() {
            *p = Rgb([0, 0, 0]);
        }
        return;
    }

    for y in 0..h {
        for x in 0..w {
            let kept = keep_px
                .iter()
                .any(|&[kx, ky, kw, kh]| x >= kx && x < kx + kw && y >= ky && y < ky + kh);
            if !kept {
                img.put_pixel(x, y, Rgb([0, 0, 0]));
            }
        }
    }
}

/// Convert a CoreGraphics `kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst`
/// (BGRA / BGRX) pixel buffer into an `RgbImage`.
pub fn bgra_to_rgb_image(bgra: &[u8], width: u32, height: u32, bytes_per_row: usize) -> Result<RgbImage, String> {
    let w = width as usize;
    let h = height as usize;
    let row_bytes = w.checked_mul(4).ok_or("image dimensions overflow")?;
    if bytes_per_row < row_bytes {
        return Err("bytes_per_row smaller than width * 4".into());
    }
    let min_len = if h == 0 {
        0
    } else {
        bytes_per_row * (h - 1) + row_bytes
    };
    if bgra.len() < min_len {
        return Err("BGRA buffer shorter than expected image dimensions".into());
    }
    let mut rgb = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        let row = &bgra[y * bytes_per_row..y * bytes_per_row + row_bytes];
        for px in row.chunks_exact(4) {
            rgb.push(px[2]); // R
            rgb.push(px[1]); // G
            rgb.push(px[0]); // B
        }
    }
    RgbImage::from_raw(width, height, rgb).ok_or_else(|| "failed to construct RgbImage".into())
}

/// Encode an `RgbImage` as JPEG with the requested quality (1..=100).
pub fn encode_jpeg(img: &RgbImage, quality: u8) -> Result<Vec<u8>, String> {
    let mut out = Cursor::new(Vec::new());
    let mut enc = JpegEncoder::new_with_quality(&mut out, quality.clamp(1, 100));
    enc.encode(img.as_raw(), img.width(), img.height(), image::ExtendedColorType::Rgb8)
        .map_err(|e| format!("jpeg encode failed: {e}"))?;
    Ok(out.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retina_and_multi_display_point_pixel_roundtrip() {
        let primary = DisplayGeometry {
            id: 1,
            origin_pt: [0.0, 0.0],
            width_pt: 1512.0,
            height_pt: 982.0,
            scale: 2.0,
        };
        let secondary = DisplayGeometry {
            id: 2,
            origin_pt: [-1920.0, 0.0],
            width_pt: 1920.0,
            height_pt: 1080.0,
            scale: 1.0,
        };
        assert_eq!(primary.pixel_size(), [3024, 1964]);
        assert_eq!(secondary.pixel_size(), [1920, 1080]);

        // Retina 2x mapping on primary display
        assert_eq!(primary.point_to_pixel(100.0, 50.0), (200, 100));
        let (pt_x, pt_y) = primary.pixel_to_point(200, 100);
        assert!((pt_x - 100.25).abs() < 1e-6);
        assert!((pt_y - 50.25).abs() < 1e-6);

        // Negative-origin secondary display mapping
        assert_eq!(secondary.point_to_pixel(-1920.0, 0.0), (0, 0));
        assert_eq!(secondary.point_to_pixel(-100.0, 200.0), (1820, 200));
        let (sx, sy) = secondary.pixel_to_point(1820, 200);
        assert!((sx - (-99.5)).abs() < 1e-6);
        assert!((sy - 200.5).abs() < 1e-6);

        // Display lookup across multi-display desktop
        let displays = [primary, secondary];
        assert_eq!(display_for_point(&displays, 10.0, 10.0).map(|d| d.id), Some(1));
        assert_eq!(display_for_point(&displays, -500.0, 100.0).map(|d| d.id), Some(2));
        assert_eq!(display_for_point(&displays, 5000.0, 100.0), None);
    }

    #[test]
    fn bounding_box_clamping_handles_out_of_bounds_and_empty_rects() {
        assert_eq!(clamp_pixel_rect([-10, -20, 50, 60], 100, 100), Some([0, 0, 40, 40]));
        assert_eq!(clamp_pixel_rect([80, 90, 50, 50], 100, 100), Some([80, 90, 20, 10]));
        assert_eq!(clamp_pixel_rect([120, 0, 30, 30], 100, 100), None);
        assert_eq!(clamp_pixel_rect([10, 10, 0, 20], 100, 100), None);
        assert_eq!(clamp_point(-50.0, 900.0, [0.0, 0.0, 1280.0, 800.0]), (0.0, 800.0));
    }

    #[test]
    fn private_mode_masking_blacks_out_pixels_outside_target_windows() {
        // 2x Retina frame: 200x100 logical points -> 400x200 physical pixels
        let mut img = RgbImage::from_pixel(400, 200, Rgb([200, 100, 50]));
        let region_pt = [0.0, 0.0, 200.0, 100.0];
        let keep = [[20.0, 10.0, 50.0, 30.0]]; // maps to [40..140, 20..80] in pixels

        mask_private_frame(&mut img, region_pt, &keep);

        // Outside target window: must be black
        assert_eq!(*img.get_pixel(0, 0), Rgb([0, 0, 0]));
        assert_eq!(*img.get_pixel(39, 20), Rgb([0, 0, 0]));
        assert_eq!(*img.get_pixel(140, 20), Rgb([0, 0, 0]));
        assert_eq!(*img.get_pixel(399, 199), Rgb([0, 0, 0]));

        // Inside target window: preserved
        assert_eq!(*img.get_pixel(40, 20), Rgb([200, 100, 50]));
        assert_eq!(*img.get_pixel(139, 79), Rgb([200, 100, 50]));
    }

    #[test]
    fn private_mode_masking_fails_closed_when_no_keep_rects() {
        let mut img = RgbImage::from_pixel(20, 20, Rgb([255, 255, 255]));
        mask_private_frame(&mut img, [0.0, 0.0, 20.0, 20.0], &[]);
        assert!(img.pixels().all(|p| *p == Rgb([0, 0, 0])));
    }

    #[test]
    fn bgra_conversion_and_jpeg_encoding_produce_valid_jpeg() {
        let bgra = vec![
            10, 20, 30, 255, 40, 50, 60, 255, // row 0 (2 px)
            70, 80, 90, 255, 100, 110, 120, 255, // row 1 (2 px)
        ];
        let img = bgra_to_rgb_image(&bgra, 2, 2, 8).unwrap();
        assert_eq!(*img.get_pixel(0, 0), Rgb([30, 20, 10]));
        assert_eq!(*img.get_pixel(1, 1), Rgb([120, 110, 100]));

        let jpeg = encode_jpeg(&img, 80).unwrap();
        // JPEG SOI marker 0xFF 0xD8 and EOI marker 0xFF 0xD9
        assert!(jpeg.len() > 4);
        assert_eq!(&jpeg[..2], &[0xFF, 0xD8]);
        assert_eq!(&jpeg[jpeg.len() - 2..], &[0xFF, 0xD9]);
    }
}

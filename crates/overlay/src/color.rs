//! Color primitives, Light/Dark Tandem-inspired theme palettes, and
//! premultiplied alpha blending utilities.

use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

/// An RGBA color with 8-bit non-premultiplied channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Color {
    /// Fully transparent black.
    pub const TRANSPARENT: Self = Self {
        r: 0,
        g: 0,
        b: 0,
        a: 0,
    };

    /// Opaque white.
    pub const WHITE: Self = Self {
        r: 255,
        g: 255,
        b: 255,
        a: 255,
    };

    /// Opaque black.
    pub const BLACK: Self = Self {
        r: 0,
        g: 0,
        b: 0,
        a: 255,
    };

    /// Construct an RGBA color.
    #[inline]
    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Construct an opaque RGB color (`a = 255`).
    #[inline]
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    /// Return a copy of this color with a replaced alpha channel.
    #[inline]
    pub const fn with_alpha(self, a: u8) -> Self {
        Self { a, ..self }
    }

    /// Multiply this color's alpha by `factor` (clamped to `[0.0, 1.0]`).
    #[inline]
    pub fn scale_alpha(self, factor: f32) -> Self {
        let clamped = factor.clamp(0.0, 1.0);
        let a = (f32::from(self.a) * clamped).round().clamp(0.0, 255.0) as u8;
        Self { a, ..self }
    }

    /// Convert to an `image::Rgba<u8>` pixel.
    #[inline]
    pub const fn to_pixel(self) -> Rgba<u8> {
        Rgba([self.r, self.g, self.b, self.a])
    }

    /// Construct from an `image::Rgba<u8>` pixel.
    #[inline]
    pub const fn from_pixel(px: Rgba<u8>) -> Self {
        let [r, g, b, a] = px.0;
        Self { r, g, b, a }
    }

    /// Parse `#RRGGBB` or `#RRGGBBAA` hex color strings.
    pub fn from_hex(s: &str) -> Option<Self> {
        let hex = s.strip_prefix('#')?;
        match hex.len() {
            6 => {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                Some(Self::rgb(r, g, b))
            }
            8 => {
                let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
                let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
                let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
                let a = u8::from_str_radix(&hex[6..8], 16).ok()?;
                Some(Self::rgba(r, g, b, a))
            }
            _ => None,
        }
    }
}

/// Overlay visual theme mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThemeMode {
    Light,
    #[default]
    Dark,
}

/// Tandem-inspired color palette for Light and Dark overlay themes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThemePalette {
    pub mode: ThemeMode,
    /// Primary highlight accent (warm amber/yellow).
    pub accent_amber: Color,
    /// Secondary bright yellow accent.
    pub accent_yellow: Color,
    /// Electric blue for primary actions, arrows, and active focus.
    pub electric_blue: Color,
    /// Emerald green for confirmations, success, and listening indicators.
    pub emerald: Color,
    /// Crimson red for warnings, emphasis, and high-priority callouts.
    pub crimson: Color,
    /// Additional named ink colors matching `freefall_lines::draw::COLORS`.
    pub orange: Color,
    pub mint: Color,
    pub teal: Color,
    pub cyan: Color,
    pub indigo: Color,
    pub purple: Color,
    pub pink: Color,
    pub brown: Color,
    pub gray: Color,
    pub white: Color,
    pub black: Color,
    /// Frosted companion pill surface fill.
    pub pill_surface: Color,
    /// Frosted companion pill border stroke.
    pub pill_border: Color,
    /// Primary text color inside the companion pill.
    pub pill_text: Color,
    /// Muted secondary text color inside the companion pill.
    pub pill_muted_text: Color,
    /// Label badge background.
    pub label_bg: Color,
    /// Label badge text.
    pub label_text: Color,
    /// Label badge border.
    pub label_border: Color,
    /// Answer/callout card surface.
    pub card_bg: Color,
    /// Answer/callout card text.
    pub card_text: Color,
    /// Answer/callout card border.
    pub card_border: Color,
    /// Virtual cursor fill.
    pub cursor_fill: Color,
    /// Virtual cursor contrasting outline.
    pub cursor_stroke: Color,
}

impl ThemePalette {
    /// Light theme palette with frosted light surfaces and crisp ink accents.
    pub const fn light() -> Self {
        Self {
            mode: ThemeMode::Light,
            accent_amber: Color::rgb(245, 158, 11),
            accent_yellow: Color::rgb(250, 204, 21),
            electric_blue: Color::rgb(37, 99, 235),
            emerald: Color::rgb(16, 185, 129),
            crimson: Color::rgb(225, 29, 72),
            orange: Color::rgb(249, 115, 22),
            mint: Color::rgb(52, 211, 153),
            teal: Color::rgb(20, 184, 166),
            cyan: Color::rgb(6, 182, 212),
            indigo: Color::rgb(79, 70, 229),
            purple: Color::rgb(147, 51, 234),
            pink: Color::rgb(236, 72, 153),
            brown: Color::rgb(146, 64, 14),
            gray: Color::rgb(100, 116, 139),
            white: Color::rgb(255, 255, 255),
            black: Color::rgb(15, 23, 42),
            pill_surface: Color::rgba(248, 250, 252, 232),
            pill_border: Color::rgba(148, 163, 184, 180),
            pill_text: Color::rgb(15, 23, 42),
            pill_muted_text: Color::rgb(71, 85, 105),
            label_bg: Color::rgba(255, 255, 255, 238),
            label_text: Color::rgb(15, 23, 42),
            label_border: Color::rgba(148, 163, 184, 200),
            card_bg: Color::rgba(255, 255, 255, 242),
            card_text: Color::rgb(15, 23, 42),
            card_border: Color::rgba(203, 213, 225, 220),
            cursor_fill: Color::rgb(37, 99, 235),
            cursor_stroke: Color::rgb(255, 255, 255),
        }
    }

    /// Dark theme palette with frosted obsidian surfaces and luminous ink accents.
    pub const fn dark() -> Self {
        Self {
            mode: ThemeMode::Dark,
            accent_amber: Color::rgb(251, 191, 36),
            accent_yellow: Color::rgb(253, 224, 71),
            electric_blue: Color::rgb(59, 130, 246),
            emerald: Color::rgb(52, 211, 153),
            crimson: Color::rgb(244, 63, 94),
            orange: Color::rgb(251, 146, 60),
            mint: Color::rgb(110, 231, 183),
            teal: Color::rgb(45, 212, 191),
            cyan: Color::rgb(34, 211, 238),
            indigo: Color::rgb(129, 140, 248),
            purple: Color::rgb(192, 132, 252),
            pink: Color::rgb(244, 114, 182),
            brown: Color::rgb(180, 83, 9),
            gray: Color::rgb(148, 163, 184),
            white: Color::rgb(248, 250, 252),
            black: Color::rgb(15, 23, 42),
            pill_surface: Color::rgba(17, 24, 39, 228),
            pill_border: Color::rgba(71, 85, 105, 180),
            pill_text: Color::rgb(248, 250, 252),
            pill_muted_text: Color::rgb(148, 163, 184),
            label_bg: Color::rgba(15, 23, 42, 234),
            label_text: Color::rgb(248, 250, 252),
            label_border: Color::rgba(71, 85, 105, 195),
            card_bg: Color::rgba(17, 24, 39, 240),
            card_text: Color::rgb(248, 250, 252),
            card_border: Color::rgba(71, 85, 105, 210),
            cursor_fill: Color::rgb(59, 130, 246),
            cursor_stroke: Color::rgb(248, 250, 252),
        }
    }

    /// Return the palette for a given `ThemeMode`.
    pub const fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Light => Self::light(),
            ThemeMode::Dark => Self::dark(),
        }
    }

    /// Resolve a `freefall_lines::draw` color name or `#RRGGBB`/`#RRGGBBAA` hex string.
    pub fn resolve_color(&self, spec: &str) -> Option<Color> {
        let lower = spec.trim().to_ascii_lowercase();
        if lower.starts_with('#') {
            return Color::from_hex(&lower);
        }
        Some(match lower.as_str() {
            "red" | "crimson" => self.crimson,
            "orange" => self.orange,
            "amber" | "accent" => self.accent_amber,
            "yellow" => self.accent_yellow,
            "green" | "emerald" => self.emerald,
            "mint" => self.mint,
            "teal" => self.teal,
            "cyan" => self.cyan,
            "blue" => self.electric_blue,
            "indigo" => self.indigo,
            "purple" => self.purple,
            "pink" => self.pink,
            "brown" => self.brown,
            "gray" | "grey" => self.gray,
            "white" => self.white,
            "black" => self.black,
            _ => return None,
        })
    }
}

/// Premultiplied Porter-Duff `source-over` blending of `src` over `dst`.
#[inline]
pub fn blend_over(dst: [u8; 4], src: Color) -> [u8; 4] {
    if src.a == 0 {
        return dst;
    }
    if src.a == 255 || dst[3] == 0 {
        return [src.r, src.g, src.b, src.a];
    }

    let sa = f32::from(src.a) / 255.0;
    let da = f32::from(dst[3]) / 255.0;
    let inv_sa = 1.0 - sa;
    let out_a = sa + da * inv_sa;

    if out_a <= 1e-6 {
        return [0, 0, 0, 0];
    }

    let premul_r = f32::from(src.r) * sa + f32::from(dst[0]) * da * inv_sa;
    let premul_g = f32::from(src.g) * sa + f32::from(dst[1]) * da * inv_sa;
    let premul_b = f32::from(src.b) * sa + f32::from(dst[2]) * da * inv_sa;

    let out_r = (premul_r / out_a).round().clamp(0.0, 255.0) as u8;
    let out_g = (premul_g / out_a).round().clamp(0.0, 255.0) as u8;
    let out_b = (premul_b / out_a).round().clamp(0.0, 255.0) as u8;
    let out_a_u8 = (out_a * 255.0).round().clamp(0.0, 255.0) as u8;

    [out_r, out_g, out_b, out_a_u8]
}

/// Blend `color` with an anti-aliasing `coverage` in `[0.0, 1.0]` into `img` at `(x, y)`.
/// Safely ignores out-of-bounds coordinates.
#[inline]
pub fn blend_pixel(img: &mut RgbaImage, x: i32, y: i32, color: Color, coverage: f32) {
    if x < 0 || y < 0 || coverage <= 0.0 {
        return;
    }
    let (ux, uy) = (x as u32, y as u32);
    if ux >= img.width() || uy >= img.height() {
        return;
    }
    let eff = color.scale_alpha(coverage);
    if eff.a == 0 {
        return;
    }
    let dst = img.get_pixel(ux, uy).0;
    img.put_pixel(ux, uy, Rgba(blend_over(dst, eff)));
}

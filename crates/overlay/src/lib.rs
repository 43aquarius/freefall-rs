//! Pure-Rust Guide-mode overlay, ink annotation, and companion pill renderer.
//!
//! Combines `freefall-lines`'s Guide/Draw command set with a click-through
//! ink & frosted pill renderer that runs headlessly on Linux, Windows, and macOS
//! with zero C or GUI system dependencies.

pub mod color;
pub mod primitives;
pub mod renderer;
pub mod scene;

pub use color::{Color, ThemeMode, ThemePalette, blend_over, blend_pixel};
pub use renderer::{DrawAction, OverlayError, OverlayRenderer, apply_command, apply_draw_line, command_to_draw_action};
pub use scene::{
    Annotation, AnnotationKind, CompanionPill, CompanionState, HitRegionKind, HitTestRegion, LifecyclePhase,
    MAX_STROKES, OverlayScene, PillPosition, Rect, TimingConfig, VirtualCursor,
};

#[cfg(test)]
mod tests {
    use image::{ImageFormat, Rgba, RgbaImage};

    use super::*;

    fn count_nonzero_alpha(img: &RgbaImage) -> usize {
        img.pixels().filter(|p| p.0[3] > 0).count()
    }

    fn count_pixels_in_rect(img: &RgbaImage, rect: Rect) -> usize {
        let mut count = 0;
        let x0 = rect.x.max(0) as u32;
        let y0 = rect.y.max(0) as u32;
        let x1 = ((rect.x as i64 + rect.w as i64).max(0) as u32).min(img.width());
        let y1 = ((rect.y as i64 + rect.h as i64).max(0) as u32).min(img.height());
        for y in y0..y1 {
            for x in x0..x1 {
                if img.get_pixel(x, y).0[3] > 0 {
                    count += 1;
                }
            }
        }
        count
    }

    #[test]
    fn color_hex_and_premultiplied_blending() {
        assert_eq!(Color::from_hex("#ff8040"), Some(Color::rgb(255, 128, 64)));
        assert_eq!(Color::from_hex("#10203080"), Some(Color::rgba(16, 32, 48, 128)));
        assert_eq!(Color::from_hex("invalid"), None);

        // 50% red over opaque blue -> purple-ish opaque pixel
        let out = blend_over([0, 0, 255, 255], Color::rgba(255, 0, 0, 128));
        assert_eq!(out[3], 255);
        assert!(out[0] >= 126 && out[0] <= 130);
        assert_eq!(out[1], 0);
        assert!(out[2] >= 125 && out[2] <= 129);

        // Translucent over transparent preserves source color
        let over_clear = blend_over([0, 0, 0, 0], Color::rgba(50, 100, 150, 90));
        assert_eq!(over_clear, [50, 100, 150, 90]);
    }

    #[test]
    fn renders_arrows_boxes_circles_underlines_and_labels() {
        let renderer = OverlayRenderer::new();
        let mut scene = OverlayScene::new(400, 300);
        scene.pill.visible = false;
        let now = 500; // inside Dwell phase

        // Arrow
        scene.add(
            Annotation::new(
                AnnotationKind::Arrow {
                    x1: 20.0,
                    y1: 20.0,
                    x2: 120.0,
                    y2: 80.0,
                    label: Some("Click".into()),
                    straight: true,
                },
                0,
            )
            .with_color(scene.palette().electric_blue),
        );
        // Box
        scene.add(
            Annotation::new(
                AnnotationKind::Box {
                    x: 150.0,
                    y: 30.0,
                    w: 100.0,
                    h: 60.0,
                    radius: 8.0,
                    label: None,
                },
                0,
            )
            .with_color(scene.palette().accent_amber),
        );
        // Circle
        scene.add(
            Annotation::new(
                AnnotationKind::Circle {
                    x: 320.0,
                    y: 70.0,
                    r: 28.0,
                    label: None,
                },
                0,
            )
            .with_color(scene.palette().crimson),
        );
        // Underline
        scene.add(
            Annotation::new(
                AnnotationKind::Underline {
                    x: 30.0,
                    y: 180.0,
                    w: 140.0,
                    wavy: true,
                },
                0,
            )
            .with_color(scene.palette().emerald),
        );
        // Label
        scene.add(Annotation::new(
            AnnotationKind::Label {
                x: 200.0,
                y: 170.0,
                text: "Save File".into(),
            },
            0,
        ));
        // Virtual cursor
        let mut cursor = VirtualCursor::new(340.0, 210.0);
        cursor.clicking = true;
        scene.set_cursor(Some(cursor));

        let img = renderer.render_rgba(&scene, now);
        assert_eq!(img.dimensions(), (400, 300));

        // Verify each primitive produced visible RGBA pixels in its region
        assert!(count_pixels_in_rect(&img, Rect::new(15, 15, 115, 75)) > 150, "arrow pixels");
        assert!(count_pixels_in_rect(&img, Rect::new(145, 25, 110, 70)) > 200, "box pixels");
        assert!(count_pixels_in_rect(&img, Rect::new(285, 35, 70, 70)) > 200, "circle pixels");
        assert!(count_pixels_in_rect(&img, Rect::new(25, 170, 150, 20)) > 150, "underline pixels");
        assert!(count_pixels_in_rect(&img, Rect::new(198, 168, 140, 30)) > 400, "label pixels");
        assert!(count_pixels_in_rect(&img, Rect::new(325, 195, 36, 40)) > 100, "cursor pixels");

        // Unoccupied corner remains completely transparent
        assert_eq!(img.get_pixel(5, 290).0[3], 0);
    }

    #[test]
    fn renders_all_companion_pill_states_in_light_and_dark() {
        let renderer = OverlayRenderer::new();
        let states = [
            CompanionState::Idle,
            CompanionState::Listening,
            CompanionState::Thinking,
            CompanionState::Acting,
            CompanionState::Confirming,
            CompanionState::Guide,
        ];

        for theme in [ThemeMode::Light, ThemeMode::Dark] {
            let palette = ThemePalette::for_mode(theme);
            for state in states {
                let mut scene = OverlayScene::new(480, 200);
                scene.set_theme(theme);
                scene.set_companion_state(state, None);

                let pill_rect = scene.pill.compute_rect(scene.width, scene.height);
                let img = renderer.render_rgba(&scene, 0);

                // Pill interior must be painted
                assert!(count_pixels_in_rect(&img, pill_rect) > 1000);

                // State indicator dot center should match state accent color
                let dot_x = (pill_rect.x + 18) as u32;
                let dot_y = (pill_rect.y + (pill_rect.h as i32) / 2) as u32;
                let dot_px = img.get_pixel(dot_x, dot_y).0;
                let expected = state.accent_color(&palette);
                assert_eq!(
                    (dot_px[0], dot_px[1], dot_px[2]),
                    (expected.r, expected.g, expected.b),
                    "dot color mismatch for {state:?} in {theme:?}"
                );
            }
        }
    }

    #[test]
    fn scene_fade_expiry_lifecycle_and_stroke_cap() {
        let timing = TimingConfig {
            fade_in_ms: 200,
            dwell_ms: 1000,
            fade_out_ms: 400,
        };
        let ann = Annotation::new(
            AnnotationKind::Circle {
                x: 50.0,
                y: 50.0,
                r: 20.0,
                label: None,
            },
            1000,
        )
        .with_timing(timing);

        assert_eq!(ann.phase_at(1000), LifecyclePhase::FadeIn);
        assert!((ann.opacity_at(1000) - 0.0).abs() < 1e-4);
        assert!((ann.opacity_at(1100) - 0.5).abs() < 1e-4);
        assert_eq!(ann.phase_at(1200), LifecyclePhase::Dwell);
        assert!((ann.opacity_at(1500) - 1.0).abs() < 1e-4);
        assert_eq!(ann.phase_at(2200), LifecyclePhase::FadeOut);
        assert!((ann.opacity_at(2400) - 0.5).abs() < 1e-4);
        assert_eq!(ann.phase_at(2600), LifecyclePhase::Expired);
        assert!(ann.is_expired(2600));

        // Kept annotation never expires
        let kept = ann.clone().with_keep(true);
        assert_eq!(kept.phase_at(999_999), LifecyclePhase::Dwell);
        assert!(!kept.is_expired(999_999));

        // Max stroke cap = 6
        let mut scene = OverlayScene::new(300, 300);
        assert_eq!(scene.max_strokes, MAX_STROKES);
        assert_eq!(MAX_STROKES, 6);
        for i in 0..9 {
            scene.add(
                Annotation::new(
                    AnnotationKind::Line {
                        x1: 10.0,
                        y1: (i * 20) as f32,
                        x2: 100.0,
                        y2: (i * 20) as f32,
                    },
                    1000,
                )
                .with_id(format!("s{i}"))
                .with_timing(timing),
            );
        }
        assert_eq!(scene.annotations.len(), 6);
        assert_eq!(scene.annotations[0].id.as_deref(), Some("s3"));

        // Tick prunes expired annotations
        scene.tick(2600);
        assert!(scene.annotations.is_empty());

        // Clear & replace
        scene.replace(vec![
            Annotation::new(
                AnnotationKind::Underline {
                    x: 10.0,
                    y: 20.0,
                    w: 80.0,
                    wavy: false,
                },
                0,
            ),
            Annotation::new(
                AnnotationKind::Halo {
                    x: 30.0,
                    y: 30.0,
                    w: 40.0,
                    h: 40.0,
                    spread: 10.0,
                },
                0,
            ),
        ]);
        assert_eq!(scene.annotations.len(), 2);
        scene.clear();
        assert!(scene.annotations.is_empty());
    }

    #[test]
    fn click_through_hit_testing_reports_only_interactive_regions() {
        let mut scene = OverlayScene::new(800, 600);
        scene.add(Annotation::new(
            AnnotationKind::Box {
                x: 100.0,
                y: 200.0,
                w: 120.0,
                h: 80.0,
                radius: 6.0,
                label: None,
            },
            0,
        ));
        let pill_rect = scene.pill.compute_rect(scene.width, scene.height);

        // Inside companion pill is NOT click-through
        assert!(!scene.is_click_through(pill_rect.x + 10, pill_rect.y + 10, 100));
        // Ink box IS click-through
        assert!(scene.is_click_through(150, 240, 100));
        // Empty desktop IS click-through
        assert!(scene.is_click_through(700, 500, 100));

        let regions = scene.hit_test_regions(100);
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].kind, HitRegionKind::CompanionPill);
    }

    #[test]
    fn alpha_compositing_and_png_jpeg_roundtrip() {
        let renderer = OverlayRenderer::new();
        let base = RgbaImage::from_pixel(320, 240, Rgba([40, 80, 120, 255]));
        let mut scene = OverlayScene::new(320, 240);
        scene.set_companion_state(CompanionState::Guide, Some("Click Submit".into()));
        scene.add(
            Annotation::new(
                AnnotationKind::Highlight {
                    x: 40.0,
                    y: 100.0,
                    w: 120.0,
                    h: 50.0,
                    label: Some("Submit".into()),
                },
                0,
            )
            .with_color(scene.palette().accent_yellow),
        );

        let composited = renderer.composite_over_rgba(&base, &scene, 500);
        // Untouched corner keeps exact base screenshot color
        assert_eq!(composited.get_pixel(5, 235).0, [40, 80, 120, 255]);
        // Highlight interior is alpha-blended (brighter/warmer than base)
        let hl_px = composited.get_pixel(100, 125).0;
        assert!(hl_px[0] > 40 && hl_px[1] > 80);
        assert_eq!(hl_px[3], 255);

        // PNG roundtrip
        let overlay_rgba = renderer.render_rgba(&scene, 500);
        let png_bytes = renderer.encode_png(&overlay_rgba).expect("encode png");
        let decoded_png = image::load_from_memory_with_format(&png_bytes, ImageFormat::Png)
            .expect("decode png")
            .to_rgba8();
        assert_eq!(decoded_png.dimensions(), (320, 240));
        assert_eq!(count_nonzero_alpha(&decoded_png), count_nonzero_alpha(&overlay_rgba));

        // JPEG roundtrip & composite_over_jpeg
        let base_jpeg = renderer.encode_jpeg(&base, 90).expect("encode base jpeg");
        let out_jpeg = renderer
            .composite_over_jpeg(&base_jpeg, &scene, 500, 88)
            .expect("composite over jpeg");
        let decoded_jpeg = image::load_from_memory_with_format(&out_jpeg, ImageFormat::Jpeg)
            .expect("decode composited jpeg")
            .to_rgba8();
        assert_eq!(decoded_jpeg.dimensions(), (320, 240));
        let jpg_hl = decoded_jpeg.get_pixel(100, 125).0;
        assert!(jpg_hl[0] > 60, "expected yellow highlight blended onto JPEG, got {jpg_hl:?}");
    }

    #[test]
    fn applies_freefall_lines_draw_commands_directly() {
        let renderer = OverlayRenderer::new();
        let mut scene = OverlayScene::new(1000, 1000);
        scene.pill.visible = false;

        apply_draw_line(&mut scene, r#"box 100 100 200 120 "Target" @b1 color=yellow"#, 0).unwrap();
        apply_draw_line(&mut scene, r#"arrow 50 50 180 140 color=blue straight"#, 0).unwrap();
        apply_draw_line(&mut scene, r#"circle 600 400 80 color=red"#, 0).unwrap();
        apply_draw_line(&mut scene, r#"step 1 700 200 "Open""#, 0).unwrap();
        apply_draw_line(&mut scene, r#"marker 100 700 150 0 0 40 color=green"#, 0).unwrap();
        apply_draw_line(&mut scene, r#"answer "Press Enter to confirm""#, 0).unwrap();

        assert_eq!(scene.annotations.len(), 6);
        let img = renderer.render_rgba(&scene, 500);
        assert!(count_nonzero_alpha(&img) > 5000);

        // Erase by id
        apply_draw_line(&mut scene, "erase @b1", 100).unwrap();
        assert_eq!(scene.annotations.len(), 5);

        // Clear all
        apply_draw_line(&mut scene, "clear", 200).unwrap();
        assert!(scene.annotations.is_empty());
    }

    #[test]
    fn wu_hairline_curved_arrow_ellipse_and_fade_alpha_progression() {
        let mut canvas = RgbaImage::from_pixel(120, 120, Rgba([0, 0, 0, 0]));
        primitives::draw_line_wu(&mut canvas, 10.0, 10.0, 100.0, 45.0, Color::rgb(255, 200, 0));
        // Anti-aliased Xiaolin Wu line should produce partial alpha edge pixels
        let partial_alpha = canvas.pixels().filter(|p| p.0[3] > 0 && p.0[3] < 255).count();
        assert!(partial_alpha > 20, "expected AA edge pixels from Xiaolin Wu line");

        let renderer = OverlayRenderer::new();
        let timing = TimingConfig {
            fade_in_ms: 200,
            dwell_ms: 600,
            fade_out_ms: 200,
        };
        let mut scene = OverlayScene::new(240, 180);
        scene.pill.visible = false;
        scene.add(
            Annotation::new(
                AnnotationKind::Arrow {
                    x1: 20.0,
                    y1: 20.0,
                    x2: 180.0,
                    y2: 120.0,
                    label: None,
                    straight: false,
                },
                0,
            )
            .with_timing(timing),
        );
        scene.add(
            Annotation::new(
                AnnotationKind::Ellipse {
                    x: 40.0,
                    y: 40.0,
                    w: 140.0,
                    h: 80.0,
                    label: None,
                },
                0,
            )
            .with_timing(timing),
        );

        let img_mid_fade_in = renderer.render_rgba(&scene, 100);
        let img_dwell = renderer.render_rgba(&scene, 400);
        let img_expired = renderer.render_rgba(&scene, 1100);

        let sum_alpha = |im: &RgbaImage| -> u64 { im.pixels().map(|p| u64::from(p.0[3])).sum() };
        assert!(sum_alpha(&img_mid_fade_in) > 0);
        assert!(sum_alpha(&img_dwell) > sum_alpha(&img_mid_fade_in));
        assert_eq!(sum_alpha(&img_expired), 0);
    }

    #[test]
    fn erase_in_rect_and_element_command_conversion() {
        let mut scene = OverlayScene::new(640, 480);
        scene.pill.visible = false;
        scene.add(Annotation::new(
            AnnotationKind::Box {
                x: 20.0,
                y: 20.0,
                w: 60.0,
                h: 40.0,
                radius: 4.0,
                label: None,
            },
            0,
        ));
        scene.add(Annotation::new(
            AnnotationKind::Box {
                x: 400.0,
                y: 300.0,
                w: 80.0,
                h: 50.0,
                radius: 4.0,
                label: None,
            },
            0,
        ));
        let removed = scene.erase_in_rect(Rect::new(0, 0, 100, 100));
        assert_eq!(removed, 1);
        assert_eq!(scene.annotations.len(), 1);

        // Element-based command (el_box) with bbox
        let mut args = serde_json::Map::new();
        args.insert("el".into(), serde_json::json!(3));
        args.insert("element".into(), serde_json::json!({"x": 120, "y": 80, "w": 90, "h": 36}));
        args.insert("label".into(), serde_json::json!("Search"));
        args.insert("color".into(), serde_json::json!("#22c55e"));
        let cmd = freefall_lines::Command::new("el_box", args, r#"box #3 "Search""#, 0);
        apply_command(&mut scene, &cmd, 50).expect("apply el_box");
        assert_eq!(scene.annotations.len(), 2);
        assert_eq!(scene.annotations[1].color, Some(Color::rgb(0x22, 0xc5, 0x5e)));
    }
}

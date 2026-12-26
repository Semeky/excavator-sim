//! Dependency-free FPS counter and a small bitmap overlay rendered in the top-left corner.

use bytemuck::{Pod, Zeroable};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

pub const FPS_UPDATE_INTERVAL: Duration = Duration::from_millis(500);
const FPS_RESET_AFTER: Duration = Duration::from_secs(1);

/// A screen-space vertex shared with `src/shaders/ui.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct UiVertex {
    pub position: [f32; 2],
    pub color: [f32; 4],
}

/// Counts rendered frames in wall-clock windows and exposes the latest rounded FPS.
#[derive(Debug, Default)]
pub struct FpsCounter {
    last_frame: Option<Instant>,
    window_start: Option<Instant>,
    frames_in_window: u32,
    displayed: Option<u32>,
}

impl FpsCounter {
    /// Records one presented frame. Returns the value that should currently be displayed.
    ///
    /// The first frame starts a measurement window without counting itself. A gap longer than
    /// one second (minimized/occluded window or debugger pause) resets the overlay to `--`
    /// instead of reporting a misleadingly low FPS.
    pub fn record_frame(&mut self, now: Instant) -> Option<u32> {
        if let Some(last_frame) = self.last_frame {
            if now.saturating_duration_since(last_frame) >= FPS_RESET_AFTER {
                self.window_start = Some(now);
                self.frames_in_window = 0;
                self.displayed = None;
            }
        }
        self.last_frame = Some(now);

        let Some(window_start) = self.window_start else {
            self.window_start = Some(now);
            self.frames_in_window = 0;
            return self.displayed;
        };

        self.frames_in_window = self.frames_in_window.saturating_add(1);
        let elapsed = now.saturating_duration_since(window_start);
        if elapsed >= FPS_UPDATE_INTERVAL {
            let frames_per_second = f64::from(self.frames_in_window) / elapsed.as_secs_f64();
            self.displayed = Some((frames_per_second.round() as u32).max(1));
            self.window_start = Some(now);
            self.frames_in_window = 0;
        }
        self.displayed
    }
}

pub fn format_fps(fps: Option<u32>) -> String {
    let mut text = String::with_capacity(12);
    text.push_str("FPS: ");
    match fps {
        Some(fps) => {
            // Writing to a String is infallible; ignore the unused formatting result.
            let _ = write!(text, "{fps}");
        }
        None => text.push_str("--"),
    }
    text
}

/// Builds pixels for the FPS label in normalized device coordinates, anchored top-left.
///
/// `scale_factor` is the window's DPI scale, so the glyphs keep a constant logical size.
/// The glyphs are drawn without alpha blending: a dark offset copy sits below the foreground.
pub fn build_fps_vertices(
    fps: Option<u32>,
    width: u32,
    height: u32,
    scale_factor: f64,
    text_color: [f32; 4],
    shadow_color: [f32; 4],
) -> Vec<UiVertex> {
    if width == 0 || height == 0 {
        return Vec::new();
    }

    let text = format_fps(fps);
    let mut vertices = Vec::with_capacity(text.len() * 96);
    let logical_scale = (scale_factor as f32).max(0.5);
    let pixel = (2.0 * logical_scale).round().max(1.0);
    let margin = (18.0 * logical_scale).round().max(8.0);
    let shadow_offset = (pixel * 0.75).round().max(1.0);
    let width = width as f32;
    let height = height as f32;

    append_text(
        &mut vertices,
        &text,
        margin + shadow_offset,
        margin + shadow_offset,
        pixel,
        width,
        height,
        shadow_color,
    );
    append_text(
        &mut vertices,
        &text,
        margin,
        margin,
        pixel,
        width,
        height,
        text_color,
    );
    vertices
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn append_text(
    vertices: &mut Vec<UiVertex>,
    text: &str,
    origin_x: f32,
    origin_y: f32,
    pixel: f32,
    width: f32,
    height: f32,
    color: [f32; 4],
) {
    const ADVANCE_COLUMNS: f32 = 6.0;
    for (character_index, character) in text.chars().enumerate() {
        let Some(glyph) = glyph(character) else {
            continue;
        };
        let glyph_x = origin_x + character_index as f32 * ADVANCE_COLUMNS * pixel;
        for (row, bits) in glyph.into_iter().enumerate() {
            // Merge horizontally adjacent lit pixels of one glyph row into a single quad.
            // This draws exactly the same bitmap while keeping the vertex count low enough
            // for the much larger editor panel.
            let mut column = 0_usize;
            while column < 5 {
                if bits & (1 << (4 - column)) == 0 {
                    column += 1;
                    continue;
                }
                let start = column;
                while column < 5 && bits & (1 << (4 - column)) != 0 {
                    column += 1;
                }
                let x0 = glyph_x + start as f32 * pixel;
                let x1 = glyph_x + column as f32 * pixel;
                let y0 = origin_y + row as f32 * pixel;
                append_rectangle(vertices, x0, y0, x1, y0 + pixel, width, height, color);
            }
        }
    }
}

/// Width of `text` in pixels for the 5x7 bitmap font at the given glyph-pixel size.
pub(crate) fn text_width(text: &str, pixel: f32) -> f32 {
    let characters = text.chars().count();
    if characters == 0 {
        0.0
    } else {
        (characters as f32 * 6.0 - 1.0) * pixel
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn append_rectangle(
    vertices: &mut Vec<UiVertex>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    width: f32,
    height: f32,
    color: [f32; 4],
) {
    let left = 2.0 * x0 / width - 1.0;
    let right = 2.0 * x1 / width - 1.0;
    let top = 1.0 - 2.0 * y0 / height;
    let bottom = 1.0 - 2.0 * y1 / height;
    let corners = [
        UiVertex {
            position: [left, bottom],
            color,
        },
        UiVertex {
            position: [right, bottom],
            color,
        },
        UiVertex {
            position: [right, top],
            color,
        },
        UiVertex {
            position: [left, bottom],
            color,
        },
        UiVertex {
            position: [right, top],
            color,
        },
        UiVertex {
            position: [left, top],
            color,
        },
    ];
    vertices.extend_from_slice(&corners);
}

/// Seven rows of five bits per glyph, most significant bit is the leftmost pixel.
pub(crate) fn glyph(character: char) -> Option<[u8; 7]> {
    let rows = match character {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x0C, 0x04, 0x08],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '\\' => [0x10, 0x08, 0x08, 0x04, 0x02, 0x02, 0x01],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '*' => [0x00, 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '<' => [0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02],
        '>' => [0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        ' ' => [0x00; 7],
        _ => return None,
    };
    Some(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fps_counter_reports_sixty_for_sixty_frames_in_half_a_second() {
        let start = Instant::now();
        let mut counter = FpsCounter::default();
        assert_eq!(counter.record_frame(start), None);

        let mut latest = None;
        for frame in 1..=30 {
            latest = counter.record_frame(start + Duration::from_secs_f64(f64::from(frame) / 60.0));
        }

        assert_eq!(latest, Some(60));
        assert_eq!(counter.displayed, Some(60));
    }

    #[test]
    fn fps_counter_supports_high_refresh_rates() {
        let start = Instant::now();
        let mut counter = FpsCounter::default();
        assert_eq!(counter.record_frame(start), None);

        let mut latest = None;
        for frame in 1..=120 {
            latest =
                counter.record_frame(start + Duration::from_secs_f64(f64::from(frame) / 240.0));
        }

        assert_eq!(latest, Some(240));
    }

    #[test]
    fn a_long_pause_clears_the_displayed_fps() {
        let start = Instant::now();
        let mut counter = FpsCounter::default();
        counter.record_frame(start);
        for frame in 1..=30 {
            counter.record_frame(start + Duration::from_secs_f64(f64::from(frame) / 60.0));
        }
        assert!(counter.displayed.is_some());

        let after_pause = counter.record_frame(start + Duration::from_secs(5));

        assert_eq!(after_pause, None);
        assert_eq!(counter.displayed, None);
    }

    #[test]
    fn every_overlay_character_has_a_glyph() {
        for character in "FPS: 0123456789-ABCDEFGHIJKLMNOPQRSTUVWXYZ./+(),%|=_<>".chars() {
            assert!(
                glyph(character).is_some(),
                "missing glyph for {character:?}"
            );
        }
        assert!(glyph('\u{2603}').is_none());
    }

    #[test]
    fn text_width_matches_the_bitmap_advance() {
        assert_eq!(text_width("", 2.0), 0.0);
        assert_eq!(text_width("A", 2.0), 10.0);
        assert_eq!(text_width("AB", 2.0), 22.0);
        assert_eq!(text_width("FPS: 60", 2.0), (7.0 * 6.0 - 1.0) * 2.0);
    }

    #[test]
    fn overlay_is_built_from_triangles_and_anchors_to_the_top_left() {
        let vertices = build_fps_vertices(
            Some(60),
            1280,
            720,
            1.0,
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        );

        assert!(!vertices.is_empty());
        assert_eq!(vertices.len() % 6, 0);
        assert!(vertices
            .iter()
            .all(|vertex| vertex.position[0].is_finite() && vertex.position[1].is_finite()));
        assert!(vertices.iter().all(|vertex| vertex.position[0] < -0.8));
        assert!(vertices.iter().all(|vertex| vertex.position[1] > 0.8));
        assert_eq!(std::mem::size_of::<UiVertex>(), 24);
    }

    #[test]
    fn zero_sized_target_produces_no_overlay_geometry() {
        let vertices = build_fps_vertices(None, 0, 720, 1.0, [1.0; 4], [0.0; 4]);
        assert!(vertices.is_empty());
        assert_eq!(format_fps(None), "FPS: --");
        assert_eq!(format_fps(Some(144)), "FPS: 144");
    }
}

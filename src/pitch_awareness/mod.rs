// pitch_awareness/mod.rs — Automatic pitch and field-area inference

mod lines;

use crate::pitch_mapping::{
    CalibrationBasis, CalibrationMode, HomographyCalibration, Point2D, PITCH_LENGTH, PITCH_WIDTH,
};
use crate::video_processor::VideoFrame;
use image::RgbImage;
use serde::{Deserialize, Serialize};

const MIN_TACTICAL_PLAYER_COUNT: usize = 8;
const MIN_TACTICAL_SPREAD_X: f32 = 0.35;
const MIN_TACTICAL_SPREAD_Y: f32 = 0.22;

/// Automatically inferred scene understanding for a clip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneAwareness {
    pub frame_width: u32,
    pub frame_height: u32,
    pub field_mask_ratio: f32,
    pub line_ratio: f32,
    pub confidence: f32,
    pub visible_width_ratio: f32,
    pub visible_height_ratio: f32,
    pub touchline_top_y: f32,
    pub touchline_bottom_y: f32,
    pub left_edge_top_x: f32,
    pub left_edge_bottom_x: f32,
    pub right_edge_top_x: f32,
    pub right_edge_bottom_x: f32,
    pub center_line_x: f32,
    pub goal_side_hint: GoalSideHint,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RelevantSegment {
    pub start_idx: usize,
    pub end_idx: usize,
    pub start_secs: f64,
    pub end_secs: f64,
    pub avg_confidence: f32,
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PitchTrimSuggestion {
    pub segments: Vec<RelevantSegment>,
    pub representative_scene: Option<SceneAwareness>,
    pub kept_frames: usize,
    pub kept_duration_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameRelevance {
    pub frame_index: u64,
    pub timestamp_secs: f64,
    pub score: f32,
    pub keep: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GoalSideHint {
    Left,
    Right,
    Unknown,
}

impl std::fmt::Display for GoalSideHint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GoalSideHint::Left => write!(f, "Left"),
            GoalSideHint::Right => write!(f, "Right"),
            GoalSideHint::Unknown => write!(f, "Unknown"),
        }
    }
}

/// Infer pitch geometry from a broadcast frame using grass segmentation and white-line cues.
pub fn infer_scene_awareness(frame: &VideoFrame) -> Option<SceneAwareness> {
    let image = &frame.image;
    let width = image.width() as usize;
    let height = image.height() as usize;
    if width < 64 || height < 64 {
        return None;
    }

    let row_green_counts: Vec<usize> = (0..height)
        .map(|y| {
            (0..width)
                .filter(|&x| is_pitch_green(image.get_pixel(x as u32, y as u32).0))
                .count()
        })
        .collect();

    let min_green_per_row = (width as f32 * 0.18) as usize;
    let top_y = row_green_counts
        .iter()
        .position(|&count| count >= min_green_per_row)?;
    let bottom_y = row_green_counts
        .iter()
        .rposition(|&count| count >= min_green_per_row)?;
    if bottom_y <= top_y + height / 8 {
        return None;
    }

    let sample_rows = [
        top_y,
        top_y + (bottom_y - top_y) / 4,
        top_y + (bottom_y - top_y) / 2,
        top_y + (bottom_y - top_y) * 3 / 4,
        bottom_y,
    ];

    let mut left_edges = Vec::new();
    let mut right_edges = Vec::new();
    let mut green_pixels = 0usize;
    let mut line_pixels = 0usize;

    for &row in &sample_rows {
        let (left, right, count, row_line_pixels) = row_edges(image, row)?;
        left_edges.push(left);
        right_edges.push(right);
        green_pixels += count;
        line_pixels += row_line_pixels;
    }

    let left_edge_top_x = average(&left_edges[..2]);
    let left_edge_bottom_x = average(&left_edges[left_edges.len() - 2..]);
    let right_edge_top_x = average(&right_edges[..2]);
    let right_edge_bottom_x = average(&right_edges[right_edges.len() - 2..]);
    let center_line_x = detect_center_line_x(
        image,
        top_y,
        bottom_y,
        left_edge_bottom_x,
        right_edge_bottom_x,
    )
    .unwrap_or((left_edge_bottom_x + right_edge_bottom_x) / 2.0);

    let field_height = (bottom_y - top_y + 1) as f32;
    let field_width_top = (right_edge_top_x - left_edge_top_x).max(1.0);
    let field_width_bottom = (right_edge_bottom_x - left_edge_bottom_x).max(1.0);
    let field_mask_ratio = green_pixels as f32 / (width * sample_rows.len()) as f32;
    let line_ratio = line_pixels as f32 / (green_pixels.max(1)) as f32;
    let perspective_ratio = (field_width_bottom / field_width_top).clamp(0.0, 4.0);
    let perspective_score = if perspective_ratio > 0.65 && perspective_ratio < 3.2 {
        1.0
    } else {
        0.4
    };
    let confidence =
        (field_mask_ratio * 0.55 + (line_ratio * 8.0).min(0.3) + perspective_score * 0.15)
            .clamp(0.0, 1.0);
    let goal_side_hint = infer_goal_side(
        left_edge_bottom_x,
        right_edge_bottom_x,
        field_width_bottom,
        width as f32,
    );

    if field_height < height as f32 * 0.2 || field_width_bottom < width as f32 * 0.25 {
        return None;
    }

    Some(SceneAwareness {
        frame_width: width as u32,
        frame_height: height as u32,
        field_mask_ratio,
        line_ratio,
        confidence,
        visible_width_ratio: (field_width_bottom / width as f32).clamp(0.0, 1.0),
        visible_height_ratio: (field_height / height as f32).clamp(0.0, 1.0),
        touchline_top_y: top_y as f32,
        touchline_bottom_y: bottom_y as f32,
        left_edge_top_x,
        left_edge_bottom_x,
        right_edge_top_x,
        right_edge_bottom_x,
        center_line_x,
        goal_side_hint,
    })
}

/// Convert inferred pitch geometry into an automatic homography calibration.
pub fn auto_calibration_from_scene(scene: &SceneAwareness) -> HomographyCalibration {
    let image_points = [
        Point2D {
            x: scene.left_edge_top_x as f64,
            y: scene.touchline_top_y as f64,
        },
        Point2D {
            x: scene.right_edge_top_x as f64,
            y: scene.touchline_top_y as f64,
        },
        Point2D {
            x: scene.right_edge_bottom_x as f64,
            y: scene.touchline_bottom_y as f64,
        },
        Point2D {
            x: scene.left_edge_bottom_x as f64,
            y: scene.touchline_bottom_y as f64,
        },
    ];

    let visible_width_ratio = ((scene.right_edge_bottom_x - scene.left_edge_bottom_x)
        / (scene.right_edge_top_x - scene.left_edge_top_x).max(1.0))
    .clamp(0.0, 3.0);
    let pitch_top_inset = ((visible_width_ratio - 1.0).max(0.0) * 10.0).min(18.0) as f64;

    let pitch_points = [
        Point2D {
            x: pitch_top_inset,
            y: 0.0,
        },
        Point2D {
            x: PITCH_LENGTH - pitch_top_inset,
            y: 0.0,
        },
        Point2D {
            x: PITCH_LENGTH,
            y: PITCH_WIDTH,
        },
        Point2D {
            x: 0.0,
            y: PITCH_WIDTH,
        },
    ];

    HomographyCalibration::from_auto_detected(image_points, pitch_points)
}

/// Detect contiguous pitch-visible ranges that are worth keeping.
pub fn detect_relevant_segments(
    frames: &[VideoFrame],
    sample_every_n: usize,
    min_confidence: f32,
    min_duration_secs: f64,
    max_gap_frames: usize,
) -> PitchTrimSuggestion {
    if frames.is_empty() {
        return PitchTrimSuggestion {
            segments: Vec::new(),
            representative_scene: None,
            kept_frames: 0,
            kept_duration_secs: 0.0,
        };
    }

    let step = sample_every_n.max(1);
    let mut samples = Vec::new();
    let mut best_scene = None;
    let mut best_confidence = 0.0f32;

    for idx in (0..frames.len()).step_by(step) {
        let scene = infer_scene_awareness(&frames[idx]);
        let confidence = scene.as_ref().map(tactical_view_score).unwrap_or(0.0);
        if confidence > best_confidence {
            best_confidence = confidence;
            best_scene = scene.clone();
        }
        samples.push((idx, frames[idx].timestamp_secs, confidence));
    }

    let mut segments = Vec::new();
    let mut current_start = None;
    let mut current_end = 0usize;
    let mut current_conf_sum = 0.0f32;
    let mut current_conf_count = 0usize;
    let mut last_relevant_idx = None;

    for (idx, _, confidence) in samples {
        let relevant = confidence >= min_confidence;

        if relevant {
            if current_start.is_none() {
                current_start = Some(idx);
                current_conf_sum = 0.0;
                current_conf_count = 0;
            } else if let Some(last_idx) = last_relevant_idx {
                if idx.saturating_sub(last_idx) > max_gap_frames {
                    push_segment(
                        frames,
                        &mut segments,
                        current_start.take(),
                        current_end,
                        current_conf_sum,
                        current_conf_count,
                        min_duration_secs,
                    );
                    current_start = Some(idx);
                    current_conf_sum = 0.0;
                    current_conf_count = 0;
                }
            }

            current_end = (idx + step - 1).min(frames.len() - 1);
            current_conf_sum += confidence;
            current_conf_count += 1;
            last_relevant_idx = Some(idx);
        }
    }

    push_segment(
        frames,
        &mut segments,
        current_start,
        current_end,
        current_conf_sum,
        current_conf_count,
        min_duration_secs,
    );

    merge_close_segments(frames, &mut segments, max_gap_frames.max(step));

    let kept_frames = segments
        .iter()
        .map(|segment| segment.end_idx - segment.start_idx + 1)
        .sum();
    let kept_duration_secs = segments
        .iter()
        .map(|segment| (segment.end_secs - segment.start_secs).max(0.0))
        .sum();

    PitchTrimSuggestion {
        segments,
        representative_scene: best_scene,
        kept_frames,
        kept_duration_secs,
    }
}

/// Keep only frames that still look like live pitch views.
pub fn filter_pitch_frames(
    frames: &[VideoFrame],
    reference_scene: &SceneAwareness,
    min_confidence: f32,
) -> Vec<VideoFrame> {
    frames
        .iter()
        .filter_map(|frame| {
            let scene = infer_scene_awareness(frame)?;
            let same_goal_side = matches!(
                (reference_scene.goal_side_hint, scene.goal_side_hint),
                (GoalSideHint::Unknown, _)
                    | (_, GoalSideHint::Unknown)
                    | (GoalSideHint::Left, GoalSideHint::Left)
                    | (GoalSideHint::Right, GoalSideHint::Right)
            );
            let compatible_shape =
                (scene.field_mask_ratio - reference_scene.field_mask_ratio).abs() < 0.35;

            if tactical_view_score(&scene) >= min_confidence && same_goal_side && compatible_shape {
                Some(frame.clone())
            } else {
                None
            }
        })
        .collect()
}

pub fn build_detection_sampling_plan(
    frames: &[VideoFrame],
    sample_every_n: usize,
) -> Vec<VideoFrame> {
    if frames.is_empty() {
        return Vec::new();
    }

    let step = sample_every_n.max(1);
    frames
        .iter()
        .enumerate()
        .filter(|(idx, _)| idx % step == 0)
        .map(|(_, frame)| frame.clone())
        .collect()
}

pub fn expand_sampled_frame_indices(
    sampled_indices: &[usize],
    full_len: usize,
    radius: usize,
) -> Vec<usize> {
    let mut keep = vec![false; full_len];
    for &idx in sampled_indices {
        let start = idx.saturating_sub(radius);
        let end = (idx + radius).min(full_len.saturating_sub(1));
        for slot in keep.iter_mut().take(end + 1).skip(start) {
            *slot = true;
        }
    }

    keep.into_iter()
        .enumerate()
        .filter_map(|(idx, keep)| keep.then_some(idx))
        .collect()
}

pub fn score_tactical_wide_shot(
    frame: &VideoFrame,
    scene: Option<&SceneAwareness>,
    detections: Option<&crate::detection::FrameDetections>,
) -> f32 {
    let mut score = scene.map(|scene| scene.confidence * 0.45).unwrap_or(0.0);

    if let Some(detections) = detections {
        let player_boxes: Vec<_> = detections
            .detections
            .iter()
            .filter(|d| d.class_id == crate::detection::COCO_PERSON)
            .collect();

        let player_count = player_boxes.len();
        if player_count >= MIN_TACTICAL_PLAYER_COUNT {
            score += 0.3;
        } else {
            score -= 0.15;
        }

        if let Some(spread) =
            player_spread_score(&player_boxes, frame.image.width(), frame.image.height())
        {
            score += spread * 0.35;
        }

        let closeup_penalty =
            closeup_penalty(&player_boxes, frame.image.width(), frame.image.height());
        score -= closeup_penalty;
    }

    score.clamp(0.0, 1.0)
}

pub fn is_tactical_wide_shot(
    frame: &VideoFrame,
    scene: Option<&SceneAwareness>,
    detections: Option<&crate::detection::FrameDetections>,
    threshold: f32,
) -> bool {
    score_tactical_wide_shot(frame, scene, detections) >= threshold
}

pub fn tactical_view_score(scene: &SceneAwareness) -> f32 {
    let mut score = scene.confidence;

    if scene.visible_width_ratio < 0.55 {
        score -= 0.22;
    } else if scene.visible_width_ratio > 0.72 {
        score += 0.08;
    }

    if scene.visible_height_ratio < 0.30 {
        score -= 0.18;
    } else if scene.visible_height_ratio > 0.42 {
        score += 0.06;
    }

    if scene.line_ratio < 0.008 {
        score -= 0.10;
    } else if scene.line_ratio > 0.025 {
        score += 0.05;
    }

    score.clamp(0.0, 1.0)
}

fn push_segment(
    frames: &[VideoFrame],
    segments: &mut Vec<RelevantSegment>,
    start_idx: Option<usize>,
    end_idx: usize,
    conf_sum: f32,
    conf_count: usize,
    min_duration_secs: f64,
) {
    let Some(start_idx) = start_idx else {
        return;
    };
    if end_idx < start_idx || conf_count == 0 {
        return;
    }

    let start_secs = frames[start_idx].timestamp_secs;
    let end_secs = frames[end_idx].timestamp_secs;
    if end_secs - start_secs < min_duration_secs {
        return;
    }

    segments.push(RelevantSegment {
        start_idx,
        end_idx,
        start_secs,
        end_secs,
        avg_confidence: conf_sum / conf_count as f32,
        enabled: true,
    });
}

fn merge_close_segments(
    frames: &[VideoFrame],
    segments: &mut Vec<RelevantSegment>,
    max_gap_frames: usize,
) {
    if segments.len() < 2 {
        return;
    }

    let mut merged = Vec::with_capacity(segments.len());
    let mut current = segments[0].clone();

    for segment in segments.iter().skip(1) {
        if segment.start_idx <= current.end_idx + max_gap_frames {
            let current_len = current.end_idx - current.start_idx + 1;
            let next_len = segment.end_idx - segment.start_idx + 1;
            let total_len = current_len + next_len;
            current.end_idx = segment.end_idx;
            current.end_secs = frames[current.end_idx].timestamp_secs;
            current.avg_confidence = (current.avg_confidence * current_len as f32
                + segment.avg_confidence * next_len as f32)
                / total_len as f32;
        } else {
            merged.push(current);
            current = segment.clone();
        }
    }

    merged.push(current);
    *segments = merged;
}

fn row_edges(image: &RgbImage, row: usize) -> Option<(f32, f32, usize, usize)> {
    let width = image.width() as usize;
    let mut left = None;
    let mut right = None;
    let mut green_count = 0usize;
    let mut line_count = 0usize;

    for x in 0..width {
        let pixel = image.get_pixel(x as u32, row as u32).0;
        if is_pitch_green(pixel) {
            green_count += 1;
            left.get_or_insert(x as f32);
            right = Some(x as f32);
        }
        if is_pitch_line(pixel) {
            line_count += 1;
        }
    }

    Some((left?, right?, green_count, line_count))
}

fn detect_center_line_x(
    image: &RgbImage,
    top_y: usize,
    bottom_y: usize,
    left_x: f32,
    right_x: f32,
) -> Option<f32> {
    let width = image.width() as usize;
    let scan_left = left_x.max(0.0) as usize;
    let scan_right = right_x.min((width.saturating_sub(1)) as f32) as usize;
    if scan_right <= scan_left {
        return None;
    }

    let mut best_x = None;
    let mut best_score = 0usize;
    let mid_y = top_y + (bottom_y - top_y) / 2;
    let scan_band_top = mid_y.saturating_sub((bottom_y - top_y) / 6);
    let scan_band_bottom = (mid_y + (bottom_y - top_y) / 6).min(bottom_y);

    for x in scan_left..=scan_right {
        let mut score = 0usize;
        for y in scan_band_top..=scan_band_bottom {
            if is_pitch_line(image.get_pixel(x as u32, y as u32).0) {
                score += 1;
            }
        }
        if score > best_score {
            best_score = score;
            best_x = Some(x as f32);
        }
    }

    (best_score > (scan_band_bottom - scan_band_top) / 8)
        .then_some(best_x?)
        .or(best_x)
}

fn player_spread_score(
    player_boxes: &[&crate::detection::Detection],
    width: u32,
    height: u32,
) -> Option<f32> {
    if player_boxes.len() < 2 {
        return None;
    }

    let mut min_x = f32::MAX;
    let mut max_x: f32 = 0.0;
    let mut min_y = f32::MAX;
    let mut max_y: f32 = 0.0;

    for det in player_boxes {
        let (cx, cy) = det.bbox.center();
        min_x = min_x.min(cx);
        max_x = max_x.max(cx);
        min_y = min_y.min(cy);
        max_y = max_y.max(cy);
    }

    let spread_x = ((max_x - min_x) / width as f32).clamp(0.0, 1.0);
    let spread_y = ((max_y - min_y) / height as f32).clamp(0.0, 1.0);

    let x_score = (spread_x / MIN_TACTICAL_SPREAD_X).clamp(0.0, 1.0);
    let y_score = (spread_y / MIN_TACTICAL_SPREAD_Y).clamp(0.0, 1.0);
    Some((x_score * 0.65 + y_score * 0.35).clamp(0.0, 1.0))
}

fn closeup_penalty(player_boxes: &[&crate::detection::Detection], width: u32, height: u32) -> f32 {
    let frame_area = (width * height) as f32;
    let large_players = player_boxes
        .iter()
        .filter(|det| det.bbox.area() / frame_area > 0.08)
        .count();
    let total_player_area: f32 = player_boxes.iter().map(|det| det.bbox.area()).sum();
    let area_ratio = (total_player_area / frame_area).clamp(0.0, 1.0);

    let mut penalty = 0.0;
    if large_players >= 2 {
        penalty += 0.2;
    }
    if area_ratio > 0.28 {
        penalty += 0.2;
    }
    penalty
}

pub(crate) fn is_pitch_green(pixel: [u8; 3]) -> bool {
    let r = pixel[0] as i32;
    let g = pixel[1] as i32;
    let b = pixel[2] as i32;
    g > 60 && g > r + 12 && g > b + 8
}

pub(crate) fn is_pitch_line(pixel: [u8; 3]) -> bool {
    let r = pixel[0] as i32;
    let g = pixel[1] as i32;
    let b = pixel[2] as i32;
    r > 165 && g > 165 && b > 165 && (r - g).abs() < 28 && (g - b).abs() < 28
}

fn average(values: &[f32]) -> f32 {
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f32>() / values.len() as f32
    }
}

/// Minimum line-fit confidence before metres from white lines are trusted.
pub const MIN_RELIABLE_LINE_CONFIDENCE: f32 = 0.60;

/// Result of trying to calibrate one frame.
#[derive(Debug, Clone)]
pub struct AutoPitchCalibration {
    pub calibration: HomographyCalibration,
    pub scene: Option<SceneAwareness>,
    pub used_pitch_lines: bool,
    pub confidence: f32,
    pub mean_error_m: f64,
}

/// Calibrate one decoded frame. Line fits below [`MIN_RELIABLE_LINE_CONFIDENCE`]
/// fall back to the grass outline from [`auto_calibration_from_scene`].
pub fn calibrate_frame(frame: &VideoFrame) -> Option<AutoPitchCalibration> {
    let scene = infer_scene_awareness(frame);
    let attempt = lines::detect_line_fit(&frame.image);
    resolve_line_or_grass(attempt, scene)
}

/// Calibrate a still image. Used by tests and by [`auto_calibrate_frames`].
pub fn calibrate_image(image: &RgbImage) -> Option<AutoPitchCalibration> {
    calibrate_frame(&VideoFrame {
        index: 0,
        timestamp_secs: 0.0,
        image: image.clone(),
    })
}

/// Sample a clip and keep the strongest trustworthy line fit.
///
/// When no frame clears the confidence bar, the result is the grass-edge
/// fallback so distances stay available and the coach can correct them.
pub fn auto_calibrate_frames(frames: &[VideoFrame]) -> Option<AutoPitchCalibration> {
    if frames.is_empty() {
        return None;
    }

    let mut best_wide: Option<(usize, AutoPitchCalibration)> = None;
    let mut best_circle: Option<AutoPitchCalibration> = None;
    let mut best_grass: Option<AutoPitchCalibration> = None;
    for index in sample_calibration_frames(frames.len()) {
        let Some(auto) = calibrate_frame(&frames[index]) else {
            continue;
        };
        match auto.calibration.basis {
            CalibrationBasis::PitchLines => {
                let replace = best_wide
                    .as_ref()
                    .map(|(_, current)| auto.confidence > current.confidence)
                    .unwrap_or(true);
                if replace {
                    best_wide = Some((index, auto));
                }
            }
            CalibrationBasis::CenterCircle => {
                let replace = best_circle
                    .as_ref()
                    .map(|current| auto.confidence > current.confidence)
                    .unwrap_or(true);
                if replace {
                    best_circle = Some(auto);
                }
            }
            _ => {
                let replace = best_grass
                    .as_ref()
                    .map(|current| grass_rank(&auto) > grass_rank(current))
                    .unwrap_or(true);
                if replace {
                    best_grass = Some(auto);
                }
            }
        }
    }

    // A penalty box or goal line spans the pitch. Prefer that over a centre-circle
    // fit, even when the circle frame scores a little higher. A box front that
    // does not cover both corners can stretch the mapped width well past 68 m.
    // Keep that fit only when the painted touchlines still measure near 68 m.
    if let Some((index, lines)) = best_wide {
        let width_ok = estimated_pitch_width_m(&frames[index].image, &lines.calibration)
            .map(|width| (62.0..74.0).contains(&width))
            .unwrap_or(true);
        if lines.confidence >= MIN_RELIABLE_LINE_CONFIDENCE && width_ok {
            log::info!(
                "Pitch calibration: white lines {:.0}% confidence, mean error {:.2} m",
                lines.confidence * 100.0,
                lines.mean_error_m
            );
            return Some(lines);
        }
        if lines.confidence >= MIN_RELIABLE_LINE_CONFIDENCE && !width_ok {
            log::info!(
                "Pitch calibration: white lines {:.0}% but the painted width is not near 68 m",
                lines.confidence * 100.0
            );
        }
    }
    if let Some(circle) = best_circle {
        if circle.confidence >= MIN_RELIABLE_LINE_CONFIDENCE {
            log::info!(
                "Pitch calibration: centre circle {:.0}% confidence, mean error {:.2} m",
                circle.confidence * 100.0,
                circle.mean_error_m
            );
            return Some(circle);
        }
    }
    if let Some(grass) = &best_grass {
        log::info!(
            "Pitch calibration: line fit {:.0}% is below {:.0}%, using the grass outline",
            grass.confidence * 100.0,
            MIN_RELIABLE_LINE_CONFIDENCE * 100.0
        );
    }
    best_grass
}

/// Per-frame line fits. `own_fits` is how many frames measured their own lines.
/// The rest borrowed the nearest reliable neighbour.
pub struct FrameCalibrationSet {
    pub maps: Vec<(u64, HomographyCalibration)>,
    pub own_fits: usize,
}

/// Fit each frame on its own lines, then fill a failed frame from the nearest
/// reliable neighbour. The camera pans, so the opening homography does not
/// describe a later frame. Grass-only fits stay unused here: mixing those
/// metres with a line fit would hide that the frame was not measured.
pub fn frame_calibrations(
    frames: &[VideoFrame],
    clip: &HomographyCalibration,
) -> FrameCalibrationSet {
    if frames.is_empty()
        || clip.mode == CalibrationMode::Manual
        || clip.basis.measurements_are_approximate()
    {
        return FrameCalibrationSet {
            maps: Vec::new(),
            own_fits: 0,
        };
    }
    let Ok(clip_mapper) = crate::pitch_mapping::PitchMapper::from_calibration(clip.clone()) else {
        return FrameCalibrationSet {
            maps: Vec::new(),
            own_fits: 0,
        };
    };
    let mut own: Vec<Option<HomographyCalibration>> = Vec::with_capacity(frames.len());
    for frame in frames {
        let fitted = calibrate_frame(frame).and_then(|auto| {
            if auto.confidence < MIN_RELIABLE_LINE_CONFIDENCE
                || auto.calibration.basis.measurements_are_approximate()
                || auto.calibration.line_correspondences.len() < 4
            {
                return None;
            }
            let mut calibration = auto.calibration;
            if orientation_differs(&calibration, &clip_mapper, frame) {
                mirror_pitch_x(&mut calibration);
            }
            if let Some(width) = estimated_pitch_width_m(&frame.image, &calibration) {
                if !(62.0..74.0).contains(&width) {
                    return None;
                }
            }
            Some(calibration)
        });
        own.push(fitted);
    }
    let own_fits = own.iter().filter(|fitted| fitted.is_some()).count();
    if own_fits == 0 {
        return FrameCalibrationSet {
            maps: Vec::new(),
            own_fits: 0,
        };
    }
    let mut filled = own.clone();
    for index in 0..frames.len() {
        if filled[index].is_some() {
            continue;
        }
        let mut chosen = None;
        for distance in 1..frames.len() {
            if index >= distance {
                if let Some(calibration) = &own[index - distance] {
                    chosen = Some(calibration.clone());
                    break;
                }
            }
            if index + distance < frames.len() {
                if let Some(calibration) = &own[index + distance] {
                    chosen = Some(calibration.clone());
                    break;
                }
            }
        }
        filled[index] = chosen;
    }
    let maps = frames
        .iter()
        .zip(filled)
        .filter_map(|(frame, calibration)| {
            calibration.map(|calibration| (frame.index, calibration))
        })
        .collect();
    FrameCalibrationSet { maps, own_fits }
}

fn orientation_differs(
    calibration: &HomographyCalibration,
    clip: &crate::pitch_mapping::PitchMapper,
    frame: &VideoFrame,
) -> bool {
    let Ok(mapper) = crate::pitch_mapping::PitchMapper::from_calibration(calibration.clone())
    else {
        return false;
    };
    let y = frame.image.height() as f64 * 0.5;
    let left = frame.image.width() as f64 * 0.3;
    let right = frame.image.width() as f64 * 0.7;
    let frame_left_is_small = mapper.image_to_pitch(left, y).x < mapper.image_to_pitch(right, y).x;
    let clip_left_is_small = clip.image_to_pitch(left, y).x < clip.image_to_pitch(right, y).x;
    frame_left_is_small != clip_left_is_small
}

fn mirror_pitch_x(calibration: &mut HomographyCalibration) {
    for pair in &mut calibration.line_correspondences {
        pair.pitch.x = PITCH_LENGTH - pair.pitch.x;
    }
    if let Some(points) = calibration.explicit_pitch_points.as_mut() {
        for point in points {
            point.x = PITCH_LENGTH - point.x;
        }
    }
}

/// Width between the painted touchlines, in metres, under this mapping.
///
/// The homography assigns the lines it used to y = 0 and y = 68. If those
/// lines were advertising boards, the painted touchlines land inside that
/// span and this value comes out away from 68.
pub fn estimated_pitch_width_m(
    image: &RgbImage,
    calibration: &HomographyCalibration,
) -> Option<f64> {
    let mapper = crate::pitch_mapping::PitchMapper::from_calibration(calibration.clone()).ok()?;
    let mut widths = Vec::new();
    let step = (image.width() / 24).max(8);
    let mut x = step;
    while x + step < image.width() {
        if let (Some(top), Some(bottom)) = (
            first_paint_from_top(image, x),
            first_paint_from_bottom(image, x),
        ) {
            let y_top = mapper.image_to_pitch(x as f64, top).y;
            let y_bottom = mapper.image_to_pitch(x as f64, bottom).y;
            let width = (y_bottom - y_top).abs();
            if width.is_finite() && width > 20.0 && width < 120.0 {
                widths.push(width);
            }
        }
        x += step;
    }
    if widths.len() < 3 {
        return None;
    }
    widths.sort_by(|a, b| a.total_cmp(b));
    Some(widths[widths.len() / 2])
}

/// Painted width on this frame, using that frame's own mapping when the clip has one.
pub fn estimated_pitch_width_at(
    image: &RgbImage,
    mapper: &crate::pitch_mapping::PitchMapper,
    frame_index: u64,
) -> Option<f64> {
    let mut widths = Vec::new();
    let step = (image.width() / 24).max(8);
    let mut x = step;
    while x + step < image.width() {
        if let (Some(top), Some(bottom)) = (
            first_paint_from_top(image, x),
            first_paint_from_bottom(image, x),
        ) {
            let y_top = mapper.image_to_pitch_at(frame_index, x as f64, top).y;
            let y_bottom = mapper.image_to_pitch_at(frame_index, x as f64, bottom).y;
            let width = (y_bottom - y_top).abs();
            if width.is_finite() && width > 20.0 && width < 120.0 {
                widths.push(width);
            }
        }
        x += step;
    }
    if widths.len() < 3 {
        return None;
    }
    widths.sort_by(|a, b| a.total_cmp(b));
    Some(widths[widths.len() / 2])
}

fn first_paint_from_top(image: &RgbImage, x: u32) -> Option<f64> {
    let grass = grass_span_for_width(image)?;
    let mut y = grass.0.max(2);
    let limit = (grass.0 + 48).min(image.height().saturating_sub(3));
    let mut first = None;
    while y <= limit {
        if paint_at(image, x, y) && grass_near(image, x, y, 1) {
            first = Some(y);
            break;
        }
        y += 1;
    }
    let first = first?;
    // A board edge can be the first bright row. The painted touchline is the
    // next line inward when the two sit close together.
    let mut inner = first + 1;
    let inner_limit = (first + 28).min(limit);
    while inner <= inner_limit {
        if paint_at(image, x, inner) && grass_near(image, x, inner, 1) {
            return Some(inner as f64);
        }
        inner += 1;
    }
    Some(first as f64)
}

fn first_paint_from_bottom(image: &RgbImage, x: u32) -> Option<f64> {
    let grass = grass_span_for_width(image)?;
    let mut y = grass.1.min(image.height().saturating_sub(3));
    let limit = grass.1.saturating_sub(48);
    let mut first = None;
    while y >= limit && y > 2 {
        if paint_at(image, x, y) && grass_near(image, x, y, -1) {
            first = Some(y);
            break;
        }
        y -= 1;
    }
    let first = first?;
    let mut inner = first.saturating_sub(1);
    let inner_limit = first.saturating_sub(28).max(limit);
    while inner >= inner_limit && inner > 2 {
        if paint_at(image, x, inner) && grass_near(image, x, inner, -1) {
            return Some(inner as f64);
        }
        inner = inner.saturating_sub(1);
    }
    Some(first as f64)
}

fn grass_span_for_width(image: &RgbImage) -> Option<(u32, u32)> {
    let width = image.width() as usize;
    let min_green = (width as f32 * 0.18) as usize;
    let mut top = None;
    let mut bottom = None;
    for y in 0..image.height() as usize {
        let green = (0..width)
            .step_by(2)
            .filter(|&x| is_pitch_green(image.get_pixel(x as u32, y as u32).0))
            .count();
        if green * 2 >= min_green {
            top.get_or_insert(y as u32);
            bottom = Some(y as u32);
        }
    }
    match (top, bottom) {
        (Some(top), Some(bottom)) if bottom > top + 8 => Some((top, bottom)),
        _ => None,
    }
}

fn paint_at(image: &RgbImage, x: u32, y: u32) -> bool {
    let pixel = image.get_pixel(x, y).0;
    if is_pitch_line(pixel) {
        return true;
    }
    let r = pixel[0] as i32;
    let g = pixel[1] as i32;
    let b = pixel[2] as i32;
    let luma = (r + g + b) / 3;
    let chroma = (r - g).abs().max((g - b).abs()).max((r - b).abs());
    luma > 140 && chroma < 80 && g + 6 >= r
}

fn grass_near(image: &RgbImage, x: u32, y: u32, dir: i32) -> bool {
    for step in 2..10 {
        let yy = y as i32 + dir * step;
        if yy < 0 || yy >= image.height() as i32 {
            return false;
        }
        if is_pitch_green(image.get_pixel(x, yy as u32).0) {
            return true;
        }
    }
    false
}

/// A finished manual 4-landmark setup wins over any automatic fit.
pub fn prefer_manual_calibration(
    manual: &HomographyCalibration,
    automatic: HomographyCalibration,
) -> HomographyCalibration {
    if manual.mode == CalibrationMode::Manual && manual.is_ready() {
        manual.clone()
    } else {
        automatic
    }
}

fn grass_rank(auto: &AutoPitchCalibration) -> f32 {
    auto.scene
        .as_ref()
        .map(tactical_view_score)
        .unwrap_or(auto.confidence)
}

fn sample_calibration_frames(len: usize) -> Vec<usize> {
    if len <= 4 {
        return (0..len).collect();
    }
    // Include the opening frames. A wide kickoff view can show both penalty
    // areas, and the old 20% start skipped it.
    [0.0, 0.08, 0.2, 0.35, 0.5, 0.65, 0.8, 0.92]
        .into_iter()
        .map(|fraction| ((len - 1) as f64 * fraction).round() as usize)
        .fold(Vec::new(), |mut indices, index| {
            if !indices.contains(&index) {
                indices.push(index);
            }
            indices
        })
}

fn resolve_line_or_grass(
    attempt: lines::LineFitAttempt,
    scene: Option<SceneAwareness>,
) -> Option<AutoPitchCalibration> {
    if attempt.confidence >= MIN_RELIABLE_LINE_CONFIDENCE && attempt.correspondences.len() >= 4 {
        let (image_points, reference_points, explicit_pitch_points) =
            lines::display_slots(&attempt.correspondences);
        let ready = image_points.iter().filter(|point| point.is_some()).count() == 4;
        if ready {
            let calibration = HomographyCalibration {
                image_points,
                reference_points,
                explicit_pitch_points,
                mode: CalibrationMode::Automatic,
                line_correspondences: attempt.correspondences,
                confidence: Some(attempt.confidence),
                basis: if attempt.uses_center_circle {
                    CalibrationBasis::CenterCircle
                } else {
                    CalibrationBasis::PitchLines
                },
            };
            return Some(AutoPitchCalibration {
                calibration,
                scene,
                used_pitch_lines: true,
                confidence: attempt.confidence,
                mean_error_m: attempt.rmse_m,
            });
        }
    }

    let scene = scene?;
    let mut calibration = auto_calibration_from_scene(&scene);
    calibration.confidence = Some(attempt.confidence);
    calibration.basis = CalibrationBasis::GrassEdges;
    Some(AutoPitchCalibration {
        calibration,
        scene: Some(scene),
        used_pitch_lines: false,
        confidence: attempt.confidence,
        mean_error_m: attempt.rmse_m,
    })
}

fn infer_goal_side(left_x: f32, right_x: f32, field_width: f32, frame_width: f32) -> GoalSideHint {
    let left_margin = left_x.max(0.0);
    let right_margin = (frame_width - right_x).max(0.0);
    let threshold = field_width * 0.18;

    if left_margin > right_margin + threshold {
        GoalSideHint::Left
    } else if right_margin > left_margin + threshold {
        GoalSideHint::Right
    } else {
        GoalSideHint::Unknown
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pitch_mapping::{
        CalibrationBasis, CalibrationMode, PitchMapper, Point2D, PITCH_LENGTH, PITCH_WIDTH,
    };
    use image::{Rgb, RgbImage};

    fn paint_disk(image: &mut RgbImage, u: f64, v: f64, radius: f64, color: [u8; 3]) {
        let r = radius.ceil() as i32;
        let cx = u.round() as i32;
        let cy = v.round() as i32;
        for y in (cy - r)..=(cy + r) {
            for x in (cx - r)..=(cx + r) {
                if x < 0 || y < 0 || x >= image.width() as i32 || y >= image.height() as i32 {
                    continue;
                }
                let dx = x as f64 - u;
                let dy = y as f64 - v;
                if dx * dx + dy * dy <= radius * radius {
                    image.put_pixel(x as u32, y as u32, Rgb(color));
                }
            }
        }
    }

    /// Broadcast-like view with both goal lines outside the frame.
    fn project_cropped_pitch(x: f64, y: f64) -> (f64, f64) {
        let h = [
            [
                5.6597165949119654,
                -0.13092159501679737,
                -38.600681082210215,
            ],
            [0.069910480874705694, 2.9048840418798201, 27.295427206442692],
            [-0.000019528517169802158, -0.0013297510919362276, 1.0],
        ];
        let u = h[0][0] * x + h[0][1] * y + h[0][2];
        let v = h[1][0] * x + h[1][1] * y + h[1][2];
        let w = h[2][0] * x + h[2][1] * y + h[2][2];
        (u / w, v / w)
    }

    fn draw_pitch_segment(image: &mut RgbImage, start: (f64, f64), end: (f64, f64)) {
        let steps = ((end.0 - start.0).hypot(end.1 - start.1) / 0.12)
            .ceil()
            .max(1.0) as i32;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let (u, v) = project_cropped_pitch(
                start.0 + (end.0 - start.0) * t,
                start.1 + (end.1 - start.1) * t,
            );
            paint_disk(image, u, v, 1.45, [244, 244, 244]);
        }
    }

    fn synthetic_broadcast_frame() -> RgbImage {
        let mut image = RgbImage::from_pixel(520, 280, Rgb([12, 16, 20]));
        let mut y = 0.0;
        while y <= PITCH_WIDTH {
            let mut x = 0.0;
            while x <= PITCH_LENGTH {
                let (u, v) = project_cropped_pitch(x, y);
                paint_disk(&mut image, u, v, 1.05, [32, 130, 46]);
                x += 0.28;
            }
            y += 0.28;
        }

        let penalty_top = (PITCH_WIDTH - crate::pitch_mapping::PENALTY_AREA_WIDTH) / 2.0;
        let penalty_bottom = penalty_top + crate::pitch_mapping::PENALTY_AREA_WIDTH;
        let depth = crate::pitch_mapping::PENALTY_AREA_DEPTH;
        draw_pitch_segment(&mut image, (0.0, 0.0), (PITCH_LENGTH, 0.0));
        draw_pitch_segment(&mut image, (0.0, PITCH_WIDTH), (PITCH_LENGTH, PITCH_WIDTH));
        draw_pitch_segment(
            &mut image,
            (PITCH_LENGTH / 2.0, 0.0),
            (PITCH_LENGTH / 2.0, PITCH_WIDTH),
        );
        draw_pitch_segment(&mut image, (0.0, penalty_top), (depth, penalty_top));
        draw_pitch_segment(&mut image, (depth, penalty_top), (depth, penalty_bottom));
        draw_pitch_segment(&mut image, (0.0, penalty_bottom), (depth, penalty_bottom));
        draw_pitch_segment(
            &mut image,
            (PITCH_LENGTH - depth, penalty_top),
            (PITCH_LENGTH, penalty_top),
        );
        draw_pitch_segment(
            &mut image,
            (PITCH_LENGTH - depth, penalty_top),
            (PITCH_LENGTH - depth, penalty_bottom),
        );
        draw_pitch_segment(
            &mut image,
            (PITCH_LENGTH - depth, penalty_bottom),
            (PITCH_LENGTH, penalty_bottom),
        );
        let radius = crate::pitch_mapping::CENTER_CIRCLE_RADIUS;
        let steps = 96;
        for i in 0..steps {
            let a0 = std::f64::consts::TAU * i as f64 / steps as f64;
            let a1 = std::f64::consts::TAU * (i + 1) as f64 / steps as f64;
            draw_pitch_segment(
                &mut image,
                (
                    PITCH_LENGTH / 2.0 + radius * a0.cos(),
                    PITCH_WIDTH / 2.0 + radius * a0.sin(),
                ),
                (
                    PITCH_LENGTH / 2.0 + radius * a1.cos(),
                    PITCH_WIDTH / 2.0 + radius * a1.sin(),
                ),
            );
        }
        image
    }

    fn grass_outline_without_lines() -> RgbImage {
        let width = 320u32;
        let height = 180u32;
        let mut image = RgbImage::from_pixel(width, height, Rgb([8, 8, 10]));
        for y in 40..150 {
            let t = (y - 40) as f32 / 110.0;
            let left = (30.0 + (10.0 - 30.0) * t).round() as u32;
            let right = (290.0 + (310.0 - 290.0) * t).round() as u32;
            for x in left..right {
                image.put_pixel(x, y, Rgb([40, 140, 50]));
            }
        }
        image
    }

    #[test]
    fn low_confidence_line_fit_falls_back_to_grass_outline() {
        let image = grass_outline_without_lines();
        let auto = calibrate_image(&image).expect("grass frame should still calibrate");
        assert!(
            !auto.used_pitch_lines,
            "weak line evidence should not be treated as a pitch-line fit"
        );
        assert!(
            auto.confidence < MIN_RELIABLE_LINE_CONFIDENCE,
            "confidence {} should stay under the line-fit threshold",
            auto.confidence
        );
        assert_eq!(auto.calibration.basis, CalibrationBasis::GrassEdges);
        assert!(auto.calibration.basis.measurements_are_approximate());
        let scene = auto.scene.as_ref().expect("scene");
        let grass = auto_calibration_from_scene(scene);
        for i in 0..4 {
            let got = auto.calibration.image_points[i].unwrap();
            let expect = grass.image_points[i].unwrap();
            assert!((got.x - expect.x).abs() < 1e-3 && (got.y - expect.y).abs() < 1e-3);
        }
    }

    #[test]
    fn detected_lines_round_trip_when_corners_are_offscreen() {
        let image = synthetic_broadcast_frame();
        let auto = calibrate_image(&image).expect("line frame should calibrate");
        assert!(
            auto.used_pitch_lines,
            "expected pitch lines, confidence {}",
            auto.confidence
        );
        assert!(auto.confidence >= MIN_RELIABLE_LINE_CONFIDENCE);
        assert_eq!(auto.calibration.basis, CalibrationBasis::PitchLines);
        let mapper = PitchMapper::from_calibration(auto.calibration).unwrap();
        for (x, y) in [
            (52.5, 34.0),
            (16.5, 13.84),
            (16.5, 54.16),
            (88.5, 13.84),
            (88.5, 54.16),
            (30.0, 20.0),
            (70.0, 40.0),
        ] {
            let (u, v) = project_cropped_pitch(x, y);
            let back = mapper.image_to_pitch(u, v);
            assert!(
                (back.x - x).abs() < 2.0 && (back.y - y).abs() < 2.0,
                "pitch ({x}, {y}) came back as ({}, {}), error ({:.2}, {:.2}) m",
                back.x,
                back.y,
                (back.x - x).abs(),
                (back.y - y).abs()
            );
        }
    }

    /// Midfield broadcast: halfway line and centre circle in frame, penalty boxes out.
    fn project_midfield(x: f64, y: f64) -> (f64, f64) {
        let h = [
            [18.0, 0.05, -625.0],
            [0.02, 4.6, 30.0],
            [0.00015, 0.004, 1.0],
        ];
        let u = h[0][0] * x + h[0][1] * y + h[0][2];
        let v = h[1][0] * x + h[1][1] * y + h[1][2];
        let w = h[2][0] * x + h[2][1] * y + h[2][2];
        (u / w, v / w)
    }

    fn draw_midfield_segment(image: &mut RgbImage, start: (f64, f64), end: (f64, f64)) {
        let steps = ((end.0 - start.0).hypot(end.1 - start.1) / 0.12)
            .ceil()
            .max(1.0) as i32;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let (u, v) = project_midfield(
                start.0 + (end.0 - start.0) * t,
                start.1 + (end.1 - start.1) * t,
            );
            paint_disk(image, u, v, 1.45, [244, 244, 244]);
        }
    }

    fn synthetic_midfield_frame() -> RgbImage {
        let mut image = RgbImage::from_pixel(640, 360, Rgb([12, 16, 20]));
        let mut y = 0.0;
        while y <= PITCH_WIDTH {
            let mut x = 30.0;
            while x <= 78.0 {
                let (u, v) = project_midfield(x, y);
                paint_disk(&mut image, u, v, 1.05, [32, 130, 46]);
                x += 0.35;
            }
            y += 0.35;
        }
        draw_midfield_segment(&mut image, (30.0, 0.0), (78.0, 0.0));
        draw_midfield_segment(&mut image, (30.0, PITCH_WIDTH), (78.0, PITCH_WIDTH));
        draw_midfield_segment(
            &mut image,
            (PITCH_LENGTH / 2.0, 0.0),
            (PITCH_LENGTH / 2.0, PITCH_WIDTH),
        );
        let radius = crate::pitch_mapping::CENTER_CIRCLE_RADIUS;
        let steps = 400;
        for i in 0..steps {
            let a0 = std::f64::consts::TAU * i as f64 / steps as f64;
            let a1 = std::f64::consts::TAU * (i + 1) as f64 / steps as f64;
            draw_midfield_segment(
                &mut image,
                (
                    PITCH_LENGTH / 2.0 + radius * a0.cos(),
                    PITCH_WIDTH / 2.0 + radius * a0.sin(),
                ),
                (
                    PITCH_LENGTH / 2.0 + radius * a1.cos(),
                    PITCH_WIDTH / 2.0 + radius * a1.sin(),
                ),
            );
        }
        image
    }

    #[test]
    fn midfield_view_uses_the_centre_circle_instead_of_stretching_the_grass() {
        let image = synthetic_midfield_frame();
        let auto = calibrate_image(&image).expect("midfield frame should calibrate");
        assert!(
            auto.used_pitch_lines,
            "centre circle should be a measured fit, confidence {}",
            auto.confidence
        );
        assert!(auto.confidence >= MIN_RELIABLE_LINE_CONFIDENCE);
        assert_eq!(auto.calibration.basis, CalibrationBasis::CenterCircle);
        assert!(!auto.calibration.basis.measurements_are_approximate());
        let mapper = PitchMapper::from_calibration(auto.calibration).unwrap();
        for (x, y) in [
            (52.5, 0.0),
            (52.5, 68.0),
            (52.5, 34.0),
            (43.35, 34.0),
            (61.65, 34.0),
            (52.5, 24.85),
            (52.5, 43.15),
        ] {
            let (u, v) = project_midfield(x, y);
            let back = mapper.image_to_pitch(u, v);
            assert!(
                (back.x - x).abs() < 2.5 && (back.y - y).abs() < 2.5,
                "pitch ({x}, {y}) came back as ({:.2}, {:.2})",
                back.x,
                back.y
            );
        }
        let (u1, v1) = project_midfield(42.0, 34.0);
        let (u2, v2) = project_midfield(62.0, 34.0);
        let gap = (mapper.image_to_pitch(u1, v1).x - mapper.image_to_pitch(u2, v2).x).abs();
        assert!(
            (gap - 20.0).abs() < 3.0,
            "a 20 m gap across the circle came back as {gap:.1} m"
        );
    }

    fn paint_image_hline(image: &mut RgbImage, y: u32, color: [u8; 3]) {
        if y >= image.height() {
            return;
        }
        for x in 0..image.width() {
            image.put_pixel(x, y, Rgb(color));
            if y + 1 < image.height() {
                image.put_pixel(x, y + 1, Rgb(color));
            }
        }
    }

    #[test]
    fn a_penalty_arc_does_not_widen_the_centre_circle() {
        // The arc sits farther from the halfway line than the circle. Walking
        // out to the farthest paint treats that arc as the circle and shrinks
        // every distance that uses the 9.15 m radius.
        let mut image = synthetic_midfield_frame();
        // The synthetic midfield crop starts at x=30, so a model penalty arc
        // is off screen. Paint a ridge farther out than the circle, the way
        // the arc and the box front sit beyond the circle on the real clips.
        let (left_u, left_v) = project_midfield(
            PITCH_LENGTH / 2.0 - crate::pitch_mapping::CENTER_CIRCLE_RADIUS,
            PITCH_WIDTH / 2.0,
        );
        let (right_u, right_v) = project_midfield(
            PITCH_LENGTH / 2.0 + crate::pitch_mapping::CENTER_CIRCLE_RADIUS,
            PITCH_WIDTH / 2.0,
        );
        draw_image_line(
            &mut image,
            left_u - 28.0,
            left_v - 10.0,
            left_u - 28.0,
            left_v + 10.0,
        );
        draw_image_line(
            &mut image,
            right_u + 28.0,
            right_v - 10.0,
            right_u + 28.0,
            right_v + 10.0,
        );
        let auto = calibrate_image(&image).expect("arc frame should calibrate");
        assert!(
            auto.used_pitch_lines,
            "the circle should still be measured, confidence {}",
            auto.confidence
        );
        let mapper = PitchMapper::from_calibration(auto.calibration).unwrap();
        let (u1, v1) = project_midfield(42.0, 34.0);
        let (u2, v2) = project_midfield(62.0, 34.0);
        let gap = (mapper.image_to_pitch(u1, v1).x - mapper.image_to_pitch(u2, v2).x).abs();
        assert!(
            (gap - 20.0).abs() < 3.0,
            "a 20 m gap across the circle came back as {gap:.1} m"
        );
        let (cu, cv) = project_midfield(PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0);
        let centre = mapper.image_to_pitch(cu, cv);
        assert!(
            (centre.x - PITCH_LENGTH / 2.0).abs() < 2.5
                && (centre.y - PITCH_WIDTH / 2.0).abs() < 2.5,
            "the centre spot came back as ({:.1}, {:.1})",
            centre.x,
            centre.y
        );
    }

    #[test]
    fn a_board_just_outside_the_touchline_is_not_the_touchline() {
        let mut image = synthetic_midfield_frame();
        let (_, near_v) = project_midfield(52.5, PITCH_WIDTH);
        // Real boards sit a short runoff beyond the painted line, and the
        // runoff is often still green. Taking the outer edge stretched the
        // mapped width on the Stuttgart clip.
        let board_near = (near_v.round() as i32 + 18).min(image.height() as i32 - 2) as u32;
        for y in (near_v.round() as u32).saturating_add(1)..=board_near {
            for x in 0..image.width() {
                if image.get_pixel(x, y).0[1] < 80 {
                    image.put_pixel(x, y, Rgb([32, 130, 46]));
                }
            }
        }
        paint_image_hline(&mut image, board_near, [230, 230, 230]);
        let auto = calibrate_image(&image).expect("board frame should still calibrate");
        assert!(auto.used_pitch_lines, "confidence {}", auto.confidence);
        let mapper = PitchMapper::from_calibration(auto.calibration).unwrap();
        let (u_far, v_far) = project_midfield(52.5, 0.0);
        let (u_near, v_near) = project_midfield(52.5, PITCH_WIDTH);
        let width =
            (mapper.image_to_pitch(u_far, v_far).y - mapper.image_to_pitch(u_near, v_near).y).abs();
        assert!(
            (width - PITCH_WIDTH).abs() < 3.0,
            "painted touchlines should stay about 68 m apart, got {width:.1} m"
        );
    }

    #[test]
    fn a_second_fit_of_the_halfway_line_is_not_a_goal_line() {
        let mut image = synthetic_midfield_frame();
        // A second nearly vertical fit a few pixels off the halfway line is
        // the same painted line, not a goal line 52.5 m away.
        let (u_top, v_top) = project_midfield(PITCH_LENGTH / 2.0, 0.0);
        let (u_bot, v_bot) = project_midfield(PITCH_LENGTH / 2.0, PITCH_WIDTH);
        draw_image_line(&mut image, u_top + 18.0, v_top, u_bot + 18.0, v_bot);
        let auto = calibrate_image(&image).expect("duplicate halfway should still calibrate");
        assert!(
            auto.used_pitch_lines,
            "a duplicate halfway fit should not destroy the circle fit, confidence {}",
            auto.confidence
        );
        let mapper = PitchMapper::from_calibration(auto.calibration.clone()).unwrap();
        let (u, v) = project_midfield(52.5, 34.0);
        let centre = mapper.image_to_pitch(u, v);
        assert!(
            centre.x.is_finite()
                && centre.y.is_finite()
                && (centre.x - 52.5).abs() < 4.0
                && (centre.y - 34.0).abs() < 4.0,
            "centre mapped to ({:.1}, {:.1}), landmarks {}",
            centre.x,
            centre.y,
            auto.calibration.line_correspondences.len()
        );
        for pair in &auto.calibration.line_correspondences {
            assert!(
                pair.pitch.x > 1.0 && pair.pitch.x < PITCH_LENGTH - 1.0
                    || (pair.pitch.x - 52.5).abs() < 1.0,
                "a midfield frame should not invent a goal line at x={:.1}",
                pair.pitch.x
            );
        }
    }

    fn draw_image_line(image: &mut RgbImage, x0: f64, y0: f64, x1: f64, y1: f64) {
        let steps = (x1 - x0).hypot(y1 - y0).ceil().max(1.0) as i32;
        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            paint_disk(
                image,
                x0 + (x1 - x0) * t,
                y0 + (y1 - y0) * t,
                1.2,
                [244, 244, 244],
            );
        }
    }

    #[test]
    fn advertising_boards_are_not_used_as_touchlines() {
        let mut image = synthetic_midfield_frame();
        let (far_u, far_v) = project_midfield(52.5, 0.0);
        let (near_u, near_v) = project_midfield(52.5, PITCH_WIDTH);
        let _ = (far_u, near_u);
        // A bright board edge sits outside the painted touchlines, the way a
        // stadium board sits beyond the runoff. The old fit took the outermost
        // long horizontal line, so the mapped width grew past 68 m.
        let board_far = (far_v.round() as i32 - 18).max(1) as u32;
        let board_near = (near_v.round() as i32 + 18).min(image.height() as i32 - 2) as u32;
        paint_image_hline(&mut image, board_far, [230, 230, 230]);
        paint_image_hline(&mut image, board_near, [230, 230, 230]);

        let auto = calibrate_image(&image).expect("board frame should still calibrate");
        assert!(
            auto.used_pitch_lines,
            "boards should not knock the fit back to grass, confidence {}",
            auto.confidence
        );
        let mapper = PitchMapper::from_calibration(auto.calibration).unwrap();
        let (u_far, v_far) = project_midfield(52.5, 0.0);
        let (u_near, v_near) = project_midfield(52.5, PITCH_WIDTH);
        let width =
            (mapper.image_to_pitch(u_far, v_far).y - mapper.image_to_pitch(u_near, v_near).y).abs();
        assert!(
            (width - PITCH_WIDTH).abs() < 3.0,
            "painted touchlines should stay about 68 m apart, got {width:.1} m"
        );
        let (u1, v1) = project_midfield(42.0, 34.0);
        let (u2, v2) = project_midfield(62.0, 34.0);
        let gap = (mapper.image_to_pitch(u1, v1).x - mapper.image_to_pitch(u2, v2).x).abs();
        assert!(
            (gap - 20.0).abs() < 3.0,
            "a 20 m gap across the circle came back as {gap:.1} m"
        );
    }

    fn frame_from_image(index: u64, image: RgbImage) -> crate::video_processor::VideoFrame {
        crate::video_processor::VideoFrame {
            index,
            timestamp_secs: index as f64 / 25.0,
            image,
        }
    }

    #[test]
    fn clip_calibration_uses_an_early_frame_that_shows_a_penalty_box() {
        // The old sampler started at 20% of the clip, so a wide opening view
        // with both penalty areas was never scored.
        let wide = synthetic_broadcast_frame();
        let mid = synthetic_midfield_frame();
        let mut frames = vec![frame_from_image(0, wide)];
        for index in 1..20 {
            frames.push(frame_from_image(index, mid.clone()));
        }
        let auto = auto_calibrate_frames(&frames).expect("clip should calibrate");
        assert_eq!(
            auto.calibration.basis,
            CalibrationBasis::PitchLines,
            "a penalty-box frame at the start of the clip should beat a later centre-circle fit, confidence {}",
            auto.confidence
        );
        assert!(auto.confidence >= MIN_RELIABLE_LINE_CONFIDENCE);
    }

    fn draw_left_penalty_arc(image: &mut RgbImage) {
        // Left penalty arc, centre at the left penalty spot. Only the right
        // half of that arc sits inside this midfield crop (x from 30 to 78).
        let spot_x = crate::pitch_mapping::PENALTY_SPOT_DISTANCE;
        let radius = crate::pitch_mapping::CENTER_CIRCLE_RADIUS;
        let steps = 80;
        for i in 0..steps {
            let a0 = -1.2 + 2.4 * i as f64 / steps as f64;
            let a1 = -1.2 + 2.4 * (i + 1) as f64 / steps as f64;
            let p0 = (
                spot_x + radius * a0.cos(),
                PITCH_WIDTH / 2.0 + radius * a0.sin(),
            );
            let p1 = (
                spot_x + radius * a1.cos(),
                PITCH_WIDTH / 2.0 + radius * a1.sin(),
            );
            if p0.0 >= 30.0 && p0.0 <= 78.0 && p1.0 >= 30.0 && p1.0 <= 78.0 {
                draw_midfield_segment(image, p0, p1);
            }
        }
    }

    fn flip_horizontal(image: &RgbImage) -> RgbImage {
        let mut flipped = RgbImage::new(image.width(), image.height());
        for y in 0..image.height() {
            for x in 0..image.width() {
                flipped.put_pixel(image.width() - 1 - x, y, *image.get_pixel(x, y));
            }
        }
        flipped
    }

    #[test]
    fn a_visible_penalty_arc_orients_the_left_goal() {
        let mut image = synthetic_midfield_frame();
        draw_left_penalty_arc(&mut image);
        let auto = calibrate_image(&image).expect("arc frame should calibrate");
        assert!(auto.used_pitch_lines, "confidence {}", auto.confidence);
        let mapper = PitchMapper::from_calibration(auto.calibration).unwrap();
        let (u_left, v_left) = project_midfield(36.0, 34.0);
        let (u_right, v_right) = project_midfield(70.0, 34.0);
        let left = mapper.image_to_pitch(u_left, v_left);
        let right = mapper.image_to_pitch(u_right, v_right);
        assert!(
            left.x < right.x,
            "the penalty arc is on the left, so image-left should be the left goal, got left {:.1} right {:.1}",
            left.x,
            right.x
        );
        assert!(
            left.x < PITCH_LENGTH / 2.0 && right.x > PITCH_LENGTH / 2.0,
            "oriented points should stay on their own halves, left {:.1} right {:.1}",
            left.x,
            right.x
        );
    }

    #[test]
    fn a_penalty_arc_on_the_right_of_the_picture_maps_to_the_right_goal() {
        // Markings are the same at both ends, so the diagram follows the
        // picture: the goal on the right of the frame is the right goal.
        // The arc is what anchors that end. The circle alone cannot.
        let mut image = synthetic_midfield_frame();
        draw_left_penalty_arc(&mut image);
        let image = flip_horizontal(&image);
        let auto = calibrate_image(&image).expect("flipped arc frame should calibrate");
        assert!(auto.used_pitch_lines, "confidence {}", auto.confidence);
        let mapper = PitchMapper::from_calibration(auto.calibration).unwrap();
        let (u_left, v_left) = project_midfield(36.0, 34.0);
        let (u_right, v_right) = project_midfield(70.0, 34.0);
        let width = image.width() as f64;
        let arc_side = mapper.image_to_pitch(width - 1.0 - u_left, v_left);
        let other_side = mapper.image_to_pitch(width - 1.0 - u_right, v_right);
        assert!(
            arc_side.x > other_side.x,
            "the arc is on the right of the picture, so that side should be the right goal, got arc-side {:.1} other-side {:.1}",
            arc_side.x,
            other_side.x
        );
        assert!(
            arc_side.x > PITCH_LENGTH / 2.0,
            "the visible arc should land in the right half, got {:.1}",
            arc_side.x
        );
    }

    fn shift_image_x(image: &RgbImage, dx: i32) -> RgbImage {
        let mut shifted = RgbImage::from_pixel(image.width(), image.height(), Rgb([12, 16, 20]));
        for y in 0..image.height() {
            for x in 0..image.width() {
                let src_x = x as i32 - dx;
                if src_x >= 0 && (src_x as u32) < image.width() {
                    shifted.put_pixel(x, y, *image.get_pixel(src_x as u32, y));
                }
            }
        }
        shifted
    }

    #[test]
    fn each_frame_keeps_its_own_line_fit_when_the_camera_moves() {
        let first = synthetic_midfield_frame();
        let dx = 80;
        let later = shift_image_x(&first, dx);
        let frames = vec![
            frame_from_image(0, first.clone()),
            frame_from_image(1, later),
        ];
        let clip = calibrate_image(&first).expect("opening frame should calibrate");
        let fitted = frame_calibrations(&frames, &clip.calibration);
        assert_eq!(
            fitted.maps.len(),
            2,
            "both midfield frames should keep a line fit"
        );
        assert_eq!(fitted.own_fits, 2);
        let mut mapper =
            crate::pitch_mapping::PitchMapper::from_calibration(clip.calibration).unwrap();
        mapper.attach_frame_calibrations(fitted.maps);
        mapper.set_own_frame_fits(fitted.own_fits);
        assert_eq!(mapper.frame_map_count(), 2);
        assert_eq!(mapper.own_frame_fits(), 2);
        let (u, v) = project_midfield(52.5, 34.0);
        let first_spot = mapper.image_to_pitch_at(0, u, v);
        let later_spot = mapper.image_to_pitch_at(1, u + dx as f64, v);
        let stale = mapper.image_to_pitch(u + dx as f64, v);
        assert!(
            (first_spot.x - 52.5).abs() < 3.0 && (first_spot.y - 34.0).abs() < 3.0,
            "opening centre spot mapped to ({:.1}, {:.1})",
            first_spot.x,
            first_spot.y
        );
        assert!(
            (later_spot.x - 52.5).abs() < 3.0 && (later_spot.y - 34.0).abs() < 3.0,
            "shifted centre spot mapped to ({:.1}, {:.1})",
            later_spot.x,
            later_spot.y
        );
        assert!(
            (stale.x - 52.5).abs() > 4.0,
            "the opening homography should miss the shifted centre spot, got {:.1}",
            stale.x
        );
    }

    #[test]
    fn manual_landmarks_override_an_automatic_calibration() {
        let image = grass_outline_without_lines();
        let auto = calibrate_image(&image).expect("auto");
        let mut manual = HomographyCalibration::default();
        manual.mode = CalibrationMode::Manual;
        manual.basis = CalibrationBasis::ManualLandmarks;
        manual.image_points = [
            Some(Point2D { x: 11.0, y: 22.0 }),
            Some(Point2D { x: 33.0, y: 22.0 }),
            Some(Point2D { x: 44.0, y: 55.0 }),
            Some(Point2D { x: 10.0, y: 55.0 }),
        ];
        let chosen = prefer_manual_calibration(&manual, auto.calibration);
        assert_eq!(chosen.mode, CalibrationMode::Manual);
        assert_eq!(chosen.basis, CalibrationBasis::ManualLandmarks);
        assert!((chosen.image_points[0].unwrap().x - 11.0).abs() < 1e-6);
    }
}

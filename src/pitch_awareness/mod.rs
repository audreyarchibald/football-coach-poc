// pitch_awareness/mod.rs — Automatic pitch and field-area inference

mod lines;

use crate::pitch_mapping::{
    CalibrationBasis, CalibrationMode, HomographyCalibration, Point2D, PITCH_LENGTH, PITCH_WIDTH,
};
use crate::video_processor::{FrameAccess, VideoFrame};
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
    frames: &(impl FrameAccess + ?Sized),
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
        let scene = frames.with_frame(idx, infer_scene_awareness);
        let confidence = scene.as_ref().map(tactical_view_score).unwrap_or(0.0);
        if confidence > best_confidence {
            best_confidence = confidence;
            best_scene = scene.clone();
        }
        samples.push((idx, frames.timestamp_secs(idx), confidence));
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
    filter_pitch_indices(frames, reference_scene, min_confidence)
        .into_iter()
        .map(|index| frames[index].clone())
        .collect()
}

/// Indices of frames that still look like live pitch views.
pub fn filter_pitch_indices(
    frames: &(impl FrameAccess + ?Sized),
    reference_scene: &SceneAwareness,
    min_confidence: f32,
) -> Vec<usize> {
    (0..frames.len())
        .filter(|&index| {
            frames.with_frame(index, |frame| {
                let Some(scene) = infer_scene_awareness(frame) else {
                    return false;
                };
                let same_goal_side = matches!(
                    (reference_scene.goal_side_hint, scene.goal_side_hint),
                    (GoalSideHint::Unknown, _)
                        | (_, GoalSideHint::Unknown)
                        | (GoalSideHint::Left, GoalSideHint::Left)
                        | (GoalSideHint::Right, GoalSideHint::Right)
                );
                let compatible_shape =
                    (scene.field_mask_ratio - reference_scene.field_mask_ratio).abs() < 0.35;
                tactical_view_score(&scene) >= min_confidence && same_goal_side && compatible_shape
            })
        })
        .collect()
}

pub fn build_detection_sampling_plan(
    frames: &[VideoFrame],
    sample_every_n: usize,
) -> Vec<VideoFrame> {
    detection_sample_indices(frames.len(), sample_every_n)
        .into_iter()
        .map(|index| frames[index].clone())
        .collect()
}

pub fn detection_sample_indices(frame_count: usize, sample_every_n: usize) -> Vec<usize> {
    if frame_count == 0 {
        return Vec::new();
    }
    let step = sample_every_n.max(1);
    (0..frame_count).step_by(step).collect()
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
    frames: &(impl FrameAccess + ?Sized),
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

    let start_secs = frames.timestamp_secs(start_idx);
    let end_secs = frames.timestamp_secs(end_idx);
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
    frames: &(impl FrameAccess + ?Sized),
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
            current.end_secs = frames.timestamp_secs(current.end_idx);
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
pub fn auto_calibrate_frames(frames: &(impl FrameAccess + ?Sized)) -> Option<AutoPitchCalibration> {
    if frames.is_empty() {
        return None;
    }

    let mut best_wide: Option<(usize, AutoPitchCalibration)> = None;
    let mut best_circle: Option<AutoPitchCalibration> = None;
    let mut best_grass: Option<AutoPitchCalibration> = None;
    for index in sample_calibration_frames(frames.len()) {
        let Some(auto) = frames.with_frame(index, calibrate_frame) else {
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
        let width_ok = frames
            .with_frame(index, |frame| {
                estimated_pitch_width_m(&frame.image, &lines.calibration)
            })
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
    frames: &(impl FrameAccess + ?Sized),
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
    for index in 0..frames.len() {
        let fitted = frames.with_frame(index, |frame| {
            calibrate_frame(frame).and_then(|auto| {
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
            })
        });
        own.push(fitted);
    }
    reject_fits_that_jump_while_the_picture_holds(frames, clip, &mut own);
    // Borrowing can still put two different maps on neighbouring frames when
    // the camera is holding still. Drop the fit that caused that jump and fill
    // again, a few times, so a held picture keeps one map.
    for _ in 0..6 {
        let filled = fill_missing_fits(frames, &own);
        if !drop_filled_jumps_while_the_picture_holds(frames, &filled, &mut own) {
            break;
        }
    }
    let own_fits = own.iter().filter(|fitted| fitted.is_some()).count();
    if own_fits == 0 {
        return FrameCalibrationSet {
            maps: Vec::new(),
            own_fits: 0,
        };
    }
    let mut filled = fill_missing_fits(frames, &own);
    // Dropping a fit can walk the disagreement forward through a held stretch
    // instead of removing it. After the last fill, neighbouring frames that
    // still look almost unchanged keep the previous map when the new fit jumps.
    keep_maps_continuous_while_the_picture_barely_moves(frames, &mut filled);
    replace_maps_whose_painted_width_left_the_pitch(frames, clip, &mut filled);
    let maps = (0..frames.len())
        .zip(filled)
        .filter_map(|(index, calibration)| {
            calibration.map(|calibration| (frames.source_index(index), calibration))
        })
        .collect();
    FrameCalibrationSet { maps, own_fits }
}

/// A held picture may shift by this many pixels on the grass. A slow broadcast
/// pan of 2–3 px barely changes the mean pixel difference, so hold is the
/// shift of the grass, not that average.
const PICTURE_HOLD_SHIFT_PX: i32 = 1;
/// Search radius of the grass-shift match. A result at this edge means the
/// camera may have moved farther than the search can see.
const PICTURE_SHIFT_SEARCH_PX: i32 = 16;
/// A mapped probe should not jump this many metres when the picture only
/// drifted a few pixels. A 2 px pan is real camera motion, and it still
/// cannot move the centre of the pitch by several metres.
const HELD_MAP_JUMP_M: f64 = 3.0;

/// A broadcast frame can fit two different sets of lines. When the picture
/// barely moves, the mapped pitch must not jump. A centre-circle fit that
/// disagrees with a nearby pitch-line fit is the weaker map. A fit that
/// disagrees with most nearby frames is dropped so the nearest stable fit
/// can be borrowed.
fn reject_fits_that_jump_while_the_picture_holds(
    frames: &(impl FrameAccess + ?Sized),
    clip: &HomographyCalibration,
    own: &mut [Option<HomographyCalibration>],
) {
    if clip.basis == CalibrationBasis::PitchLines {
        let snapshot = own.to_vec();
        for index in 0..snapshot.len() {
            let Some(current) = snapshot[index].as_ref() else {
                continue;
            };
            if current.basis != CalibrationBasis::CenterCircle {
                continue;
            }
            let start = index.saturating_sub(12);
            let end = (index + 13).min(snapshot.len());
            let disagrees = (start..end).any(|other| {
                if other == index {
                    return false;
                }
                let Some(neighbour) = snapshot[other].as_ref() else {
                    return false;
                };
                neighbour.basis == CalibrationBasis::PitchLines
                    && fits_disagree_while_picture_holds(frames, index, other, current, neighbour)
            });
            if disagrees {
                own[index] = None;
            }
        }
    }

    let snapshot = own.to_vec();
    for index in 0..snapshot.len() {
        let Some(current) = snapshot[index].as_ref() else {
            continue;
        };
        let mut agree = 0usize;
        let mut disagree = 0usize;
        let start = index.saturating_sub(4);
        let end = (index + 5).min(snapshot.len());
        for other in start..end {
            if other == index {
                continue;
            }
            let Some(neighbour) = snapshot[other].as_ref() else {
                continue;
            };
            if !picture_moved_little(frames, index, other) {
                continue;
            }
            if frames
                .with_frame(index, |frame| {
                    mapped_probe_jump_m(current, neighbour, &frame.image)
                })
                .is_some_and(|jump| jump > HELD_MAP_JUMP_M)
            {
                disagree += 1;
            } else {
                agree += 1;
            }
        }
        if disagree >= 2 && disagree > agree {
            own[index] = None;
        }
    }
    // A run of bad fits can agree with each other and survive the vote. Once a
    // stable fit is kept, a later fit that jumps while the picture holds is
    // still the bad one.
    let mut last: Option<(usize, HomographyCalibration)> = None;
    for index in 0..own.len() {
        let Some(current) = own[index].clone() else {
            continue;
        };
        if let Some((previous_index, previous)) = last.as_ref() {
            if fits_disagree_while_picture_holds(frames, index, *previous_index, &current, previous)
            {
                // Pitch lines beat a centre-circle fit. Dropping the later
                // line fit left the held stretch on the weaker map.
                if basis_rank(current.basis) > basis_rank(previous.basis) {
                    own[*previous_index] = None;
                } else {
                    own[index] = None;
                    continue;
                }
            }
        }
        last = Some((index, current));
    }
}

fn fits_disagree_while_picture_holds(
    frames: &(impl FrameAccess + ?Sized),
    current_index: usize,
    neighbour_index: usize,
    current: &HomographyCalibration,
    neighbour: &HomographyCalibration,
) -> bool {
    picture_moved_little(frames, current_index, neighbour_index)
        && current_index < frames.len()
        && frames
            .with_frame(current_index, |frame| {
                mapped_probe_jump_m(current, neighbour, &frame.image)
            })
            .is_some_and(|jump| jump > HELD_MAP_JUMP_M)
}

fn picture_holds(frames: &(impl FrameAccess + ?Sized), left: usize, right: usize) -> bool {
    picture_shift_between(frames, left, right)
        .is_some_and(|shift| shift.abs() <= PICTURE_HOLD_SHIFT_PX)
}

/// True when the grass shifted less than the search radius. A slow pan is not
/// a held picture, and it still cannot explain a multi-metre map jump.
fn picture_moved_little(frames: &(impl FrameAccess + ?Sized), left: usize, right: usize) -> bool {
    picture_shift_between(frames, left, right)
        .is_some_and(|shift| shift.abs() < PICTURE_SHIFT_SEARCH_PX)
}

fn picture_shift_between(
    frames: &(impl FrameAccess + ?Sized),
    left: usize,
    right: usize,
) -> Option<i32> {
    if left >= frames.len() || right >= frames.len() {
        return None;
    }
    frames.with_frame(left, |a| {
        frames.with_frame(right, |b| picture_shift_px(&a.image, &b.image))
    })
}

fn basis_rank(basis: CalibrationBasis) -> u8 {
    match basis {
        CalibrationBasis::PitchLines | CalibrationBasis::ManualLandmarks => 3,
        CalibrationBasis::CenterCircle => 2,
        CalibrationBasis::GrassEdges => 1,
    }
}

/// Horizontal shift of the grass, in pixels. Positive means the later picture
/// moved right. Advertising boards are left out: their LEDs change while the
/// camera holds still.
///
/// Each column is averaged down the grass band, then the later profile is
/// slid against the earlier one. Sampling every few pixels missed a thin
/// halfway line, so a 3 px pan looked like a held picture.
fn picture_shift_px(left: &RgbImage, right: &RgbImage) -> Option<i32> {
    if left.width() != right.width() || left.height() != right.height() || left.width() < 48 {
        return None;
    }
    let y0 = left.height() * 28 / 100;
    let y1 = left.height() * 72 / 100;
    if y1 <= y0 + 4 {
        return None;
    }
    let width = left.width() as usize;
    let mut left_profile = vec![0f64; width];
    let mut right_profile = vec![0f64; width];
    let mut rows = 0u32;
    let mut y = y0;
    while y < y1 {
        for x in 0..left.width() {
            let a = left.get_pixel(x, y);
            let b = right.get_pixel(x, y);
            left_profile[x as usize] +=
                (u16::from(a[0]) + u16::from(a[1]) + u16::from(a[2])) as f64;
            right_profile[x as usize] +=
                (u16::from(b[0]) + u16::from(b[1]) + u16::from(b[2])) as f64;
        }
        rows += 1;
        y += 2;
    }
    if rows == 0 {
        return None;
    }
    let scale = 1.0 / (f64::from(rows) * 3.0);
    for value in left_profile.iter_mut().chain(right_profile.iter_mut()) {
        *value *= scale;
    }

    let max_shift = PICTURE_SHIFT_SEARCH_PX;
    let mut best_shift = 0i32;
    let mut best_score = f64::INFINITY;
    let mut zero_score = f64::INFINITY;
    for shift in -max_shift..=max_shift {
        let mut sum = 0f64;
        let mut count = 0u32;
        let start = max_shift;
        let end = left.width() as i32 - max_shift;
        for x in start..end {
            let other = (x + shift) as usize;
            sum += (left_profile[x as usize] - right_profile[other]).abs();
            count += 1;
        }
        if count == 0 {
            return None;
        }
        let score = sum / f64::from(count);
        if shift == 0 {
            zero_score = score;
        }
        if score < best_score {
            best_score = score;
            best_shift = shift;
        }
    }
    // A match at the edge of the search, or a match that never lined up, means
    // the camera moved farther than this comparison can measure. Calling that
    // a small drift froze an 80 px pan onto the opening map.
    if best_shift.abs() == max_shift || best_score > 1.6 {
        return None;
    }
    // Flat grass matches at many shifts. Only call it a pan when a sideways
    // shift fits clearly better than leaving the picture where it is.
    if zero_score <= best_score + 0.35 {
        Some(0)
    } else {
        Some(best_shift)
    }
}

fn picture_change(left: &RgbImage, right: &RgbImage) -> Option<f64> {
    if left.width() != right.width() || left.height() != right.height() || left.width() == 0 {
        return None;
    }
    let mut sum = 0u64;
    let mut count = 0u64;
    let mut y = 0;
    while y < left.height() {
        let mut x = 0;
        while x < left.width() {
            let a = left.get_pixel(x, y);
            let b = right.get_pixel(x, y);
            sum += a[0].abs_diff(b[0]) as u64
                + a[1].abs_diff(b[1]) as u64
                + a[2].abs_diff(b[2]) as u64;
            count += 3;
            x += 8;
        }
        y += 8;
    }
    (count > 0).then_some(sum as f64 / count as f64)
}

/// How far the same picture points move when two fits are applied.
///
/// Landmark pixels can stay put while the rest of the frame maps several
/// metres away, so the check uses points spread across the picture.
fn mapped_probe_jump_m(
    current: &HomographyCalibration,
    neighbour: &HomographyCalibration,
    image: &RgbImage,
) -> Option<f64> {
    let current_mapper =
        crate::pitch_mapping::PitchMapper::from_calibration_logged(current.clone(), false).ok()?;
    let neighbour_mapper =
        crate::pitch_mapping::PitchMapper::from_calibration_logged(neighbour.clone(), false)
            .ok()?;
    let width = image.width() as f64;
    let height = image.height() as f64;
    let probes = [
        (width * 0.50, height * 0.55),
        (width * 0.30, height * 0.45),
        (width * 0.70, height * 0.45),
        (width * 0.35, height * 0.70),
        (width * 0.65, height * 0.70),
    ];
    let mut jumps = Vec::new();
    for (x, y) in probes {
        let here = current_mapper.image_to_pitch(x, y);
        let there = neighbour_mapper.image_to_pitch(x, y);
        if here.x.is_finite() && there.x.is_finite() {
            let dx = here.x - there.x;
            let dy = here.y - there.y;
            jumps.push((dx * dx + dy * dy).sqrt());
        }
    }
    if jumps.len() < 3 {
        return None;
    }
    jumps.into_iter().max_by(|a, b| a.total_cmp(b))
}

/// A 3 px step is still too small to explain a multi-metre map jump. A 4 px
/// step is the slow pan that must be allowed to take a new fit.
const SMALL_PICTURE_STEP_PX: i32 = 3;

/// A held picture, or a 2–3 px step, cannot move the pitch by several metres.
/// Keep the previous map in those cases when its painted width is still
/// plausible. A slow pan can take a same-basis refit once the camera has left
/// the frame that owns the current map. Reusing a map must not move that owner
/// onto the latest frame, or a pan that looks held never leaves it.
fn keep_maps_continuous_while_the_picture_barely_moves(
    frames: &(impl FrameAccess + ?Sized),
    filled: &mut [Option<HomographyCalibration>],
) {
    let mut anchor: Option<usize> = None;
    for index in 0..frames.len() {
        let Some(current) = filled[index].clone() else {
            continue;
        };
        let Some(anchor_index) = anchor else {
            anchor = Some(index);
            continue;
        };
        let Some(previous) = filled[index - 1].clone() else {
            anchor = Some(index);
            continue;
        };
        let jump = frames.with_frame(index, |frame| {
            mapped_probe_jump_m(&current, &previous, &frame.image)
        });
        let same_map = jump.is_some_and(|jump| jump <= HELD_MAP_JUMP_M);
        if same_map {
            // Reusing the same map must not move the owner onto this frame.
            // Otherwise a slow pan that looks held never leaves the owner.
            continue;
        }
        if jump.is_some_and(|jump| jump > HELD_MAP_JUMP_M)
            && frames.with_frame(index, |frame| {
                kept_map_width_is_plausible(&frame.image, &previous)
            })
        {
            let held = picture_holds(frames, index - 1, index);
            let small_step = picture_step_is_small(frames, index - 1, index);
            let still_near_owner = picture_moved_little(frames, anchor_index, index);
            let basis_change = current.basis != previous.basis;
            let isolated = !next_map_agrees(frames, filled, index, &current);
            // A held picture must not jump. A 2–3 px pan can take a same-basis
            // refit once the camera has left the owner, but a basis switch on
            // that small step is the jump that moved 08fd33 by about 6 m.
            if held || (small_step && (still_near_owner || basis_change || isolated)) {
                filled[index] = Some(previous);
                continue;
            }
        }
        let Some(kept) = filled[anchor_index].clone() else {
            anchor = Some(index);
            continue;
        };
        if picture_moved_little(frames, anchor_index, index)
            && frames
                .with_frame(index, |frame| {
                    mapped_probe_jump_m(&current, &kept, &frame.image)
                })
                .is_some_and(|jump| jump > HELD_MAP_JUMP_M)
        {
            filled[index] = Some(kept);
            continue;
        }
        anchor = Some(index);
    }
}

fn next_map_agrees(
    frames: &(impl FrameAccess + ?Sized),
    filled: &[Option<HomographyCalibration>],
    index: usize,
    current: &HomographyCalibration,
) -> bool {
    let Some(next) = filled.get(index + 1).and_then(|slot| slot.as_ref()) else {
        return false;
    };
    if index >= frames.len() {
        return false;
    }
    frames
        .with_frame(index, |frame| {
            mapped_probe_jump_m(current, next, &frame.image)
        })
        .is_some_and(|jump| jump <= HELD_MAP_JUMP_M)
}

fn picture_step_is_small(frames: &(impl FrameAccess + ?Sized), left: usize, right: usize) -> bool {
    picture_shift_between(frames, left, right)
        .is_some_and(|shift| shift.abs() <= SMALL_PICTURE_STEP_PX)
}

fn kept_map_width_is_plausible(image: &RgbImage, calibration: &HomographyCalibration) -> bool {
    estimated_pitch_width_m(image, calibration)
        .map(|width| (62.0..74.0).contains(&width))
        .unwrap_or(true)
}

/// A slow zoom can look like a held picture, so an earlier map stays on a
/// later frame after the painted touchlines no longer measure near 68 m.
/// Put that frame's own fit back when the fit still measures the touchlines
/// and the new map does not jump while the picture holds.
fn replace_maps_whose_painted_width_left_the_pitch(
    frames: &(impl FrameAccess + ?Sized),
    clip: &HomographyCalibration,
    filled: &mut [Option<HomographyCalibration>],
) {
    let Ok(clip_mapper) = crate::pitch_mapping::PitchMapper::from_calibration(clip.clone()) else {
        return;
    };
    for index in 0..frames.len() {
        let Some(current) = filled[index].as_ref() else {
            continue;
        };
        let Some(width) = frames.with_frame(index, |frame| {
            estimated_pitch_width_m(&frame.image, current)
        }) else {
            continue;
        };
        if (62.0..74.0).contains(&width) {
            continue;
        }
        let candidate = frames
            .with_frame(index, |frame| {
                own_fit_with_plausible_width(frame, &clip_mapper)
            })
            .or_else(|| nearest_map_with_plausible_width(frames, filled, index));
        let Some(candidate) = candidate else {
            continue;
        };
        // 08fd33 frame 232 holds still. The kept map's painted width left 68 m,
        // and the replacement fit measured near 68 m while moving the pitch by
        // several metres. A held picture keeps the previous map.
        if replacement_jumps_while_the_picture_holds(frames, filled, index, &candidate) {
            continue;
        }
        filled[index] = Some(candidate);
    }
}

fn replacement_jumps_while_the_picture_holds(
    frames: &(impl FrameAccess + ?Sized),
    filled: &[Option<HomographyCalibration>],
    index: usize,
    candidate: &HomographyCalibration,
) -> bool {
    if index == 0 {
        return false;
    }
    let Some(previous) = filled[index - 1].as_ref() else {
        return false;
    };
    if !picture_moved_little(frames, index - 1, index) {
        return false;
    }
    frames
        .with_frame(index, |frame| {
            mapped_probe_jump_m(candidate, previous, &frame.image)
        })
        .is_some_and(|jump| jump > HELD_MAP_JUMP_M)
}

fn own_fit_with_plausible_width(
    frame: &VideoFrame,
    clip_mapper: &crate::pitch_mapping::PitchMapper,
) -> Option<HomographyCalibration> {
    let auto = calibrate_frame(frame)?;
    if auto.confidence < MIN_RELIABLE_LINE_CONFIDENCE
        || auto.calibration.basis.measurements_are_approximate()
        || auto.calibration.line_correspondences.len() < 4
    {
        return None;
    }
    let mut calibration = auto.calibration;
    if orientation_differs(&calibration, clip_mapper, frame) {
        mirror_pitch_x(&mut calibration);
    }
    let width = estimated_pitch_width_m(&frame.image, &calibration)?;
    (62.0..74.0).contains(&width).then_some(calibration)
}

fn nearest_map_with_plausible_width(
    frames: &(impl FrameAccess + ?Sized),
    filled: &[Option<HomographyCalibration>],
    index: usize,
) -> Option<HomographyCalibration> {
    for distance in 1..filled.len() {
        for neighbour in [index.checked_sub(distance), index.checked_add(distance)]
            .into_iter()
            .flatten()
        {
            let Some(calibration) = filled.get(neighbour).and_then(|slot| slot.as_ref()) else {
                continue;
            };
            let Some(width) = frames.with_frame(index, |frame| {
                estimated_pitch_width_m(&frame.image, calibration)
            }) else {
                continue;
            };
            if (62.0..74.0).contains(&width) {
                return Some(calibration.clone());
            }
        }
    }
    None
}

fn fill_missing_fits(
    frames: &(impl FrameAccess + ?Sized),
    own: &[Option<HomographyCalibration>],
) -> Vec<Option<HomographyCalibration>> {
    let mut filled = own.to_vec();
    // While the picture holds, keep the previous map. The nearest own fit can
    // sit on the other side of a bad frame and disagree by several metres.
    for index in 1..filled.len() {
        if filled[index].is_none()
            && filled[index - 1].is_some()
            && picture_holds(frames, index - 1, index)
        {
            filled[index] = filled[index - 1].clone();
        }
    }
    for index in (0..filled.len().saturating_sub(1)).rev() {
        if filled[index].is_none()
            && filled[index + 1].is_some()
            && picture_holds(frames, index, index + 1)
        {
            filled[index] = filled[index + 1].clone();
        }
    }
    for index in 0..own.len() {
        if filled[index].is_some() {
            continue;
        }
        let mut chosen = None;
        for distance in 1..own.len() {
            if index >= distance {
                if let Some(calibration) = &own[index - distance] {
                    chosen = Some(calibration.clone());
                    break;
                }
            }
            if index + distance < own.len() {
                if let Some(calibration) = &own[index + distance] {
                    chosen = Some(calibration.clone());
                    break;
                }
            }
        }
        filled[index] = chosen;
    }
    filled
}

/// After a fill, neighbouring frames can still disagree while the picture holds.
/// Drop the own fit that produced the later map, unless that later map already
/// agrees with the next held frame and the earlier map does not.
fn drop_filled_jumps_while_the_picture_holds(
    frames: &(impl FrameAccess + ?Sized),
    filled: &[Option<HomographyCalibration>],
    own: &mut [Option<HomographyCalibration>],
) -> bool {
    let mut dropped = false;
    for index in 1..frames.len() {
        let (Some(previous), Some(current)) = (filled[index - 1].as_ref(), filled[index].as_ref())
        else {
            continue;
        };
        if !picture_moved_little(frames, index - 1, index) {
            continue;
        }
        let Some(jump) = frames.with_frame(index, |frame| {
            mapped_probe_jump_m(current, previous, &frame.image)
        }) else {
            continue;
        };
        if jump <= HELD_MAP_JUMP_M {
            continue;
        }
        let later_is_stable = index + 1 < frames.len()
            && picture_moved_little(frames, index, index + 1)
            && filled[index + 1].as_ref().is_some_and(|next| {
                frames
                    .with_frame(index, |frame| {
                        mapped_probe_jump_m(current, next, &frame.image)
                    })
                    .is_some_and(|next_jump| next_jump <= HELD_MAP_JUMP_M)
            });
        let previous_rank = basis_rank(previous.basis);
        let current_rank = basis_rank(current.basis);
        let drop_at = if current_rank > previous_rank && own[index - 1].is_some() {
            index - 1
        } else if later_is_stable && own[index - 1].is_some() && current_rank >= previous_rank {
            index - 1
        } else if own[index].is_some() {
            index
        } else if own[index - 1].is_some() {
            index - 1
        } else {
            // Both maps were borrowed. Drop the nearer own fit that supplied
            // the weaker map so the held stretch can keep the stronger one.
            let prefer_later = current_rank > previous_rank;
            let mut source = None;
            for distance in 1..own.len() {
                let earlier = index
                    .checked_sub(distance)
                    .filter(|slot| own[*slot].is_some());
                let later = (index + distance < own.len() && own[index + distance].is_some())
                    .then_some(index + distance);
                source = if prefer_later {
                    earlier.or(later)
                } else {
                    later.or(earlier)
                };
                if source.is_some() {
                    break;
                }
            }
            let Some(source) = source else {
                continue;
            };
            source
        };
        if own[drop_at].is_some() {
            own[drop_at] = None;
            dropped = true;
        }
    }
    dropped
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

    fn zoom_image(image: &RgbImage, factor: f32) -> RgbImage {
        let width = image.width();
        let height = image.height();
        let mut zoomed = RgbImage::from_pixel(width, height, Rgb([12, 16, 20]));
        let cx = (width as f32 - 1.0) * 0.5;
        let cy = (height as f32 - 1.0) * 0.5;
        for y in 0..height {
            for x in 0..width {
                let src_x = cx + (x as f32 - cx) / factor;
                let src_y = cy + (y as f32 - cy) / factor;
                if src_x >= 0.0 && src_y >= 0.0 && src_x < width as f32 && src_y < height as f32 {
                    zoomed.put_pixel(x, y, *image.get_pixel(src_x as u32, src_y as u32));
                }
            }
        }
        zoomed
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
    fn a_slow_pan_is_not_treated_as_a_held_picture() {
        // Broadcast grass barely changes under a 3 px pan, so a mean pixel
        // difference can stay under the old hold cutoff. The halfway line
        // still moves, and the pitch map has to move with it.
        let mut first = RgbImage::from_pixel(640, 360, Rgb([36, 128, 48]));
        for y in 40..320 {
            for x in 318..322 {
                first.put_pixel(x, y, Rgb([230, 230, 230]));
            }
        }
        let still = first.clone();
        let panned = shift_image_x(&first, 3);
        let frames = vec![
            frame_from_image(0, first),
            frame_from_image(1, still),
            frame_from_image(2, panned),
        ];
        assert!(
            picture_holds(&frames, 0, 1),
            "an unchanged picture should count as a hold"
        );
        let change = picture_change(&frames[1].image, &frames[2].image).unwrap();
        assert!(
            change < 14.0,
            "this pan is the case a pixel-change hold misses, mad {change:.1}"
        );
        assert!(
            !picture_holds(&frames, 1, 2),
            "a 3 px pan should not count as a hold, mad {change:.1}"
        );
        assert!(
            picture_moved_little(&frames, 1, 2),
            "a 3 px pan is still too small to explain a multi-metre map jump"
        );
    }

    #[test]
    fn a_width_replacement_does_not_jump_while_the_picture_holds() {
        // 08fd33 frame 232: the picture holds, the kept map's painted width
        // leaves 68 m, and the replacement fit jumps the pitch by several
        // metres. A held picture must keep the previous map.
        let first = synthetic_broadcast_frame();
        let clip = calibrate_image(&first).expect("broadcast frame should calibrate");
        let scaled = scale_image_y(&first, 1.09);
        let frames = vec![
            frame_from_image(0, first.clone()),
            frame_from_image(1, scaled.clone()),
            frame_from_image(2, scaled.clone()),
        ];
        assert!(
            picture_moved_little(&frames, 0, 1),
            "a vertical scale should still look like a held picture"
        );
        let stale = estimated_pitch_width_m(&scaled, &clip.calibration)
            .expect("the opening map should still measure a width");
        assert!(
            !(62.0..74.0).contains(&stale),
            "the opening map should miss the scaled touchlines, width {stale:.1}"
        );
        let mapper = PitchMapper::from_calibration(clip.calibration.clone()).unwrap();
        assert!(
            own_fit_with_plausible_width(&frames[1], &mapper).is_none(),
            "this scaled frame should not offer its own plausible fit"
        );
        let wider = scale_image_y(&first, 1.10);
        let neighbour = own_fit_with_plausible_width(&frame_from_image(2, wider), &mapper)
            .expect("the wider frame should still fit");
        let mut jumping = neighbour;
        mirror_pitch_x(&mut jumping);
        let jump_width = estimated_pitch_width_m(&scaled, &jumping)
            .expect("the mirrored neighbour should still measure a width");
        assert!(
            (62.0..74.0).contains(&jump_width),
            "the mirrored neighbour should look plausible by width alone, width {jump_width:.1}"
        );
        let jump =
            mapped_probe_jump_m(&jumping, &clip.calibration, &scaled).expect("mirrored jump");
        assert!(
            jump > HELD_MAP_JUMP_M,
            "the mirrored neighbour should move the pitch, jumped {jump:.1} m"
        );

        let mut filled = vec![
            Some(clip.calibration.clone()),
            Some(clip.calibration.clone()),
            Some(jumping),
        ];
        replace_maps_whose_painted_width_left_the_pitch(&frames, &clip.calibration, &mut filled);
        let kept = filled[1].as_ref().expect("scaled frame should keep a map");
        let kept_jump = mapped_probe_jump_m(kept, &clip.calibration, &scaled).expect("kept jump");
        assert!(
            kept_jump <= HELD_MAP_JUMP_M,
            "a held picture should not take a width replacement that jumps, jumped {kept_jump:.1} m"
        );
    }

    fn scale_image_y(image: &RgbImage, factor: f32) -> RgbImage {
        let width = image.width();
        let height = image.height();
        let mut scaled = RgbImage::from_pixel(width, height, Rgb([12, 16, 20]));
        let cy = (height as f32 - 1.0) * 0.5;
        for y in 0..height {
            let src_y = cy + (y as f32 - cy) / factor;
            if src_y < 0.0 || src_y >= height as f32 {
                continue;
            }
            for x in 0..width {
                scaled.put_pixel(x, y, *image.get_pixel(x, src_y as u32));
            }
        }
        scaled
    }

    #[test]
    fn a_borrowed_map_is_replaced_when_the_zoom_moves_the_painted_width() {
        // A slow zoom can look like a held picture. The earlier map then stays
        // on the later frame after the painted touchlines no longer measure
        // near 68 m. That frame's own fit still does.
        let first = synthetic_broadcast_frame();
        let clip = calibrate_image(&first).expect("broadcast frame should calibrate");
        let zoomed = zoom_image(&first, 1.12);
        let stale = estimated_pitch_width_m(&zoomed, &clip.calibration)
            .expect("the opening map should still measure a width on the zoomed frame");
        assert!(
            !(62.0..74.0).contains(&stale),
            "the opening map should miss the zoomed touchlines, width {stale:.1}"
        );
        let frames = vec![frame_from_image(0, first), frame_from_image(1, zoomed)];
        let mut filled = vec![
            Some(clip.calibration.clone()),
            Some(clip.calibration.clone()),
        ];
        replace_maps_whose_painted_width_left_the_pitch(&frames, &clip.calibration, &mut filled);
        let kept = filled[1].as_ref().expect("zoomed frame should keep a map");
        let width = estimated_pitch_width_m(&frames[1].image, kept)
            .expect("replacement map should measure a width");
        assert!(
            (62.0..74.0).contains(&width),
            "the zoomed frame should take a map that still measures the touchlines, width {width:.1}"
        );
    }

    #[test]
    fn a_zoom_does_not_keep_a_map_whose_painted_width_left_the_pitch() {
        // 08fd33 frames 60-91: the camera zooms in. A sideways hold check still
        // calls that a held picture, and the earlier pitch-line map is kept
        // after its painted width has left 68 m.
        let first = synthetic_broadcast_frame();
        let clip = calibrate_image(&first).expect("broadcast frame should calibrate");
        assert_eq!(clip.calibration.basis, CalibrationBasis::PitchLines);
        let mut frames = vec![frame_from_image(0, first.clone())];
        for step in 1..=10 {
            let factor = 1.0 + step as f32 * 0.025;
            frames.push(frame_from_image(step as u64, zoom_image(&first, factor)));
        }
        let fitted = frame_calibrations(&frames, &clip.calibration);
        let mut mapper = PitchMapper::from_calibration(clip.calibration).unwrap();
        mapper.attach_frame_calibrations(fitted.maps);
        for frame in &frames {
            let width = estimated_pitch_width_at(&frame.image, &mapper, frame.index)
                .unwrap_or_else(|| panic!("frame {} should have a painted width", frame.index));
            assert!(
                (62.0..74.0).contains(&width),
                "frame {} painted width {width:.1} m left the pitch",
                frame.index
            );
        }
    }

    #[test]
    fn a_held_picture_keeps_the_same_pitch_map() {
        let image = synthetic_midfield_frame();
        let frames = vec![
            frame_from_image(0, image.clone()),
            frame_from_image(1, image.clone()),
            frame_from_image(2, image),
        ];
        let clip = calibrate_image(&frames[0].image).expect("midfield frame should calibrate");
        let fitted = frame_calibrations(&frames, &clip.calibration);
        assert_eq!(fitted.maps.len(), 3);
        let mut mapper = PitchMapper::from_calibration(clip.calibration).unwrap();
        mapper.attach_frame_calibrations(fitted.maps);
        let (u, v) = project_midfield(52.5, 34.0);
        let first = mapper.image_to_pitch_at(0, u, v);
        let later = mapper.image_to_pitch_at(2, u, v);
        let jump = ((first.x - later.x).powi(2) + (first.y - later.y).powi(2)).sqrt();
        assert!(
            jump < 1.0,
            "a still picture should not move the centre spot, jumped {jump:.1} m"
        );
    }

    #[test]
    fn a_slow_drift_keeps_the_pitch_map_when_the_next_fit_jumps() {
        // The camera can drift a few pixels while each neighbouring frame
        // still looks almost unchanged. A later fit that mirrors the pitch
        // must not replace the map just because the drift has passed the
        // opening frame.
        let image = synthetic_midfield_frame();
        let clip = calibrate_image(&image).expect("midfield frame should calibrate");
        let good = clip.calibration;
        let mut bad = good.clone();
        mirror_pitch_x(&mut bad);
        let jump = mapped_probe_jump_m(&bad, &good, &image).expect("mirrored jump");
        assert!(
            jump > HELD_MAP_JUMP_M,
            "a mirrored fit should move the pitch, jumped {jump:.1} m"
        );

        let mut frames = vec![frame_from_image(0, image.clone())];
        for (offset, dx) in [2, 4, 6, 6].into_iter().enumerate() {
            frames.push(frame_from_image(
                (offset + 1) as u64,
                shift_image_x(&image, dx),
            ));
        }
        let drift = picture_shift_between(&frames, 0, 3).expect("drift from the opening frame");
        assert!(
            drift.abs() > 4,
            "the camera should have drifted away from the opening frame, shift {drift}"
        );
        assert!(
            picture_moved_little(&frames, 3, 4),
            "the last two frames should still look almost unchanged"
        );

        let mut filled = vec![Some(good.clone()); frames.len()];
        for slot in filled.iter_mut().skip(1) {
            *slot = Some(bad.clone());
        }
        keep_maps_continuous_while_the_picture_barely_moves(&frames, &mut filled);
        let kept = filled[4].as_ref().expect("kept map");
        let kept_jump = mapped_probe_jump_m(kept, &good, &frames[4].image).expect("kept jump");
        assert!(
            kept_jump < 1.0,
            "a slow drift should not let the held picture take the mirrored map, jumped {kept_jump:.1} m"
        );
    }

    #[test]
    fn a_held_neighbour_keeps_the_map_after_the_anchor_has_drifted() {
        // 08fd33 frames 528-529 and 0bfacc frames 284-285 hold still, but the
        // owning frame is already more than a search radius away. The next fit
        // must not jump just because the opening comparison can no longer see
        // the drift.
        let image = synthetic_midfield_frame();
        let clip = calibrate_image(&image).expect("midfield frame should calibrate");
        let good = clip.calibration;
        let mut bad = good.clone();
        mirror_pitch_x(&mut bad);

        let mut frames = vec![frame_from_image(0, image.clone())];
        for step in 1..=6 {
            frames.push(frame_from_image(
                step as u64,
                shift_image_x(&image, step * 3),
            ));
        }
        // The camera then holds. A 3 px step is a slow pan, and that pan must
        // still be able to take a new map once the owner has left the search.
        let held = frames.last().expect("drifted frame").image.clone();
        frames.push(frame_from_image(frames.len() as u64, held));
        let last = frames.len() - 1;
        assert!(
            !picture_moved_little(&frames, 0, last - 1),
            "the frame before the hold should have left the opening search"
        );
        assert!(
            !picture_moved_little(&frames, 0, last),
            "the last frame should have left the opening search"
        );
        assert!(
            picture_holds(&frames, last - 1, last),
            "the last two frames should still be a held picture"
        );

        // While the camera is still near the opening frame, a disagreeing fit
        // is rejected and the opening map stays. After the camera has left,
        // the pan frames keep that map. The held frame then faces a jump the
        // opening comparison can no longer measure.
        let mut filled = vec![Some(good.clone()); frames.len()];
        for (index, slot) in filled.iter_mut().enumerate().skip(1) {
            if index < last && picture_moved_little(&frames, 0, index) {
                *slot = Some(bad.clone());
            }
        }
        filled[last] = Some(bad.clone());
        keep_maps_continuous_while_the_picture_barely_moves(&frames, &mut filled);
        let kept = filled[last].as_ref().expect("kept map");
        let kept_jump = mapped_probe_jump_m(kept, &good, &frames[last].image).expect("kept jump");
        assert!(
            kept_jump < 1.0,
            "a held neighbour should keep the previous map after the anchor drifted, jumped {kept_jump:.1} m"
        );
    }

    #[test]
    fn a_pan_after_a_held_jump_can_take_a_new_pitch_map() {
        // A rejected jump must not freeze the opening map through a later pan.
        // Consecutive frames of a slow pan still look almost unchanged, so the
        // lock has to compare against the frame that owns the kept map.
        let image = synthetic_midfield_frame();
        let clip = calibrate_image(&image).expect("midfield frame should calibrate");
        let good = clip.calibration;
        let mut bad = good.clone();
        mirror_pitch_x(&mut bad);
        let panned = shift_image_x(&image, 80);
        let later = calibrate_image(&panned).expect("panned midfield should calibrate");
        let jump = mapped_probe_jump_m(&later.calibration, &good, &panned).expect("pan jump");
        assert!(
            jump > HELD_MAP_JUMP_M,
            "the panned fit should disagree with the opening map, jumped {jump:.1} m"
        );

        let mut frames = vec![
            frame_from_image(0, image.clone()),
            frame_from_image(1, image.clone()),
        ];
        let mut filled = vec![Some(good.clone()), Some(bad.clone())];
        for step in 1..=20 {
            let dx = step * 4;
            frames.push(frame_from_image(
                (step + 1) as u64,
                shift_image_x(&image, dx),
            ));
            // Keep a disagreeing map on the early pan so a consecutive-frame
            // lock cannot quietly recover, then give the later frames the fit
            // that belongs to the panned view.
            if dx < 44 {
                filled.push(Some(bad.clone()));
            } else {
                filled.push(Some(later.calibration.clone()));
            }
        }

        let last = frames.len() - 1;
        assert!(
            picture_moved_little(&frames, last - 1, last),
            "each step of this pan should still look almost unchanged"
        );
        assert!(
            !picture_moved_little(&frames, 0, last),
            "the last frame should have left the opening picture"
        );

        keep_maps_continuous_while_the_picture_barely_moves(&frames, &mut filled);
        let kept = filled[last].as_ref().expect("kept map");
        let kept_jump =
            mapped_probe_jump_m(kept, &later.calibration, &frames[last].image).expect("kept jump");
        assert!(
            kept_jump < 1.0,
            "a pan after a held jump should take the later fit, jumped {kept_jump:.1} m from it"
        );
        let mapper = PitchMapper::from_calibration(kept.clone()).unwrap();
        let (u, v) = project_midfield(52.5, 34.0);
        let spot = mapper.image_to_pitch(u + 80.0, v);
        assert!(
            (spot.x - 52.5).abs() < 3.0 && (spot.y - 34.0).abs() < 3.0,
            "a pan after a held jump should map the moved centre spot, got ({:.1}, {:.1})",
            spot.x,
            spot.y
        );
    }

    #[test]
    fn a_held_picture_after_a_missed_pan_can_take_the_new_map() {
        // 0bfacc frames 65-355 look held from one frame to the next, but the
        // camera has already left the opening view. Keeping the opening map
        // through that stretch froze the pitch, then jumped when a later pan
        // was finally detected.
        let image = synthetic_midfield_frame();
        let clip = calibrate_image(&image).expect("midfield frame should calibrate");
        let good = clip.calibration;
        let panned = shift_image_x(&image, 80);
        let later = calibrate_image(&panned).expect("panned midfield should calibrate");
        let jump = mapped_probe_jump_m(&later.calibration, &good, &panned).expect("pan jump");
        assert!(
            jump > HELD_MAP_JUMP_M,
            "the panned fit should disagree with the opening map, jumped {jump:.1} m"
        );

        let mut frames = vec![frame_from_image(0, image.clone())];
        let mut filled = vec![Some(good.clone())];
        for step in 1..=20 {
            frames.push(frame_from_image(
                step as u64,
                shift_image_x(&image, step * 4),
            ));
            filled.push(Some(good.clone()));
        }
        for extra in 0..3 {
            frames.push(frame_from_image((21 + extra) as u64, panned.clone()));
            filled.push(Some(later.calibration.clone()));
        }

        let last = frames.len() - 1;
        let hold_start = last - 2;
        assert!(
            picture_holds(&frames, hold_start, last),
            "the last frames should be a held picture"
        );
        assert!(
            !picture_moved_little(&frames, 0, last),
            "the held picture should have left the opening view"
        );

        keep_maps_continuous_while_the_picture_barely_moves(&frames, &mut filled);
        let kept = filled[last].as_ref().expect("kept map");
        let kept_jump = mapped_probe_jump_m(kept, &good, &frames[last].image).expect("kept jump");
        assert!(
            kept_jump < 1.0,
            "a held picture should not jump to a new map, jumped {kept_jump:.1} m from the kept map"
        );
    }

    #[test]
    fn a_slow_pan_after_the_owner_has_drifted_can_take_a_new_map() {
        // 0bfacc pans by about 2–3 px a frame. Locking every such step onto the
        // previous map froze the opening homography through the pan, even after
        // the camera had left the frame that owned that map.
        let image = synthetic_midfield_frame();
        let clip = calibrate_image(&image).expect("midfield frame should calibrate");
        let good = clip.calibration;
        let mut bad = good.clone();
        mirror_pitch_x(&mut bad);
        let panned = shift_image_x(&image, 90);
        let later = calibrate_image(&panned).expect("panned midfield should calibrate");
        let jump = mapped_probe_jump_m(&later.calibration, &good, &panned).expect("pan jump");
        assert!(
            jump > HELD_MAP_JUMP_M,
            "the panned fit should disagree with the opening map, jumped {jump:.1} m"
        );

        let mut frames = vec![
            frame_from_image(0, image.clone()),
            frame_from_image(1, image.clone()),
        ];
        let mut filled = vec![Some(good.clone()), Some(bad.clone())];
        for step in 1..=30 {
            let dx = step * 3;
            frames.push(frame_from_image(
                (step + 1) as u64,
                shift_image_x(&image, dx),
            ));
            if dx < 48 {
                filled.push(Some(bad.clone()));
            } else {
                filled.push(Some(later.calibration.clone()));
            }
        }

        let last = frames.len() - 1;
        assert!(
            picture_step_is_small(&frames, last - 1, last),
            "each step of this pan should still be a small grass shift"
        );
        assert!(
            !picture_holds(&frames, last - 1, last),
            "a 3 px pan should not count as a held picture"
        );
        assert!(
            !picture_moved_little(&frames, 0, last),
            "the last frame should have left the opening picture"
        );

        keep_maps_continuous_while_the_picture_barely_moves(&frames, &mut filled);
        let kept = filled[last].as_ref().expect("kept map");
        let kept_jump =
            mapped_probe_jump_m(kept, &later.calibration, &frames[last].image).expect("kept jump");
        assert!(
            kept_jump < 1.0,
            "a slow pan should take the later fit once the owner has drifted, jumped {kept_jump:.1} m from it"
        );
        let mapper = PitchMapper::from_calibration(kept.clone()).unwrap();
        let (u, v) = project_midfield(52.5, 34.0);
        let spot = mapper.image_to_pitch(u + 90.0, v);
        assert!(
            (spot.x - 52.5).abs() < 3.0 && (spot.y - 34.0).abs() < 3.0,
            "a slow pan should map the moved centre spot, got ({:.1}, {:.1})",
            spot.x,
            spot.y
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

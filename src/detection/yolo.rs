// detection/yolo.rs — YOLOv8/v11 ONNX inference via ort crate

use super::config::{
    apply_model_facts, canonical_class, class_threshold, DetectorConfig, ModelFacts,
    DEFAULT_INPUT_SIZE,
};
use super::letterbox::{letterbox_image, map_box_from_model, Letterbox};
use super::{is_person_class, Detection, FrameDetections, COCO_SPORTS_BALL};
use crate::video_processor::VideoFrame;
use anyhow::Result;
use image::RgbImage;
use log::{debug, info};
use ndarray::{Array, ArrayView};
use ort::session::Session;
use std::path::Path;

/// YOLO detector wrapper
pub struct YoloDetector {
    session: Session,
    config: DetectorConfig,
    note: String,
    /// Last kept ball centre, used to drop a second ball-like box on the next frame.
    last_ball: Option<(f32, f32)>,
    ball_misses: u32,
}

/// A ball can jump this far between frames and still be the same ball.
const BALL_CONTINUITY_PX: f32 = 180.0;

impl YoloDetector {
    /// Create a new YOLO detector from an ONNX model file and a class/threshold config.
    pub fn new(model_path: &Path, config: &DetectorConfig) -> Result<Self> {
        info!("Loading YOLO model from: {}", model_path.display());

        let session = Session::builder()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let mut config = config.clone();
        if config.input_size == 0 {
            config.input_size = DEFAULT_INPUT_SIZE;
        }
        let facts = facts_from_session(&session);
        let note = apply_model_facts(&mut config, &facts);

        info!(
            "YOLO model loaded (input {}x{}). {note}",
            config.input_size, config.input_size
        );

        Ok(Self {
            session,
            config,
            note,
            last_ball: None,
            ball_misses: 0,
        })
    }

    pub fn config(&self) -> &DetectorConfig {
        &self.config
    }

    pub fn note(&self) -> &str {
        &self.note
    }

    /// Letterbox an RGB image into the square YOLO input.
    fn preprocess(&self, img: &RgbImage) -> (Array<f32, ndarray::Ix4>, Letterbox) {
        let (canvas, letterbox) = letterbox_image(img, self.config.input_size);
        let size = letterbox.input_size as usize;
        let mut input = Array::zeros((1, 3, size, size));

        for y in 0..size {
            for x in 0..size {
                let pixel = canvas.get_pixel(x as u32, y as u32);
                input[[0, 0, y, x]] = pixel[0] as f32 / 255.0;
                input[[0, 1, y, x]] = pixel[1] as f32 / 255.0;
                input[[0, 2, y, x]] = pixel[2] as f32 / 255.0;
            }
        }

        (input, letterbox)
    }

    /// Run detection on a single frame
    pub fn detect_frame(&mut self, frame: &VideoFrame) -> Result<FrameDetections> {
        let (input_tensor, letterbox) = self.preprocess(&frame.image);

        let input_value =
            ort::value::Value::from_array(input_tensor).map_err(|e| anyhow::anyhow!("{e}"))?;

        let outputs = self
            .session
            .run(ort::inputs!["images" => input_value])
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        // YOLOv8 output shape: [1, 84, 8400] (for COCO 80 classes)
        // Extract output and convert to owned array to release the session borrow
        let output = outputs
            .values()
            .next()
            .ok_or_else(|| anyhow::anyhow!("No output from YOLO model"))?;

        let output_array = output
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .into_owned();

        // Drop outputs to release the mutable borrow on session
        drop(outputs);

        let output_view = output_array.view();
        let mut detections = decode_predictions(
            &output_view,
            frame.image.width() as f32,
            frame.image.height() as f32,
            &letterbox,
            &self.config,
        );
        // A larger canvas finds the match ball more often, and it also lights up
        // a few flat grass patches, runoff marks, and thin line streaks.
        // Those are not the ball.
        drop_flat_grass_balls(&mut detections, &frame.image);
        drop_runoff_marks(&mut detections, &frame.image);
        drop_line_streak_balls(&mut detections, &frame.image);
        drop_people_on_the_boards(&mut detections, &frame.image);
        let kept_ball = detections
            .iter()
            .any(|det| det.class_id == COCO_SPORTS_BALL);
        self.last_ball = keep_one_ball(&mut detections, self.last_ball);
        drop_person_boxes_on_the_ball(&mut detections);
        if kept_ball {
            self.ball_misses = 0;
        } else {
            self.ball_misses = self.ball_misses.saturating_add(1);
            if self.ball_misses > 12 {
                self.last_ball = None;
            }
        }

        Ok(FrameDetections {
            frame_index: frame.index,
            timestamp_secs: frame.timestamp_secs,
            detections,
        })
    }

    /// Run detection on multiple frames (batch processing)
    pub fn detect_frames<F>(
        &mut self,
        frames: &[VideoFrame],
        mut on_progress: F,
    ) -> Result<Vec<FrameDetections>>
    where
        F: FnMut(f32),
    {
        info!("Running YOLO detection on {} frames...", frames.len());
        let mut results = Vec::with_capacity(frames.len());

        for (i, frame) in frames.iter().enumerate() {
            let dets = self.detect_frame(frame)?;
            on_progress((i + 1) as f32 / frames.len().max(1) as f32);
            if i % 30 == 0 {
                debug!(
                    "Processed frame {}/{} — {} detections",
                    i + 1,
                    frames.len(),
                    dets.detections.len()
                );
            }
            results.push(dets);
        }

        info!("Detection complete: {} frames processed", results.len());
        Ok(results)
    }
}

/// Post-process YOLO output: extract boxes, apply class thresholds, NMS.
fn decode_predictions(
    output: &ArrayView<f32, ndarray::IxDyn>,
    orig_width: f32,
    orig_height: f32,
    letterbox: &Letterbox,
    config: &DetectorConfig,
) -> Vec<Detection> {
    let mut raw_detections: Vec<Detection> = Vec::new();

    // Ultralytics export is [1, 4 + num_classes, N]. Some converters swap the last two axes.
    let shape = output.shape();
    let Some((features_first, num_features, num_predictions)) = prediction_layout(shape) else {
        return raw_detections;
    };
    let at = |feature: usize, prediction: usize| -> f32 {
        if features_first {
            output[[0, feature, prediction]]
        } else {
            output[[0, prediction, feature]]
        }
    };

    for i in 0..num_predictions {
        let cx = at(0, i);
        let cy = at(1, i);
        let w = at(2, i);
        let h = at(3, i);

        let mut best_class = 0u32;
        let mut best_score = 0.0f32;
        for c in 4..num_features {
            let score = at(c, i);
            if score > best_score {
                best_score = score;
                best_class = (c - 4) as u32;
            }
        }

        let Some(kind) = canonical_class(best_class, &config.classes) else {
            continue;
        };
        let threshold = class_threshold(kind, config);
        if !best_score.is_finite() || best_score < threshold {
            continue;
        }

        let Some(bbox) = map_box_from_model(cx, cy, w, h, letterbox, orig_width, orig_height)
        else {
            continue;
        };

        raw_detections.push(Detection {
            bbox,
            confidence: best_score,
            class_id: kind.id(),
            class_name: kind.name().to_string(),
        });
    }

    nms(&mut raw_detections, config.iou_threshold);
    debug!("Post-NMS: {} detections", raw_detections.len());
    raw_detections
}

/// Drop a ball box whose pixels are flat grass. A real ball is brighter than the
/// pitch around it and is not a uniform green patch. The cut sits below the
/// contrast of the balls kept on the broadcast clips, so a small white ball stays.
fn drop_flat_grass_balls(detections: &mut Vec<Detection>, image: &RgbImage) {
    detections.retain(|det| {
        det.class_id != COCO_SPORTS_BALL || !ball_patch_is_flat_grass(image, &det.bbox)
    });
}

fn ball_patch_is_flat_grass(image: &RgbImage, bbox: &crate::detection::BBox) -> bool {
    let width = image.width() as i32;
    let height = image.height() as i32;
    if width <= 0 || height <= 0 {
        return false;
    }
    let x1 = (bbox.x1.floor() as i32).clamp(0, width - 1);
    let y1 = (bbox.y1.floor() as i32).clamp(0, height - 1);
    let x2 = (bbox.x2.ceil() as i32).clamp(x1 + 1, width);
    let y2 = (bbox.y2.ceil() as i32).clamp(y1 + 1, height);

    let mut sum = 0.0f32;
    let mut sum_sq = 0.0f32;
    let mut peak = 0.0f32;
    let mut count = 0u32;
    for y in y1..y2 {
        for x in x1..x2 {
            let value = luma(image.get_pixel(x as u32, y as u32));
            sum += value;
            sum_sq += value * value;
            peak = peak.max(value);
            count += 1;
        }
    }
    if count < 4 {
        return false;
    }
    let mean = sum / count as f32;
    let variance = (sum_sq / count as f32 - mean * mean).max(0.0);
    let std = variance.sqrt();

    let pad = 6;
    let sx1 = (x1 - pad).max(0);
    let sy1 = (y1 - pad).max(0);
    let sx2 = (x2 + pad).min(width);
    let sy2 = (y2 + pad).min(height);
    let mut surround_sum = 0.0f32;
    let mut surround_count = 0u32;
    for y in sy1..sy2 {
        for x in sx1..sx2 {
            if x >= x1 && x < x2 && y >= y1 && y < y2 {
                continue;
            }
            surround_sum += luma(image.get_pixel(x as u32, y as u32));
            surround_count += 1;
        }
    }
    let surround = if surround_count == 0 {
        mean
    } else {
        surround_sum / surround_count as f32
    };
    std < 20.0 && (peak - surround) < 70.0
}

fn luma(pixel: &image::Rgb<u8>) -> f32 {
    0.299 * pixel[0] as f32 + 0.587 * pixel[1] as f32 + 0.114 * pixel[2] as f32
}

/// Drop a ball box that sits on the runoff between the far boards and the
/// touchline. Broadcast boards carry small bright marks, and the larger canvas
/// sometimes calls one of those the ball. A real ball on the pitch is below
/// that touchline, including a ball travelling along the far side.
fn drop_runoff_marks(detections: &mut Vec<Detection>, image: &RgbImage) {
    detections
        .retain(|det| det.class_id != COCO_SPORTS_BALL || !ball_is_runoff_mark(image, &det.bbox));
}

fn ball_is_runoff_mark(image: &RgbImage, bbox: &crate::detection::BBox) -> bool {
    let (cx, cy) = bbox.center();
    let Some(board) = local_board_bottom(image, cx) else {
        return false;
    };
    // The false marks sit in a narrow band just under the boards. A ball on
    // the pitch, even near the far touchline, is lower than this band.
    if cy <= board as f32 || cy >= board as f32 + 23.0 {
        return false;
    }
    let Some(line) = touchline_below_boards(image, board, cx) else {
        return false;
    };
    cy < line as f32
}

/// Drop a person box that is the ball. The detector sometimes labels the ball
/// as a player as well, and that short box can become its own player id. A
/// real player standing on the ball is much taller, so the boxes barely overlap.
fn drop_person_boxes_on_the_ball(detections: &mut Vec<Detection>) {
    let Some(ball) = detections
        .iter()
        .find(|det| det.class_id == COCO_SPORTS_BALL)
        .map(|det| det.bbox)
    else {
        return;
    };
    detections.retain(|det| {
        if !is_person_class(det.class_id) {
            return true;
        }
        det.bbox.iou(&ball) < 0.45
    });
}

/// Drop a person box that sits mostly on the advertising boards. The detector
/// labels figures printed on those boards, and the box often spills a few
/// pixels onto the grass. A player on the far touchline has most of the box
/// below that grass line.
fn drop_people_on_the_boards(detections: &mut Vec<Detection>, image: &RgbImage) {
    detections.retain(|det| {
        if !is_person_class(det.class_id) {
            return true;
        }
        let (cx, _) = det.bbox.center();
        let Some(grass) = local_board_bottom(image, cx) else {
            return true;
        };
        let height = (det.bbox.y2 - det.bbox.y1).max(1.0);
        let below = det.bbox.y2 - grass as f32;
        below >= height * 0.6
    });
}

fn pixel_is_grass(pixel: &image::Rgb<u8>) -> bool {
    let r = pixel[0] as i16;
    let g = pixel[1] as i16;
    let b = pixel[2] as i16;
    g > r + 10 && g > b + 6 && g > 40
}

/// First row, under the far boards, where the strip around `cx` is grass.
fn local_board_bottom(image: &RgbImage, cx: f32) -> Option<u32> {
    let width = image.width();
    let height = image.height();
    if width < 8 || height < 80 {
        return None;
    }
    let x1 = (cx as i32 - 30).clamp(0, width as i32 - 1) as u32;
    let x2 = (cx as i32 + 30).clamp(x1 as i32 + 1, width as i32) as u32;
    let y_end = height.min(400).saturating_sub(6);
    for y in 50..y_end {
        let mut grass = 0u32;
        let mut count = 0u32;
        for row in y..y + 6 {
            for x in x1..x2 {
                if pixel_is_grass(image.get_pixel(x, row)) {
                    grass += 1;
                }
                count += 1;
            }
        }
        if count > 0 && grass as f32 / count as f32 > 0.7 {
            return Some(y);
        }
    }
    None
}

/// A thin bright horizontal line just below the boards, sampled beside the box
/// so the mark itself is not treated as the touchline.
fn touchline_below_boards(image: &RgbImage, board: u32, cx: f32) -> Option<u32> {
    let width = image.width() as i32;
    let height = image.height() as i32;
    let mut spans: Vec<(i32, i32)> = Vec::new();
    if cx as i32 - 40 > 20 {
        spans.push(((cx as i32 - 220).max(10), cx as i32 - 40));
    }
    if cx as i32 + 40 < width - 20 {
        spans.push((cx as i32 + 40, (cx as i32 + 220).min(width - 10)));
    }
    if spans.is_empty() {
        return None;
    }
    let y_end = (board as i32 + 36).min(height - 8);
    let mut best_y = None;
    let mut best = 0.0f32;
    for y in (board as i32 + 8)..y_end {
        let mut bright = 0u32;
        let mut count = 0u32;
        for &(x1, x2) in &spans {
            for x in x1..x2 {
                if x < 0 || x >= width || y < 3 || y + 3 >= height {
                    continue;
                }
                let luma_here = luma(image.get_pixel(x as u32, y as u32));
                let luma_up = luma(image.get_pixel(x as u32, (y - 3) as u32));
                let luma_down = luma(image.get_pixel(x as u32, (y + 3) as u32));
                if luma_here > luma_up + 12.0 && luma_here > luma_down + 12.0 && luma_here > 90.0 {
                    bright += 1;
                }
                count += 1;
            }
        }
        if count == 0 {
            continue;
        }
        let frac = bright as f32 / count as f32;
        if frac > best {
            best = frac;
            best_y = Some(y as u32);
        }
    }
    if best < 0.28 {
        None
    } else {
        best_y
    }
}

/// Drop a ball box whose bright core is a thin horizontal streak. A pitch line
/// can light up as a ball; a real ball, even a small one, is taller than that.
fn drop_line_streak_balls(detections: &mut Vec<Detection>, image: &RgbImage) {
    detections.retain(|det| {
        det.class_id != COCO_SPORTS_BALL || !ball_patch_is_line_streak(image, &det.bbox)
    });
}

fn ball_patch_is_line_streak(image: &RgbImage, bbox: &crate::detection::BBox) -> bool {
    let width = image.width() as i32;
    let height = image.height() as i32;
    if width <= 0 || height <= 0 {
        return false;
    }
    let x1 = (bbox.x1.floor() as i32).clamp(0, width - 1);
    let y1 = (bbox.y1.floor() as i32).clamp(0, height - 1);
    let x2 = (bbox.x2.ceil() as i32).clamp(x1 + 1, width);
    let y2 = (bbox.y2.ceil() as i32).clamp(y1 + 1, height);
    let mut min_x = i32::MAX;
    let mut max_x = i32::MIN;
    let mut min_y = i32::MAX;
    let mut max_y = i32::MIN;
    let mut bright = 0u32;
    for y in y1..y2 {
        for x in x1..x2 {
            if luma(image.get_pixel(x as u32, y as u32)) > 150.0 {
                bright += 1;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }
    if bright < 4 {
        return false;
    }
    let bright_w = max_x - min_x + 1;
    let bright_h = max_y - min_y + 1;
    bright_h <= 3 && bright_w >= 8 && bright_w >= bright_h * 3
}

/// Keep one ball. A larger input finds the match ball more often, and it also
/// lights up the odd grass streak or spare ball. The box nearest the previous
/// sighting wins when that sighting is recent; otherwise the higher score wins.
fn keep_one_ball(
    detections: &mut Vec<Detection>,
    previous: Option<(f32, f32)>,
) -> Option<(f32, f32)> {
    let ball_indices: Vec<usize> = detections
        .iter()
        .enumerate()
        .filter(|(_, det)| det.class_id == COCO_SPORTS_BALL)
        .map(|(index, _)| index)
        .collect();
    if ball_indices.is_empty() {
        return previous;
    }
    let chosen = if ball_indices.len() == 1 {
        ball_indices[0]
    } else if let Some(prev) = previous {
        let nearest = *ball_indices
            .iter()
            .min_by(|&&a, &&b| {
                center_distance(detections[a].bbox.center(), prev)
                    .total_cmp(&center_distance(detections[b].bbox.center(), prev))
            })
            .unwrap();
        if center_distance(detections[nearest].bbox.center(), prev) <= BALL_CONTINUITY_PX {
            nearest
        } else {
            *ball_indices
                .iter()
                .max_by(|&&a, &&b| {
                    detections[a]
                        .confidence
                        .total_cmp(&detections[b].confidence)
                })
                .unwrap()
        }
    } else {
        *ball_indices
            .iter()
            .max_by(|&&a, &&b| {
                detections[a]
                    .confidence
                    .total_cmp(&detections[b].confidence)
            })
            .unwrap()
    };
    let kept = detections[chosen].bbox.center();
    let mut index = 0;
    detections.retain(|det| {
        let keep = det.class_id != COCO_SPORTS_BALL || index == chosen;
        index += 1;
        keep
    });
    Some(kept)
}

fn center_distance(a: (f32, f32), b: (f32, f32)) -> f32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

/// `(features_are_axis_1, num_features, num_predictions)`.
///
/// The feature axis is the small one (4 box values plus class scores). The test tensors are
/// short, so a feature count under 5 is rejected and the other axis is used when it fits.
fn prediction_layout(shape: &[usize]) -> Option<(bool, usize, usize)> {
    if shape.len() != 3 || shape[0] != 1 {
        return None;
    }
    let features_first = looks_like_feature_count(shape[1]);
    let predictions_first = looks_like_feature_count(shape[2]);
    match (features_first, predictions_first) {
        (true, false) => Some((true, shape[1], shape[2])),
        (false, true) => Some((false, shape[2], shape[1])),
        (true, true) if shape[1] <= shape[2] => Some((true, shape[1], shape[2])),
        (true, true) => Some((false, shape[2], shape[1])),
        (false, false) => None,
    }
}

fn looks_like_feature_count(size: usize) -> bool {
    (5..=512).contains(&size)
}

fn facts_from_session(session: &Session) -> ModelFacts {
    let mut facts = ModelFacts::default();
    match session.metadata() {
        Ok(metadata) => {
            facts.names = metadata.custom("names");
            facts.imgsz = metadata.custom("imgsz");
            if let Some(license) = metadata.custom("license") {
                info!("ONNX metadata license: {license}");
            }
        }
        Err(err) => debug!("ONNX metadata unavailable: {err}"),
    }
    if let Some(input) = session.inputs().first() {
        facts.input_dims = input.dtype().tensor_shape().map(|shape| shape.to_vec());
    }
    facts
}

/// Greedy Non-Maximum Suppression
fn nms(detections: &mut Vec<Detection>, iou_threshold: f32) {
    detections.retain(|detection| detection.confidence.is_finite() && detection.bbox.is_finite());
    detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));

    let mut keep = vec![true; detections.len()];
    for i in 0..detections.len() {
        if !keep[i] {
            continue;
        }
        for j in (i + 1)..detections.len() {
            if !keep[j] {
                continue;
            }
            if detections[i].class_id == detections[j].class_id
                && detections[i].bbox.iou(&detections[j].bbox) > iou_threshold
            {
                keep[j] = false;
            }
        }
    }

    let mut idx = 0;
    detections.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detection::config::ClassSpec;
    use crate::detection::letterbox::letterbox_params;
    use crate::detection::COCO_SPORTS_BALL;
    use ndarray::Array3;

    fn ball_at(x: f32, y: f32, confidence: f32) -> Detection {
        Detection {
            bbox: crate::detection::BBox {
                x1: x,
                y1: y,
                x2: x + 12.0,
                y2: y + 12.0,
            },
            confidence,
            class_id: COCO_SPORTS_BALL,
            class_name: "Ball".to_string(),
        }
    }

    fn player_at(x: f32, y: f32) -> Detection {
        Detection {
            bbox: crate::detection::BBox {
                x1: x,
                y1: y,
                x2: x + 30.0,
                y2: y + 70.0,
            },
            confidence: 0.8,
            class_id: crate::detection::COCO_PERSON,
            class_name: "Player".to_string(),
        }
    }

    #[test]
    fn one_ball_keeps_the_box_nearest_the_previous_sighting() {
        let mut detections = vec![
            player_at(100.0, 100.0),
            ball_at(400.0, 200.0, 0.22),
            ball_at(180.0, 210.0, 0.41),
        ];
        let kept = keep_one_ball(&mut detections, Some((186.0, 216.0)));
        let balls: Vec<_> = detections
            .iter()
            .filter(|det| det.class_id == COCO_SPORTS_BALL)
            .collect();
        assert_eq!(
            balls.len(),
            1,
            "a spare or false ball must not stay in the frame"
        );
        assert!((balls[0].bbox.center().0 - 186.0).abs() < 1.0);
        assert_eq!(kept, Some(balls[0].bbox.center()));
        assert_eq!(
            detections
                .iter()
                .filter(|det| det.class_name == "Player")
                .count(),
            1
        );
    }

    #[test]
    fn one_ball_without_history_keeps_the_higher_score() {
        let mut detections = vec![ball_at(40.0, 40.0, 0.18), ball_at(300.0, 220.0, 0.55)];
        keep_one_ball(&mut detections, None);
        assert_eq!(detections.len(), 1);
        assert!((detections[0].confidence - 0.55).abs() < 1e-6);
    }

    fn grass_frame() -> image::RgbImage {
        image::RgbImage::from_pixel(80, 60, image::Rgb([46, 120, 52]))
    }

    #[test]
    fn flat_grass_is_not_kept_as_the_ball() {
        let image = grass_frame();
        let mut detections = vec![player_at(10.0, 8.0), ball_at(40.0, 30.0, 0.16)];
        drop_flat_grass_balls(&mut detections, &image);
        assert!(
            detections
                .iter()
                .all(|det| det.class_id != COCO_SPORTS_BALL),
            "a flat grass patch must not stay labelled as the ball"
        );
        assert_eq!(
            detections
                .iter()
                .filter(|det| det.class_name == "Player")
                .count(),
            1
        );
    }

    #[test]
    fn a_bright_ball_on_grass_is_kept() {
        let mut image = grass_frame();
        for y in 32..40 {
            for x in 42..50 {
                image.put_pixel(x, y, image::Rgb([230, 230, 225]));
            }
        }
        let mut detections = vec![ball_at(40.0, 30.0, 0.18)];
        drop_flat_grass_balls(&mut detections, &image);
        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].class_id, COCO_SPORTS_BALL);
    }

    fn boards_and_touchline() -> image::RgbImage {
        let mut image = image::RgbImage::from_pixel(360, 240, image::Rgb([46, 120, 52]));
        for y in 0..48 {
            for x in 0..360 {
                image.put_pixel(x, y, image::Rgb([28, 28, 32]));
            }
        }
        for y in 48..72 {
            for x in 0..360 {
                image.put_pixel(x, y, image::Rgb([62, 128, 64]));
            }
        }
        for x in 0..360 {
            image.put_pixel(x, 72, image::Rgb([230, 230, 230]));
            image.put_pixel(x, 73, image::Rgb([220, 220, 220]));
        }
        image
    }

    fn paint_ball(image: &mut image::RgbImage, x0: u32, y0: u32) {
        for y in y0..y0 + 8 {
            for x in x0..x0 + 8 {
                image.put_pixel(x, y, image::Rgb([236, 236, 230]));
            }
        }
    }

    #[test]
    fn a_mark_between_the_boards_and_the_touchline_is_not_the_ball() {
        let mut image = boards_and_touchline();
        paint_ball(&mut image, 176, 56);
        let mut detections = vec![player_at(20.0, 90.0), ball_at(174.0, 54.0, 0.18)];
        drop_runoff_marks(&mut detections, &image);
        assert!(
            detections
                .iter()
                .all(|det| det.class_id != COCO_SPORTS_BALL),
            "a bright mark on the runoff must not stay labelled as the ball"
        );
        assert_eq!(
            detections
                .iter()
                .filter(|det| det.class_name == "Player")
                .count(),
            1
        );
    }

    #[test]
    fn a_person_box_on_the_ball_is_not_kept_as_a_player() {
        // 08fd33 frames 579-580: the detector labelled the ball as a player,
        // and that short box became its own player id.
        let mut detections = vec![
            player_at(180.0, 100.0),
            Detection {
                bbox: crate::detection::BBox {
                    x1: 524.0,
                    y1: 616.0,
                    x2: 540.0,
                    y2: 634.0,
                },
                confidence: 0.43,
                class_id: crate::detection::COCO_PERSON,
                class_name: "Player".to_string(),
            },
            ball_at(526.0, 618.0, 0.40),
        ];
        drop_person_boxes_on_the_ball(&mut detections);
        assert_eq!(
            detections
                .iter()
                .filter(|det| det.class_name == "Player")
                .count(),
            1,
            "the ball-sized player box must be dropped"
        );
        assert!(
            detections
                .iter()
                .any(|det| det.class_id == COCO_SPORTS_BALL),
            "the ball itself must stay"
        );
        assert!(
            detections.iter().any(|det| det.bbox.y2 > 160.0),
            "a real player standing away from the ball must stay"
        );

        // A player whose feet cover the ball is a tall box. That overlap is
        // small, and the player must stay.
        let mut standing = vec![player_at(520.0, 560.0), ball_at(528.0, 618.0, 0.40)];
        drop_person_boxes_on_the_ball(&mut standing);
        assert_eq!(
            standing
                .iter()
                .filter(|det| det.class_name == "Player")
                .count(),
            1,
            "a player standing on the ball must stay"
        );
    }

    #[test]
    fn a_figure_on_the_boards_is_not_kept_as_a_player() {
        let image = boards_and_touchline();
        let mut detections = vec![player_at(40.0, 8.0), player_at(180.0, 100.0)];
        // The board figure's box ends just onto the grass. Most of it is still
        // on the boards.
        detections[0].bbox.y2 = 56.0;
        drop_people_on_the_boards(&mut detections, &image);
        assert_eq!(detections.len(), 1);
        assert!(
            detections[0].bbox.y2 > 100.0,
            "the player on the grass should stay"
        );
    }

    #[test]
    fn a_ball_on_the_pitch_below_the_touchline_is_kept() {
        let mut image = boards_and_touchline();
        paint_ball(&mut image, 176, 110);
        let mut detections = vec![ball_at(174.0, 108.0, 0.22)];
        drop_runoff_marks(&mut detections, &image);
        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].class_id, COCO_SPORTS_BALL);
    }

    #[test]
    fn a_thin_line_streak_is_not_kept_as_the_ball() {
        let mut image = grass_frame();
        for y in 30..33 {
            for x in 24..36 {
                image.put_pixel(x, y, image::Rgb([230, 230, 225]));
            }
        }
        let mut detections = vec![Detection {
            bbox: crate::detection::BBox {
                x1: 22.0,
                y1: 28.0,
                x2: 38.0,
                y2: 36.0,
            },
            confidence: 0.11,
            class_id: COCO_SPORTS_BALL,
            class_name: "Ball".to_string(),
        }];
        drop_line_streak_balls(&mut detections, &image);
        assert!(
            detections.is_empty(),
            "a thin bright streak must not stay labelled as the ball"
        );
    }

    #[test]
    fn a_round_ball_is_not_treated_as_a_line_streak() {
        let mut image = grass_frame();
        paint_ball(&mut image, 30, 24);
        let mut detections = vec![ball_at(28.0, 22.0, 0.20)];
        drop_line_streak_balls(&mut detections, &image);
        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].class_id, COCO_SPORTS_BALL);
    }

    #[test]
    fn grass_ball_is_dropped_before_the_real_ball_is_chosen() {
        let mut image = grass_frame();
        for y in 22..30 {
            for x in 22..30 {
                image.put_pixel(x, y, image::Rgb([236, 236, 230]));
            }
        }
        // The grass box sits on the previous sighting. The real ball is farther away
        // and would lose if the grass box were still a candidate.
        let mut detections = vec![ball_at(50.0, 30.0, 0.19), ball_at(20.0, 20.0, 0.14)];
        drop_flat_grass_balls(&mut detections, &image);
        keep_one_ball(&mut detections, Some((56.0, 36.0)));
        let balls: Vec<_> = detections
            .iter()
            .filter(|det| det.class_id == COCO_SPORTS_BALL)
            .collect();
        assert_eq!(balls.len(), 1);
        assert!((balls[0].bbox.center().0 - 26.0).abs() < 1.0);
    }

    #[test]
    fn decode_maps_a_letterboxed_ball_and_drops_a_weak_player() {
        let config = DetectorConfig {
            classes: ClassSpec {
                player: vec![0],
                goalkeeper: vec![],
                referee: vec![],
                ball: vec![1],
            },
            ..DetectorConfig::default()
        };
        let letterbox = letterbox_params(1280, 720, 640);
        // Two predictions, 2 classes: box (cx, cy, w, h) then class scores.
        let mut output = Array3::<f32>::zeros((1, 6, 2));
        // Ball near the top of the real image (just under the gray bar at y=140).
        output[[0, 0, 0]] = 100.0;
        output[[0, 1, 0]] = 150.0;
        output[[0, 2, 0]] = 20.0;
        output[[0, 3, 0]] = 20.0;
        output[[0, 4, 0]] = 0.10;
        output[[0, 5, 0]] = 0.22;
        // Player below the player threshold. Stretching would also move the ball's y.
        output[[0, 0, 1]] = 200.0;
        output[[0, 1, 1]] = 300.0;
        output[[0, 2, 1]] = 40.0;
        output[[0, 3, 1]] = 80.0;
        output[[0, 4, 1]] = 0.20;
        output[[0, 5, 1]] = 0.05;

        let view = output.view().into_dyn();
        let dets = decode_predictions(&view, 1280.0, 720.0, &letterbox, &config);
        assert_eq!(dets.len(), 1, "only the ball clears its threshold");
        assert_eq!(dets[0].class_id, COCO_SPORTS_BALL);
        assert_eq!(dets[0].class_name, "Ball");
        let (cx, cy) = dets[0].bbox.center();
        // scale 0.5, pad_top 140. A squash to 640x640 would put cy near 169, not 20.
        assert!(
            (cx - 200.0).abs() < 1e-3,
            "cx={cx} (letterbox scale, not a horizontal squash)"
        );
        assert!(
            (cy - 20.0).abs() < 1e-3,
            "cy={cy} (padding removed; stretching would land near 169)"
        );
    }

    #[test]
    fn decode_keeps_each_football_role_and_accepts_a_transposed_tensor() {
        use crate::detection::config::{football_class_spec, CLASS_GOALKEEPER, CLASS_REFEREE};
        use crate::detection::COCO_PERSON;

        let config = DetectorConfig {
            classes: football_class_spec(),
            conf_threshold: 0.25,
            ball_conf_threshold: 0.10,
            ..DetectorConfig::default()
        };
        let letterbox = letterbox_params(1280, 720, 640);
        // [1, predictions, 4 + 4 classes] — the transposed export layout.
        let mut output = Array3::<f32>::zeros((1, 4, 8));
        let mut write = |prediction: usize, class_slot: usize, score: f32, cx: f32| {
            output[[0, prediction, 0]] = cx;
            output[[0, prediction, 1]] = 200.0;
            output[[0, prediction, 2]] = 30.0;
            output[[0, prediction, 3]] = 40.0;
            output[[0, prediction, 4 + class_slot]] = score;
        };
        write(0, 0, 0.20, 100.0); // ball
        write(1, 1, 0.40, 180.0); // goalkeeper
        write(2, 2, 0.50, 260.0); // player
        write(3, 3, 0.45, 340.0); // referee

        let dets = decode_predictions(
            &output.view().into_dyn(),
            1280.0,
            720.0,
            &letterbox,
            &config,
        );
        let mut names: Vec<_> = dets.iter().map(|det| det.class_name.clone()).collect();
        names.sort();
        assert_eq!(names, vec!["Ball", "Goalkeeper", "Player", "Referee"]);
        let keeper = dets
            .iter()
            .find(|det| det.class_name == "Goalkeeper")
            .unwrap();
        let player = dets.iter().find(|det| det.class_name == "Player").unwrap();
        let referee = dets.iter().find(|det| det.class_name == "Referee").unwrap();
        assert_eq!(keeper.class_id, CLASS_GOALKEEPER);
        assert_eq!(player.class_id, COCO_PERSON);
        assert_eq!(referee.class_id, CLASS_REFEREE);
    }

    #[test]
    fn bundled_coco_onnx_publishes_person_and_ball() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("models/yolov8n.onnx");
        if !path.is_file() {
            return;
        }
        let detector = YoloDetector::new(&path, &DetectorConfig::default())
            .expect("bundled COCO onnx should load");
        assert_eq!(detector.config().classes.player, vec![0]);
        assert_eq!(detector.config().classes.ball, vec![32]);
        assert!(detector.config().classes.goalkeeper.is_empty());
        assert_eq!(detector.config().input_size, 640);
        assert!(detector.config().input_from_graph);
        assert!(
            detector.note().contains("COCO labels from ONNX metadata"),
            "note was: {}",
            detector.note()
        );
    }
}

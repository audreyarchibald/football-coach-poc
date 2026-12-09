// detection/yolo.rs — YOLOv8/v11 ONNX inference via ort crate

use super::config::{canonical_class, CanonicalClass, DetectorConfig, DEFAULT_INPUT_SIZE};
use super::letterbox::{letterbox_image, map_box_from_model, Letterbox};
use super::{Detection, FrameDetections};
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
}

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

        info!(
            "YOLO model loaded successfully (input size: {}x{})",
            config.input_size, config.input_size
        );

        Ok(Self { session, config })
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
        let detections = decode_predictions(
            &output_view,
            frame.image.width() as f32,
            frame.image.height() as f32,
            &letterbox,
            &self.config,
        );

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

    // YOLOv8 output: [1, 4 + num_classes, N]
    let shape = output.shape();
    let (num_features, num_predictions) = if shape.len() == 3 {
        (shape[1], shape[2])
    } else {
        return raw_detections;
    };

    for i in 0..num_predictions {
        let cx = output[[0, 0, i]];
        let cy = output[[0, 1, i]];
        let w = output[[0, 2, i]];
        let h = output[[0, 3, i]];

        let mut best_class = 0u32;
        let mut best_score = 0.0f32;
        for c in 4..num_features {
            let score = output[[0, c, i]];
            if score > best_score {
                best_score = score;
                best_class = (c - 4) as u32;
            }
        }

        let Some(kind) = canonical_class(best_class, &config.classes) else {
            continue;
        };
        let threshold = match kind {
            CanonicalClass::Ball => config.ball_conf_threshold,
            CanonicalClass::Player | CanonicalClass::Referee => config.conf_threshold,
        };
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
}

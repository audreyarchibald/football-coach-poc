// tracker/bytetrack.rs — Simplified ByteTrack implementation
// Uses IoU-based matching with a Kalman-style velocity model

use super::{FrameTracks, TrackedObject, TrackingResult};
use crate::detection::config::{
    DEFAULT_BALL_CONF_THRESHOLD, DEFAULT_CONF_THRESHOLD, DEFAULT_LOW_CONF_THRESHOLD,
};
use crate::detection::{BBox, Detection, FrameDetections, COCO_SPORTS_BALL};
use log::info;
use std::collections::HashMap;

/// Internal track state
#[derive(Debug, Clone)]
struct TrackState {
    id: u32,
    bbox: BBox,
    velocity: (f32, f32), // dx, dy per frame
    confidence: f32,
    class_id: u32,
    class_name: String,
    age: u32,
    time_since_update: u32,
    hits: u32, // total matched detections
}

impl TrackState {
    /// Predict next position using constant velocity model
    fn predict(&mut self) {
        let cx = (self.bbox.x1 + self.bbox.x2) / 2.0 + self.velocity.0;
        let cy = (self.bbox.y1 + self.bbox.y2) / 2.0 + self.velocity.1;
        let w = self.bbox.width();
        let h = self.bbox.height();

        self.bbox = BBox {
            x1: cx - w / 2.0,
            y1: cy - h / 2.0,
            x2: cx + w / 2.0,
            y2: cy + h / 2.0,
        };

        self.age += 1;
        self.time_since_update += 1;
    }

    /// Update track with matched detection
    fn update(&mut self, det: &Detection) {
        // Smooth velocity update (exponential moving average)
        let old_cx = (self.bbox.x1 + self.bbox.x2) / 2.0;
        let old_cy = (self.bbox.y1 + self.bbox.y2) / 2.0;
        let new_cx = (det.bbox.x1 + det.bbox.x2) / 2.0;
        let new_cy = (det.bbox.y1 + det.bbox.y2) / 2.0;

        let alpha = 0.4;
        self.velocity.0 = alpha * (new_cx - old_cx) + (1.0 - alpha) * self.velocity.0;
        self.velocity.1 = alpha * (new_cy - old_cy) + (1.0 - alpha) * self.velocity.1;

        self.bbox = det.bbox;
        self.confidence = det.confidence;
        self.time_since_update = 0;
        self.hits += 1;
    }

    fn to_tracked_object(&self) -> TrackedObject {
        TrackedObject {
            track_id: self.id,
            bbox: self.bbox,
            confidence: self.confidence,
            class_id: self.class_id,
            class_name: self.class_name.clone(),
            age: self.age,
            time_since_update: self.time_since_update,
            velocity: self.velocity,
        }
    }
}

pub struct ByteTracker {
    tracks: Vec<TrackState>,
    next_id: u32,
    max_age: u32,       // max frames without match before removal
    min_hits: u32,      // min hits before track is confirmed
    iou_threshold: f32, // IoU threshold for matching
    /// Detections at or above this can start a new player track.
    high_conf_threshold: f32,
    /// Detections in `[low, high)` only continue a track. They never start one.
    low_conf_threshold: f32,
    /// Ball detections at or above this can start or continue the ball track.
    ball_conf_threshold: f32,
    ball_class_id: u32,
    /// Missing ball frames filled in when the same ball is seen again.
    ball_max_gap: u32,
}

impl ByteTracker {
    pub fn new() -> Self {
        Self::with_params(30, 3, 0.3)
    }

    pub fn with_params(max_age: u32, min_hits: u32, iou_threshold: f32) -> Self {
        Self {
            tracks: Vec::new(),
            next_id: 1,
            max_age,
            min_hits,
            iou_threshold,
            high_conf_threshold: DEFAULT_CONF_THRESHOLD,
            low_conf_threshold: DEFAULT_LOW_CONF_THRESHOLD,
            ball_conf_threshold: DEFAULT_BALL_CONF_THRESHOLD,
            ball_class_id: COCO_SPORTS_BALL,
            ball_max_gap: 8,
        }
    }

    /// Align track birth with the detector slider and the separate ball threshold.
    pub fn set_score_thresholds(&mut self, player_high: f32, ball_min: f32) {
        self.high_conf_threshold = player_high.clamp(0.0, 1.0);
        self.ball_conf_threshold = ball_min.clamp(0.0, 1.0);
        if self.low_conf_threshold > self.high_conf_threshold {
            self.low_conf_threshold = self.high_conf_threshold;
        }
    }

    /// Process a single frame of detections, returns tracked objects
    pub fn update(&mut self, detections: &[Detection]) -> Vec<TrackedObject> {
        for track in &mut self.tracks {
            track.predict();
        }

        let track_indices: Vec<usize> = (0..self.tracks.len()).collect();
        let birth_indices: Vec<usize> = (0..detections.len())
            .filter(|&index| self.can_birth(&detections[index]))
            .collect();

        let (matches, unmatched_tracks, unmatched_births) =
            self.match_groups(&track_indices, &birth_indices, detections);
        for (track_idx, det_idx) in matches {
            self.tracks[track_idx].update(&detections[det_idx]);
        }

        // Second pass: one detection can continue only one unmatched track.
        let low_indices: Vec<usize> = (0..detections.len())
            .filter(|&index| self.is_low_conf(&detections[index]))
            .collect();
        let (low_matches, _, _) = self.match_groups(&unmatched_tracks, &low_indices, detections);
        for (track_idx, det_idx) in low_matches {
            self.tracks[track_idx].update(&detections[det_idx]);
        }

        for det_idx in unmatched_births {
            self.spawn(&detections[det_idx]);
        }

        self.tracks.retain(|t| t.time_since_update <= self.max_age);

        self.tracks
            .iter()
            .filter(|t| self.emit_track(t))
            .map(|t| t.to_tracked_object())
            .collect()
    }

    /// A confirmed track is shown. A ball is shown only on a real detection.
    ///
    /// The velocity prediction used to stay in the output for the whole
    /// `max_age`. Metrics treated that box as the ball, so a ghost sitting on
    /// the last nearby player became the start of a pass. Short holes are
    /// filled afterwards by [`Self::interpolate_ball_gaps`], and only between
    /// two real sightings.
    fn emit_track(&self, track: &TrackState) -> bool {
        if track.class_id == self.ball_class_id {
            return track.time_since_update == 0;
        }
        track.hits >= self.min_hits || track.time_since_update == 0
    }

    fn can_birth(&self, det: &Detection) -> bool {
        if !det.confidence.is_finite() || !det.bbox.is_finite() {
            return false;
        }
        if det.class_id == self.ball_class_id {
            det.confidence >= self.ball_conf_threshold
        } else {
            det.confidence >= self.high_conf_threshold
        }
    }

    fn is_low_conf(&self, det: &Detection) -> bool {
        det.class_id != self.ball_class_id
            && det.confidence.is_finite()
            && det.bbox.is_finite()
            && det.confidence >= self.low_conf_threshold
            && det.confidence < self.high_conf_threshold
    }

    fn spawn(&mut self, det: &Detection) {
        self.tracks.push(TrackState {
            id: self.next_id,
            bbox: det.bbox,
            velocity: (0.0, 0.0),
            confidence: det.confidence,
            class_id: det.class_id,
            class_name: det.class_name.clone(),
            age: 1,
            time_since_update: 0,
            hits: 1,
        });
        self.next_id += 1;
    }

    /// Greedy one-to-one match. Players use IoU. The ball also accepts a nearby center,
    /// because a small fast ball often has no overlap with its previous box.
    fn match_groups(
        &self,
        track_indices: &[usize],
        det_indices: &[usize],
        detections: &[Detection],
    ) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
        let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
        for &track_idx in track_indices {
            for &det_idx in det_indices {
                if let Some(score) = self.pair_score(track_idx, &detections[det_idx]) {
                    pairs.push((track_idx, det_idx, score));
                }
            }
        }
        pairs.sort_by(|a, b| b.2.total_cmp(&a.2));

        let mut used_tracks = vec![false; self.tracks.len()];
        let mut used_dets = vec![false; detections.len()];
        let mut matches = Vec::new();
        for (track_idx, det_idx, _) in pairs {
            if used_tracks[track_idx] || used_dets[det_idx] {
                continue;
            }
            used_tracks[track_idx] = true;
            used_dets[det_idx] = true;
            matches.push((track_idx, det_idx));
        }

        let unmatched_tracks = track_indices
            .iter()
            .copied()
            .filter(|&index| !used_tracks[index])
            .collect();
        let unmatched_dets = det_indices
            .iter()
            .copied()
            .filter(|&index| !used_dets[index])
            .collect();
        (matches, unmatched_tracks, unmatched_dets)
    }

    fn pair_score(&self, track_idx: usize, det: &Detection) -> Option<f32> {
        let track = &self.tracks[track_idx];
        if track.class_id != det.class_id || !track.bbox.is_finite() || !det.bbox.is_finite() {
            return None;
        }
        let iou = track.bbox.iou(&det.bbox);
        if track.class_id == self.ball_class_id {
            let dist = center_dist(&track.bbox, &det.bbox);
            let radius = self.ball_search_radius(track);
            let within_short_gap = track.time_since_update <= self.ball_max_gap && dist <= radius;
            if iou > self.iou_threshold || within_short_gap {
                let closeness = 1.0 - (dist / radius.max(1.0)).min(1.0);
                return Some(iou + closeness);
            }
            return None;
        }
        (iou > self.iou_threshold).then_some(iou)
    }

    fn ball_search_radius(&self, track: &TrackState) -> f32 {
        let speed =
            (track.velocity.0 * track.velocity.0 + track.velocity.1 * track.velocity.1).sqrt();
        let size = track.bbox.width().max(track.bbox.height()).max(8.0);
        let gap = track.time_since_update.max(1) as f32;
        size * 3.0 + speed * gap + 36.0 * gap
    }

    /// Run tracking on all frame detections
    pub fn track_all(&mut self, frame_detections: &[FrameDetections]) -> TrackingResult {
        info!("Running tracker on {} frames...", frame_detections.len());

        let mut frame_tracks = Vec::with_capacity(frame_detections.len());
        let mut track_classes: HashMap<u32, String> = HashMap::new();

        for fd in frame_detections {
            let tracks = self.update(&fd.detections);

            for t in &tracks {
                track_classes
                    .entry(t.track_id)
                    .or_insert_with(|| t.class_name.clone());
            }

            frame_tracks.push(FrameTracks {
                frame_index: fd.frame_index,
                timestamp_secs: fd.timestamp_secs,
                tracks,
            });
        }

        self.interpolate_ball_gaps(&mut frame_tracks);

        let total_tracks = self.next_id - 1;
        info!("Tracking complete: {} unique tracks", total_tracks);

        TrackingResult {
            frame_tracks,
            track_classes,
            total_tracks,
        }
    }

    /// Replace coasted ball boxes in short holes with a straight line between real sightings.
    fn interpolate_ball_gaps(&self, frame_tracks: &mut [FrameTracks]) {
        let mut observations: HashMap<u32, Vec<(usize, BBox)>> = HashMap::new();
        for (index, frame) in frame_tracks.iter().enumerate() {
            for track in &frame.tracks {
                if track.class_id == self.ball_class_id && track.time_since_update == 0 {
                    observations
                        .entry(track.track_id)
                        .or_default()
                        .push((index, track.bbox));
                }
            }
        }

        for (track_id, obs) in observations {
            for pair in obs.windows(2) {
                let (start, start_box) = pair[0];
                let (end, end_box) = pair[1];
                let gap = end.saturating_sub(start).saturating_sub(1);
                if gap == 0 || gap > self.ball_max_gap as usize {
                    continue;
                }
                let Some(template) = frame_tracks[start]
                    .tracks
                    .iter()
                    .find(|track| track.track_id == track_id)
                    .cloned()
                else {
                    continue;
                };
                for index in (start + 1)..end {
                    let t = (index - start) as f32 / (end - start) as f32;
                    let bbox = lerp_bbox(start_box, end_box, t);
                    if let Some(track) = frame_tracks[index]
                        .tracks
                        .iter_mut()
                        .find(|track| track.track_id == track_id)
                    {
                        track.bbox = bbox;
                    } else {
                        let mut synthetic = template.clone();
                        synthetic.bbox = bbox;
                        synthetic.time_since_update = (index - start) as u32;
                        synthetic.age = template.age.saturating_add((index - start) as u32);
                        frame_tracks[index].tracks.push(synthetic);
                    }
                }
            }
        }
    }
}

fn center_dist(a: &BBox, b: &BBox) -> f32 {
    let (ax, ay) = a.center();
    let (bx, by) = b.center();
    let dx = ax - bx;
    let dy = ay - by;
    (dx * dx + dy * dy).sqrt()
}

fn lerp_bbox(a: BBox, b: BBox, t: f32) -> BBox {
    BBox {
        x1: a.x1 + (b.x1 - a.x1) * t,
        y1: a.y1 + (b.y1 - a.y1) * t,
        x2: a.x2 + (b.x2 - a.x2) * t,
        y2: a.y2 + (b.y2 - a.y2) * t,
    }
}

impl Default for ByteTracker {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detection::{BBox, Detection, FrameDetections, COCO_PERSON, COCO_SPORTS_BALL};

    fn detection(class_id: u32, class_name: &str, confidence: f32, bbox: BBox) -> Detection {
        Detection {
            bbox,
            confidence,
            class_id,
            class_name: class_name.to_string(),
        }
    }

    fn player(confidence: f32, bbox: BBox) -> Detection {
        detection(COCO_PERSON, "Player", confidence, bbox)
    }

    fn ball_at(confidence: f32, cx: f32, cy: f32) -> Detection {
        detection(
            COCO_SPORTS_BALL,
            "Ball",
            confidence,
            BBox {
                x1: cx - 5.0,
                y1: cy - 5.0,
                x2: cx + 5.0,
                y2: cy + 5.0,
            },
        )
    }

    fn frame(index: u64, detections: Vec<Detection>) -> FrameDetections {
        FrameDetections {
            frame_index: index,
            timestamp_secs: index as f64 / 30.0,
            detections,
        }
    }

    fn ball_in(frame: &FrameTracks) -> TrackedObject {
        frame
            .tracks
            .iter()
            .find(|track| track.class_id == COCO_SPORTS_BALL)
            .cloned()
            .unwrap_or_else(|| panic!("expected a ball track in frame {}", frame.frame_index))
    }

    #[test]
    fn mid_confidence_player_starts_a_track() {
        let mut tracker = ByteTracker::new();
        let tracks = tracker.update(&[player(
            0.42,
            BBox {
                x1: 10.0,
                y1: 10.0,
                x2: 50.0,
                y2: 90.0,
            },
        )]);

        assert_eq!(tracks.len(), 1, "a 0.42 detection should birth a track");
        assert_eq!(tracks[0].track_id, 1);
        assert!((tracks[0].confidence - 0.42).abs() < 1e-4);

        let again = tracker.update(&[player(
            0.44,
            BBox {
                x1: 12.0,
                y1: 12.0,
                x2: 52.0,
                y2: 92.0,
            },
        )]);
        assert_eq!(again.len(), 1);
        assert_eq!(again[0].track_id, 1, "the same player should keep one id");
    }

    #[test]
    fn low_confidence_detection_is_assigned_to_only_one_track() {
        let mut tracker = ByteTracker::with_params(30, 1, 0.3);
        let shared = BBox {
            x1: 0.0,
            y1: 0.0,
            x2: 100.0,
            y2: 100.0,
        };
        tracker.update(&[player(0.9, shared), player(0.9, shared)]);

        let tracks = tracker.update(&[
            player(
                0.95,
                BBox {
                    x1: 500.0,
                    y1: 500.0,
                    x2: 600.0,
                    y2: 600.0,
                },
            ),
            player(0.2, shared),
        ]);

        let claimed = tracks
            .iter()
            .filter(|track| (track.confidence - 0.2).abs() < 1e-4)
            .count();
        assert_eq!(
            claimed, 1,
            "two tracks must not take the same low-confidence detection"
        );
    }

    #[test]
    fn low_confidence_match_runs_without_a_high_confidence_detection() {
        let mut tracker = ByteTracker::with_params(30, 1, 0.3);
        let shared = BBox {
            x1: 0.0,
            y1: 0.0,
            x2: 100.0,
            y2: 100.0,
        };
        tracker.update(&[player(0.9, shared)]);
        let tracks = tracker.update(&[player(0.2, shared)]);
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].track_id, 1);
        assert!((tracks[0].confidence - 0.2).abs() < 1e-4);
    }

    #[test]
    fn ball_keeps_one_id_and_interpolates_a_short_gap() {
        let mut tracker = ByteTracker::with_params(30, 1, 0.3);
        let result = tracker.track_all(&[
            frame(0, vec![ball_at(0.22, 100.0, 200.0)]),
            frame(1, vec![]),
            frame(2, vec![ball_at(0.22, 130.0, 200.0)]),
        ]);

        let first = ball_in(&result.frame_tracks[0]);
        let middle = ball_in(&result.frame_tracks[1]);
        let last = ball_in(&result.frame_tracks[2]);
        assert_eq!(first.track_id, last.track_id);
        let (x, y) = middle.bbox.center();
        assert!(
            (x - 115.0).abs() < 1.5,
            "missing frame should sit halfway between sightings, x={x}"
        );
        assert!((y - 200.0).abs() < 1.5, "y={y}");
    }

    #[test]
    fn a_long_ball_gap_does_not_keep_a_predicted_box_or_a_second_ball() {
        let mut tracker = ByteTracker::with_params(18, 1, 0.25);
        let mut frames = vec![frame(0, vec![ball_at(0.5, 100.0, 200.0)])];
        for index in 1..13 {
            frames.push(frame(index, vec![]));
        }
        // Close enough to be the same ball, far enough that a stale box and a
        // new detection used to both be emitted.
        frames.push(frame(13, vec![ball_at(0.5, 160.0, 210.0)]));

        let result = tracker.track_all(&frames);
        for frame_tracks in &result.frame_tracks {
            let balls: Vec<_> = frame_tracks
                .tracks
                .iter()
                .filter(|track| track.class_id == COCO_SPORTS_BALL)
                .collect();
            assert!(
                balls.len() <= 1,
                "frame {} has {} ball tracks",
                frame_tracks.frame_index,
                balls.len()
            );
            if (1..13).contains(&frame_tracks.frame_index) {
                assert!(
                    balls.is_empty(),
                    "frame {} kept a predicted ball",
                    frame_tracks.frame_index
                );
            }
        }
        assert_eq!(ball_in(&result.frame_tracks[0]).time_since_update, 0);
        assert_eq!(ball_in(&result.frame_tracks[13]).time_since_update, 0);
    }
}

// tracker/bytetrack.rs — Simplified ByteTrack implementation
// Uses IoU-based matching with a Kalman-style velocity model

use super::{FrameTracks, JerseyColour, TrackedObject, TrackingResult};
use crate::detection::config::{
    DEFAULT_BALL_CONF_THRESHOLD, DEFAULT_CONF_THRESHOLD, DEFAULT_LOW_CONF_THRESHOLD,
};
use crate::detection::{is_person_class, BBox, Detection, FrameDetections, COCO_SPORTS_BALL};
use log::info;
use std::collections::HashMap;

/// Confirmed players stay matchable for this many missed frames (about 1.8 s at 25 fps).
const PERSON_MAX_LOST: u32 = 45;
/// Velocity is applied for this many missed frames, then the box stays put.
const PERSON_COAST_FRAMES: u32 = 6;
/// A detection that never repeats is dropped after this many missed frames.
const UNCONFIRMED_MAX_LOST: u32 = 2;
/// Fragments of one player can be joined across a gap of this many frames after the track has expired.
const STITCH_MAX_GAP: usize = 50;
/// Lab distance that still counts as the same shirt. A second kit is much farther.
const COLOUR_MISMATCH: f32 = 34.0;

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
    /// Running torso colour. `None` until a usable crop is seen.
    colour: Option<Lab>,
    /// Consecutive frames whose crop disagreed with the settled shirt.
    colour_misses: u32,
    /// Last matched centre, used so a crossing keeps each player's path.
    last_center: (f32, f32),
}

impl TrackState {
    /// Predict next position using constant velocity model.
    ///
    /// The ball always coasts, which is what the short-gap ball match depends on.
    /// A person coasts for a few frames and then holds still, so a long occlusion
    /// does not fling the box across the pitch.
    fn predict(&mut self) {
        let moving =
            self.class_id == COCO_SPORTS_BALL || self.time_since_update < PERSON_COAST_FRAMES;
        if moving {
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
        }

        self.age += 1;
        self.time_since_update += 1;
    }

    /// Update track with matched detection
    fn update(&mut self, det: &Detection, colour: Option<Lab>) {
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
        self.class_id = det.class_id;
        self.class_name = det.class_name.clone();
        self.time_since_update = 0;
        self.hits += 1;
        self.last_center = (new_cx, new_cy);
        if let Some(next) = colour {
            let mismatch = self
                .colour
                .map(|prev| prev.dist(next) > COLOUR_MISMATCH)
                .unwrap_or(false);
            if mismatch && self.hits >= 4 {
                self.colour_misses = self.colour_misses.saturating_add(1);
            } else {
                self.colour_misses = 0;
            }
            self.colour = Some(match self.colour {
                // One occluded crop should not drag a settled shirt toward the other team.
                Some(prev) if prev.dist(next) > 40.0 && self.hits >= 4 => prev,
                Some(prev) => blend_lab(prev, next, 0.35),
                None => next,
            });
        }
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
        self.update_coloured(detections, &[])
    }

    /// Same as [`Self::update`], with one optional torso colour per detection.
    ///
    /// Colours line up with `detections`. A missing or `None` entry is ignored,
    /// and the match falls back to position.
    pub fn update_coloured(
        &mut self,
        detections: &[Detection],
        colours: &[Option<JerseyColour>],
    ) -> Vec<TrackedObject> {
        for track in &mut self.tracks {
            track.predict();
        }

        let labs: Vec<Option<Lab>> = (0..detections.len())
            .map(|index| {
                colours
                    .get(index)
                    .copied()
                    .flatten()
                    .and_then(lab_from_jersey)
            })
            .collect();
        let track_indices: Vec<usize> = (0..self.tracks.len()).collect();
        let birth_indices: Vec<usize> = (0..detections.len())
            .filter(|&index| self.can_birth(&detections[index]))
            .collect();

        let (matches, unmatched_tracks, unmatched_births) =
            self.match_groups(&track_indices, &birth_indices, detections, &labs);
        for (track_idx, det_idx) in matches {
            self.tracks[track_idx].update(&detections[det_idx], labs[det_idx]);
        }

        // Second pass: one detection can continue only one unmatched track.
        let low_indices: Vec<usize> = (0..detections.len())
            .filter(|&index| self.is_low_conf(&detections[index]))
            .collect();
        let (low_matches, _, _) =
            self.match_groups(&unmatched_tracks, &low_indices, detections, &labs);
        for (track_idx, det_idx) in low_matches {
            self.tracks[track_idx].update(&detections[det_idx], labs[det_idx]);
        }

        for det_idx in unmatched_births {
            self.spawn(&detections[det_idx], labs[det_idx]);
        }

        let ball_class = self.ball_class_id;
        let max_age = self.max_age;
        let min_hits = self.min_hits;
        self.tracks.retain(|track| {
            if track.class_id == ball_class {
                track.time_since_update <= max_age
            } else if track.hits < min_hits {
                track.time_since_update <= UNCONFIRMED_MAX_LOST
            } else {
                track.time_since_update <= PERSON_MAX_LOST
            }
        });

        self.tracks
            .iter()
            .filter(|track| self.emit_track(track))
            .map(|track| track.to_tracked_object())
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
        // People are drawn only on a real detection, and only after the box has
        // been seen enough times. A one-frame false detection never becomes an id.
        // The lost track is still kept internally so it can be matched later.
        track.hits >= self.min_hits && track.time_since_update == 0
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

    fn spawn(&mut self, det: &Detection, colour: Option<Lab>) {
        if self.suppressed_duplicate(det) {
            return;
        }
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
            colour,
            colour_misses: 0,
            last_center: det.bbox.center(),
        });
        self.next_id += 1;
    }

    /// A second box on someone we already matched this frame is not a new player.
    fn suppressed_duplicate(&self, det: &Detection) -> bool {
        if !is_person_class(det.class_id) {
            return false;
        }
        self.tracks.iter().any(|track| {
            is_person_class(track.class_id)
                && track.time_since_update == 0
                && track.bbox.iou(&det.bbox) >= 0.4
        })
    }

    /// Greedy one-to-one match. Players use IoU. The ball also accepts a nearby center,
    /// because a small fast ball often has no overlap with its previous box.
    fn match_groups(
        &self,
        track_indices: &[usize],
        det_indices: &[usize],
        detections: &[Detection],
        labs: &[Option<Lab>],
    ) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
        let mut pairs: Vec<(usize, usize, f32)> = Vec::new();
        for &track_idx in track_indices {
            for &det_idx in det_indices {
                let colour = labs.get(det_idx).copied().flatten();
                if let Some(score) = self.pair_score(track_idx, &detections[det_idx], colour) {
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

    fn pair_score(&self, track_idx: usize, det: &Detection, colour: Option<Lab>) -> Option<f32> {
        let track = &self.tracks[track_idx];
        if !compatible_class(track.class_id, det.class_id)
            || !track.bbox.is_finite()
            || !det.bbox.is_finite()
        {
            return None;
        }
        let iou = track.bbox.iou(&det.bbox);
        if track.class_id == self.ball_class_id || det.class_id == self.ball_class_id {
            if track.class_id != det.class_id {
                return None;
            }
            let dist = center_dist(&track.bbox, &det.bbox);
            let radius = self.ball_search_radius(track);
            let within_short_gap = track.time_since_update <= self.ball_max_gap && dist <= radius;
            if iou > self.iou_threshold || within_short_gap {
                let closeness = 1.0 - (dist / radius.max(1.0)).min(1.0);
                return Some(iou + closeness);
            }
            return None;
        }

        let dist = center_dist(&track.bbox, &det.bbox);
        let gate = person_gate(track);
        if iou <= self.iou_threshold && dist > gate {
            return None;
        }
        let closeness = 1.0 - (dist / gate.max(1.0)).min(1.0);
        let mut score = iou * 3.0 + closeness;
        if iou > self.iou_threshold {
            score += 1.0;
        }
        if let (Some(track_lab), Some(det_lab)) = (track.colour, colour) {
            let colour_dist = track_lab.dist(det_lab);
            if colour_dist <= COLOUR_MISMATCH {
                score += 3.0 * (1.0 - colour_dist / COLOUR_MISMATCH);
            } else if track.colour_misses >= 2 && track.hits >= 4 {
                // The shirt has disagreed for two frames. This is a different
                // player, even if the box is still in the same place.
                return None;
            } else {
                // Shirt colour decides even while the boxes still overlap.
                // Waiting for a lost gap let two kits swap ids in the cross.
                score -= 3.5;
            }
        }
        // Keep the path. Two players in the same kit are separated by where
        // each one was heading, not by shirt colour.
        let (dx, dy) = det.bbox.center();
        let (lx, ly) = track.last_center;
        let step_x = dx - lx;
        let step_y = dy - ly;
        let speed =
            (track.velocity.0 * track.velocity.0 + track.velocity.1 * track.velocity.1).sqrt();
        if speed > 1.5 {
            let step = (step_x * step_x + step_y * step_y).sqrt();
            if step > 1.0 {
                let align =
                    (step_x * track.velocity.0 + step_y * track.velocity.1) / (step * speed);
                score += 1.6 * align;
            }
        }
        (score > 0.0).then_some(score)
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
        self.track_all_coloured(frame_detections, &[])
    }

    /// Track every frame, then join broken fragments of the same person.
    ///
    /// `colours[frame][detection]` matches `frame_detections`. The ball path is
    /// unchanged: a ball is emitted only on a real detection, and a short hole
    /// is filled with a straight line between sightings.
    pub fn track_all_coloured(
        &mut self,
        frame_detections: &[FrameDetections],
        colours: &[Vec<Option<JerseyColour>>],
    ) -> TrackingResult {
        info!("Running tracker on {} frames...", frame_detections.len());

        let mut frame_tracks = Vec::with_capacity(frame_detections.len());
        let mut sightings = Vec::new();

        for (slot, fd) in frame_detections.iter().enumerate() {
            let frame_colours = colours.get(slot).map(Vec::as_slice).unwrap_or(&[]);
            let tracks = self.update_coloured(&fd.detections, frame_colours);
            let colour_of: HashMap<u32, Option<Lab>> = self
                .tracks
                .iter()
                .filter(|track| is_person_class(track.class_id))
                .map(|track| (track.id, track.colour))
                .collect();
            for track in &tracks {
                if is_person_class(track.class_id) && track.time_since_update == 0 {
                    sightings.push(Sighting {
                        id: track.track_id,
                        slot,
                        bbox: track.bbox,
                        colour: colour_of.get(&track.track_id).copied().flatten(),
                        velocity: track.velocity,
                    });
                }
            }

            frame_tracks.push(FrameTracks {
                frame_index: fd.frame_index,
                timestamp_secs: fd.timestamp_secs,
                tracks,
            });
        }

        self.interpolate_ball_gaps(&mut frame_tracks);
        let id_map = stitch_person_ids(&sightings);
        if !id_map.is_empty() {
            for frame in &mut frame_tracks {
                for track in &mut frame.tracks {
                    if let Some(survivor) = id_map.get(&track.track_id) {
                        track.track_id = *survivor;
                    }
                }
            }
        }

        let mut track_classes: HashMap<u32, String> = HashMap::new();
        for frame in &frame_tracks {
            for track in &frame.tracks {
                track_classes
                    .entry(track.track_id)
                    .or_insert_with(|| track.class_name.clone());
            }
        }
        let total_tracks = track_classes.len() as u32;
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

fn compatible_class(track_class: u32, det_class: u32) -> bool {
    track_class == det_class || (is_person_class(track_class) && is_person_class(det_class))
}

fn person_gate(track: &TrackState) -> f32 {
    let height = track.bbox.height().abs().max(8.0);
    let speed = (track.velocity.0 * track.velocity.0 + track.velocity.1 * track.velocity.1).sqrt();
    let gap = track.time_since_update.max(1) as f32;
    if gap <= 1.0 {
        height * 0.55 + speed
    } else {
        height * 0.85 + speed * gap.min(PERSON_COAST_FRAMES as f32) + 8.0 * (gap - 1.0).min(14.0)
    }
}

#[derive(Clone, Copy, Debug)]
struct Lab {
    l: f32,
    a: f32,
    b: f32,
}

impl Lab {
    fn dist(self, other: Self) -> f32 {
        let dl = self.l - other.l;
        let da = self.a - other.a;
        let db = self.b - other.b;
        (dl * dl + da * da + db * db).sqrt()
    }
}

fn blend_lab(prev: Lab, next: Lab, alpha: f32) -> Lab {
    Lab {
        l: prev.l * (1.0 - alpha) + next.l * alpha,
        a: prev.a * (1.0 - alpha) + next.a * alpha,
        b: prev.b * (1.0 - alpha) + next.b * alpha,
    }
}

fn lab_from_jersey(colour: JerseyColour) -> Option<Lab> {
    if !colour.r.is_finite() || !colour.g.is_finite() || !colour.b.is_finite() {
        return None;
    }
    Some(rgb_to_lab(colour.r, colour.g, colour.b))
}

struct Sighting {
    id: u32,
    slot: usize,
    bbox: BBox,
    colour: Option<Lab>,
    velocity: (f32, f32),
}

struct Span {
    id: u32,
    start: usize,
    end: usize,
    start_bbox: BBox,
    end_bbox: BBox,
    colour: Option<Lab>,
    velocity: (f32, f32),
}

/// Join person tracks that died and were reborn a moment later as the same player.
fn stitch_person_ids(sightings: &[Sighting]) -> HashMap<u32, u32> {
    let mut grouped: HashMap<u32, Vec<&Sighting>> = HashMap::new();
    for sighting in sightings {
        grouped.entry(sighting.id).or_default().push(sighting);
    }
    let mut spans = Vec::new();
    for (id, mut hits) in grouped {
        hits.sort_by_key(|hit| hit.slot);
        let Some(first) = hits.first() else {
            continue;
        };
        let Some(last) = hits.last() else {
            continue;
        };
        let coloured: Vec<Lab> = hits.iter().filter_map(|hit| hit.colour).collect();
        spans.push(Span {
            id,
            start: first.slot,
            end: last.slot,
            start_bbox: first.bbox,
            end_bbox: last.bbox,
            colour: mean_lab(&coloured),
            velocity: last.velocity,
        });
    }
    if spans.len() < 2 {
        return HashMap::new();
    }

    let mut links = Vec::new();
    for (left, a) in spans.iter().enumerate() {
        for (right, b) in spans.iter().enumerate() {
            if left == right || b.start <= a.end {
                continue;
            }
            let gap = b.start - a.end - 1;
            if gap > STITCH_MAX_GAP {
                continue;
            }
            let steps = (gap as f32).min(PERSON_COAST_FRAMES as f32);
            let predicted = BBox {
                x1: a.end_bbox.x1 + a.velocity.0 * steps,
                y1: a.end_bbox.y1 + a.velocity.1 * steps,
                x2: a.end_bbox.x2 + a.velocity.0 * steps,
                y2: a.end_bbox.y2 + a.velocity.1 * steps,
            };
            let dist = center_dist(&predicted, &b.start_bbox);
            let height = a.end_bbox.height().abs().max(8.0);
            let speed = (a.velocity.0 * a.velocity.0 + a.velocity.1 * a.velocity.1).sqrt();
            let (allowed, colour_cost) = match (a.colour, b.colour) {
                (Some(left_lab), Some(right_lab)) => {
                    let colour_dist = left_lab.dist(right_lab);
                    if colour_dist > COLOUR_MISMATCH {
                        continue;
                    }
                    let gate = height * 1.05 + speed * steps + 8.0 * (gap as f32).min(18.0);
                    (dist <= gate, colour_dist)
                }
                _ if gap <= 8 => {
                    let gate = height * 0.45 + speed * steps;
                    (dist <= gate, 0.0)
                }
                _ => continue,
            };
            if !allowed {
                continue;
            }
            links.push((dist + colour_cost, left, right));
        }
    }
    links.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut parent: Vec<usize> = (0..spans.len()).collect();
    for (_, left, right) in links {
        let root_left = find(&mut parent, left);
        let root_right = find(&mut parent, right);
        if root_left == root_right {
            continue;
        }
        let left_range = component_range(&parent, &spans, root_left);
        let right_range = component_range(&parent, &spans, root_right);
        if ranges_overlap(left_range, right_range) {
            continue;
        }
        parent[root_right] = root_left;
    }

    let mut best: HashMap<usize, (usize, u32)> = HashMap::new();
    for (index, span) in spans.iter().enumerate() {
        let root = find(&mut parent, index);
        best.entry(root)
            .and_modify(|current| {
                if (span.start, span.id) < *current {
                    *current = (span.start, span.id);
                }
            })
            .or_insert((span.start, span.id));
    }
    let mut map = HashMap::new();
    for (index, span) in spans.iter().enumerate() {
        let root = find(&mut parent, index);
        let survivor = best[&root].1;
        if span.id != survivor {
            map.insert(span.id, survivor);
        }
    }
    map
}

fn component_range(parent: &[usize], spans: &[Span], root: usize) -> (usize, usize) {
    let mut start = usize::MAX;
    let mut end = 0usize;
    for (index, span) in spans.iter().enumerate() {
        if find_const(parent, index) == root {
            start = start.min(span.start);
            end = end.max(span.end);
        }
    }
    (start, end)
}

fn ranges_overlap(left: (usize, usize), right: (usize, usize)) -> bool {
    left.0 <= right.1 && right.0 <= left.1
}

fn find(parent: &mut [usize], mut index: usize) -> usize {
    while parent[index] != index {
        parent[index] = parent[parent[index]];
        index = parent[index];
    }
    index
}

fn find_const(parent: &[usize], mut index: usize) -> usize {
    while parent[index] != index {
        index = parent[index];
    }
    index
}

fn mean_lab(labs: &[Lab]) -> Option<Lab> {
    if labs.is_empty() {
        return None;
    }
    let scale = 1.0 / labs.len() as f32;
    Some(Lab {
        l: labs.iter().map(|lab| lab.l).sum::<f32>() * scale,
        a: labs.iter().map(|lab| lab.a).sum::<f32>() * scale,
        b: labs.iter().map(|lab| lab.b).sum::<f32>() * scale,
    })
}

fn rgb_to_lab(r: f32, g: f32, b: f32) -> Lab {
    let r = srgb_to_linear(r);
    let g = srgb_to_linear(g);
    let b = srgb_to_linear(b);
    let x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
    let y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750;
    let z = (r * 0.0193339 + g * 0.119_192 + b * 0.9503041) / 1.08883;
    let fx = lab_pivot(x);
    let fy = lab_pivot(y);
    let fz = lab_pivot(z);
    Lab {
        l: 116.0 * fy - 16.0,
        a: 500.0 * (fx - fy),
        b: 200.0 * (fy - fz),
    }
}

fn srgb_to_linear(channel: f32) -> f32 {
    let channel = channel.clamp(0.0, 1.0);
    if channel <= 0.04045 {
        channel / 12.92
    } else {
        ((channel + 0.055) / 1.055).powf(2.4)
    }
}

fn lab_pivot(t: f32) -> f32 {
    let delta = 6.0 / 29.0;
    if t > delta * delta * delta {
        t.powf(1.0 / 3.0)
    } else {
        t / (3.0 * delta * delta) + 4.0 / 29.0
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
    use crate::detection::config::CLASS_GOALKEEPER;
    use crate::detection::{BBox, Detection, FrameDetections, COCO_PERSON, COCO_SPORTS_BALL};
    use crate::tracker::JerseyColour;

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

    fn body(x: f32, y: f32) -> BBox {
        BBox {
            x1: x,
            y1: y,
            x2: x + 40.0,
            y2: y + 100.0,
        }
    }

    fn red() -> JerseyColour {
        JerseyColour {
            r: 0.86,
            g: 0.07,
            b: 0.09,
        }
    }

    fn blue() -> JerseyColour {
        JerseyColour {
            r: 0.07,
            g: 0.16,
            b: 0.82,
        }
    }

    fn player_ids(frame: &FrameTracks) -> Vec<u32> {
        frame
            .tracks
            .iter()
            .filter(|track| is_person_class(track.class_id))
            .map(|track| track.track_id)
            .collect()
    }

    #[test]
    fn mid_confidence_player_starts_a_track() {
        let mut tracker = ByteTracker::new();
        let hidden = tracker.update(&[player(0.42, body(10.0, 10.0))]);
        assert!(
            hidden.is_empty(),
            "one mid-confidence box is not yet a confirmed track"
        );
        assert!(tracker.update(&[player(0.43, body(12.0, 10.0))]).is_empty());
        let tracks = tracker.update(&[player(0.44, body(14.0, 10.0))]);

        assert_eq!(tracks.len(), 1, "a 0.42 detection should birth a track");
        assert_eq!(tracks[0].track_id, 1);
        assert!((tracks[0].confidence - 0.44).abs() < 1e-4);

        let again = tracker.update(&[player(0.44, body(16.0, 12.0))]);
        assert_eq!(again.len(), 1);
        assert_eq!(again[0].track_id, 1, "the same player should keep one id");
    }

    #[test]
    fn a_single_frame_player_does_not_become_a_track() {
        let mut tracker = ByteTracker::with_params(18, 3, 0.25);
        assert!(tracker.update(&[player(0.95, body(10.0, 10.0))]).is_empty());
        assert!(tracker.update(&[]).is_empty());
        assert!(tracker.update(&[]).is_empty());
        let result = tracker.track_all(&[frame(0, vec![player(0.95, body(400.0, 10.0))])]);
        assert!(
            result.frame_tracks[0].tracks.is_empty(),
            "a fresh one-frame box must not be emitted"
        );
    }

    #[test]
    fn a_second_box_on_the_same_player_does_not_start_an_id() {
        let mut tracker = ByteTracker::with_params(18, 1, 0.25);
        let first = tracker.update(&[player(0.9, body(100.0, 40.0))]);
        assert_eq!(first.len(), 1);
        let second = tracker.update(&[
            player(0.9, body(102.0, 40.0)),
            player(0.88, body(108.0, 48.0)),
        ]);
        assert_eq!(
            second.len(),
            1,
            "two boxes on one player, ids {:?}",
            player_ids_of(&second)
        );
        assert_eq!(second[0].track_id, first[0].track_id);
    }

    fn player_ids_of(tracks: &[TrackedObject]) -> Vec<u32> {
        tracks.iter().map(|track| track.track_id).collect()
    }

    #[test]
    fn a_lost_player_keeps_their_id_when_the_box_no_longer_overlaps() {
        let mut tracker = ByteTracker::with_params(18, 1, 0.25);
        let mut frames = vec![frame(0, vec![player(0.9, body(100.0, 80.0))])];
        for index in 1..=20 {
            frames.push(frame(index, vec![]));
        }
        frames.push(frame(21, vec![player(0.9, body(150.0, 80.0))]));

        let result = tracker.track_all(&frames);
        let first = player_ids(&result.frame_tracks[0]);
        let last = player_ids(&result.frame_tracks[21]);
        assert_eq!(
            first, last,
            "reappearance should keep id {first:?}, got {last:?}"
        );
        assert_eq!(first, vec![1]);
    }

    #[test]
    fn jersey_colour_beats_a_nearer_player_in_the_other_shirt() {
        let mut tracker = ByteTracker::with_params(18, 1, 0.25);
        let mut frames = Vec::new();
        let mut colours = Vec::new();
        for index in 0..3 {
            let shift = index as f32;
            frames.push(frame(
                index,
                vec![
                    player(0.9, body(80.0 + shift, 50.0)),
                    player(0.9, body(180.0 + shift, 50.0)),
                ],
            ));
            colours.push(vec![Some(red()), Some(blue())]);
        }
        for index in 3..=10 {
            frames.push(frame(index, vec![]));
            colours.push(vec![]);
        }
        frames.push(frame(
            11,
            vec![
                player(0.9, body(180.0, 50.0)),
                player(0.9, body(80.0, 50.0)),
            ],
        ));
        colours.push(vec![Some(red()), Some(blue())]);

        let result = tracker.track_all_coloured(&frames, &colours);
        let start = &result.frame_tracks[0];
        let end = &result.frame_tracks[11];
        let id_at = |frame: &FrameTracks, x: f32| -> u32 {
            frame
                .tracks
                .iter()
                .find(|track| (track.bbox.center().0 - x).abs() < 30.0)
                .map(|track| track.track_id)
                .unwrap_or(0)
        };
        assert_eq!(id_at(start, 100.0), 1, "left player starts as id 1");
        assert_eq!(id_at(start, 200.0), 2, "right player starts as id 2");
        assert_eq!(
            id_at(end, 200.0),
            1,
            "the red shirt on the right should still be id 1, frame={:?}",
            end.tracks
                .iter()
                .map(|track| (track.track_id, track.bbox.center()))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            id_at(end, 100.0),
            2,
            "the blue shirt on the left should still be id 2"
        );
    }

    #[test]
    fn same_jersey_fragments_are_stitched_after_the_track_expires() {
        let mut tracker = ByteTracker::with_params(18, 1, 0.25);
        let (frames, colours) = fragment_clip(red());
        let result = tracker.track_all_coloured(&frames, &colours);
        let ids: std::collections::HashSet<u32> = result
            .frame_tracks
            .iter()
            .flat_map(|frame| frame.tracks.iter())
            .map(|track| track.track_id)
            .collect();
        assert_eq!(
            ids.len(),
            1,
            "one player should survive the gap, ids {ids:?}"
        );
    }

    #[test]
    fn a_different_jersey_across_a_long_gap_stays_a_new_track() {
        let mut tracker = ByteTracker::with_params(18, 1, 0.25);
        let (frames, colours) = fragment_clip(blue());
        let result = tracker.track_all_coloured(&frames, &colours);
        let ids: std::collections::HashSet<u32> = result
            .frame_tracks
            .iter()
            .flat_map(|frame| frame.tracks.iter())
            .filter(|track| is_person_class(track.class_id))
            .map(|track| track.track_id)
            .collect();
        assert_eq!(
            ids.len(),
            2,
            "a different shirt after the gap is a different player, ids {ids:?}"
        );
    }

    fn fragment_clip(
        later: JerseyColour,
    ) -> (Vec<FrameDetections>, Vec<Vec<Option<JerseyColour>>>) {
        let mut frames = Vec::new();
        let mut colours = Vec::new();
        for index in 0..3 {
            frames.push(frame(index, vec![player(0.9, body(100.0, 80.0))]));
            colours.push(vec![Some(red())]);
        }
        // Long enough that the online track has expired (45 missed frames),
        // short enough that fragment stitching still considers it.
        for index in 3..51 {
            frames.push(frame(index, vec![]));
            colours.push(vec![]);
        }
        for index in 51..54 {
            frames.push(frame(index, vec![player(0.9, body(130.0, 80.0))]));
            colours.push(vec![Some(later)]);
        }
        (frames, colours)
    }

    #[test]
    fn overlapping_players_in_different_shirts_do_not_swap_ids() {
        let mut tracker = ByteTracker::with_params(18, 1, 0.25);
        let mut frames = Vec::new();
        let mut colours = Vec::new();
        // Two players walk through each other. Boxes overlap in the middle.
        // Shirt colour has to decide the ids even while the boxes still overlap.
        for index in 0..12 {
            let shift = index as f32 * 8.0;
            frames.push(frame(
                index,
                vec![
                    player(0.9, body(40.0 + shift, 40.0)),
                    player(0.9, body(128.0 - shift, 40.0)),
                ],
            ));
            colours.push(vec![Some(red()), Some(blue())]);
        }
        let result = tracker.track_all_coloured(&frames, &colours);
        let id_at = |frame: &FrameTracks, x: f32| -> u32 {
            frame
                .tracks
                .iter()
                .find(|track| (track.bbox.center().0 - (x + 20.0)).abs() < 28.0)
                .map(|track| track.track_id)
                .unwrap_or(0)
        };
        let start_red = id_at(&result.frame_tracks[0], 40.0);
        let start_blue = id_at(&result.frame_tracks[0], 128.0);
        let end_red = id_at(&result.frame_tracks[11], 40.0 + 11.0 * 8.0);
        let end_blue = id_at(&result.frame_tracks[11], 128.0 - 11.0 * 8.0);
        assert_eq!(
            start_red, end_red,
            "the red shirt should keep its id through the cross"
        );
        assert_eq!(
            start_blue, end_blue,
            "the blue shirt should keep its id through the cross"
        );
        assert_ne!(start_red, start_blue);
    }

    #[test]
    fn same_kit_players_keep_ids_when_they_cross() {
        let mut tracker = ByteTracker::with_params(18, 1, 0.25);
        let mut frames = Vec::new();
        let mut colours = Vec::new();
        // Both shirts are red. Colour cannot separate them. Each player keeps
        // walking the same way, so the ids have to follow the paths.
        for index in 0..12 {
            let shift = index as f32 * 8.0;
            frames.push(frame(
                index,
                vec![
                    player(0.9, body(40.0 + shift, 40.0)),
                    player(0.9, body(128.0 - shift, 40.0)),
                ],
            ));
            colours.push(vec![Some(red()), Some(red())]);
        }
        let result = tracker.track_all_coloured(&frames, &colours);
        let id_at = |frame: &FrameTracks, x: f32| -> u32 {
            frame
                .tracks
                .iter()
                .find(|track| (track.bbox.center().0 - (x + 20.0)).abs() < 28.0)
                .map(|track| track.track_id)
                .unwrap_or(0)
        };
        let start_left = id_at(&result.frame_tracks[0], 40.0);
        let start_right = id_at(&result.frame_tracks[0], 128.0);
        let end_from_left = id_at(&result.frame_tracks[11], 40.0 + 11.0 * 8.0);
        let end_from_right = id_at(&result.frame_tracks[11], 128.0 - 11.0 * 8.0);
        assert_eq!(
            start_left, end_from_left,
            "the player who started on the left should keep that id after the cross"
        );
        assert_eq!(
            start_right, end_from_right,
            "the player who started on the right should keep that id after the cross"
        );
        assert_ne!(start_left, start_right);
    }

    #[test]
    fn a_track_that_changes_shirt_does_not_keep_the_old_id() {
        let mut tracker = ByteTracker::with_params(18, 1, 0.25);
        let mut frames = Vec::new();
        let mut colours = Vec::new();
        for index in 0..6 {
            frames.push(frame(index, vec![player(0.9, body(80.0, 40.0))]));
            colours.push(vec![Some(red())]);
        }
        // Same box, other kit, as when two players cross and the ids stick to
        // the wrong shirts. The old id must not follow the new shirt.
        for index in 6..12 {
            frames.push(frame(index, vec![player(0.9, body(82.0, 40.0))]));
            colours.push(vec![Some(blue())]);
        }
        let result = tracker.track_all_coloured(&frames, &colours);
        let first = player_ids(&result.frame_tracks[2]);
        let last = player_ids(&result.frame_tracks[10]);
        assert_eq!(first.len(), 1);
        assert_eq!(last.len(), 1);
        assert_ne!(
            first[0], last[0],
            "a persistent shirt change is a different player, ids {first:?} then {last:?}"
        );
    }

    #[test]
    fn detector_role_flicker_keeps_the_player_id() {
        let mut tracker = ByteTracker::with_params(18, 1, 0.25);
        let bbox = body(40.0, 30.0);
        let first = tracker.update(&[player(0.9, bbox)]);
        let id = first[0].track_id;
        let second = tracker.update(&[detection(CLASS_GOALKEEPER, "Goalkeeper", 0.9, bbox)]);
        assert_eq!(second.len(), 1);
        assert_eq!(second[0].track_id, id);
        assert_eq!(second[0].class_name, "Goalkeeper");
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

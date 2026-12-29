// metrics/mod.rs — Compute football analytics from tracking data

pub mod coach;
pub mod events;
pub mod heatmap;
pub mod match_analysis;
pub mod movement;
pub mod possession;
pub mod pressing;
pub mod team_color;

use crate::pitch_mapping::{
    classify_pitch_area, PitchArea, PitchMapper, Point2D, PITCH_LENGTH, PITCH_WIDTH,
};
use crate::tracker::TrackingResult;
use crate::video_processor::FrameAccess;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Full metrics computed for a clip
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipMetrics {
    pub player_metrics: HashMap<u32, PlayerMetrics>,
    pub ball_possessions: Vec<possession::PossessionEvent>,
    pub pressing_events: Vec<pressing::PressingEvent>,
    pub heatmap_data: heatmap::HeatmapData,
    pub player_area_occupancy: HashMap<u32, HashMap<PitchArea, u32>>,
    pub dominant_areas: HashMap<u32, PitchArea>,
    pub coach_metrics: coach::CoachMetrics,
    pub match_analysis: match_analysis::MatchAnalysis,
    /// Passes, shots, and the per-player / per-team counts derived from them.
    pub events: events::EventAnalysis,
    pub duration_secs: f64,
    pub total_frames: u64,
    /// True when metres come from the grass outline rather than pitch markings.
    ///
    /// Distances, thirds, and speeds are still computed, but they are not a measurement.
    #[serde(default)]
    pub measurements_are_approximate: bool,
    /// Shown next to those numbers in the UI, the Events tab, and the text report.
    #[serde(default)]
    pub measurement_note: String,
}

/// Per-player metrics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerMetrics {
    pub track_id: u32,
    pub total_distance_m: f64,
    pub avg_speed_kmh: f64,
    pub max_speed_kmh: f64,
    pub positions: Vec<TimedPosition>,
    pub touches: u32,
}

/// A position with timestamp
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TimedPosition {
    pub timestamp_secs: f64,
    pub pitch_pos: Point2D,
    pub frame_index: u64,
}

/// Compute all metrics from tracking data
pub fn compute_all_metrics(
    tracking: &TrackingResult,
    mapper: &PitchMapper,
    fps: f64,
    frames: &(impl FrameAccess + ?Sized),
) -> ClipMetrics {
    log::info!("Computing metrics...");

    let player_positions = extract_player_positions(tracking, mapper);
    let mut player_metrics = movement::compute_movement_metrics(&player_positions, fps);
    let heatmap_data = heatmap::compute_heatmap(&player_positions);
    let (player_area_occupancy, dominant_areas) = compute_area_occupancy(&player_positions);
    let coach_metrics =
        coach::compute_coach_metrics(tracking, mapper, frames, &player_positions, &dominant_areas);
    // Team roles have to exist first: possession and pressing both skip
    // detector referees and goalkeepers, and colour-classified ones when the
    // model has no such class.
    let ball_possessions =
        possession::compute_possession(tracking, mapper, &coach_metrics.track_roles);
    for event in &ball_possessions {
        if let Some(player) = player_metrics.get_mut(&event.player_track_id) {
            player.touches += 1;
        }
    }
    let pressing_events = pressing::compute_pressing(
        tracking,
        mapper,
        &coach_metrics.team_assignments,
        &coach_metrics.track_roles,
    );
    let match_analysis = match_analysis::compute_match_analysis(
        tracking,
        mapper,
        &player_positions,
        &player_metrics,
        &coach_metrics,
    );
    let events = events::detect_events(
        tracking,
        mapper,
        &coach_metrics.team_assignments,
        &coach_metrics.track_roles,
    );

    let duration = tracking
        .frame_tracks
        .last()
        .map(|f| f.timestamp_secs)
        .unwrap_or(0.0);
    let total_frames = tracking.frame_tracks.len() as u64;
    let measurements_are_approximate = mapper.calibration.basis.measurements_are_approximate();
    let measurement_note = if measurements_are_approximate {
        "Distances, thirds, and speeds are approximate. The mapping is the visible grass, not measured pitch markings.".to_string()
    } else if mapper.calibration.basis == crate::pitch_mapping::CalibrationBasis::CenterCircle {
        "The scale is the centre circle. Each frame uses its own line fit because the camera pans. Positions toward a goal that is off screen are extrapolated and less reliable. Which goal is left or right follows the picture unless a penalty arc or box is visible.".to_string()
    } else {
        String::new()
    };

    ClipMetrics {
        player_metrics,
        ball_possessions,
        pressing_events,
        heatmap_data,
        player_area_occupancy,
        dominant_areas,
        coach_metrics,
        match_analysis,
        events,
        duration_secs: duration,
        total_frames,
        measurements_are_approximate,
        measurement_note,
    }
}

/// Extract pitch positions for all player tracks
fn extract_player_positions(
    tracking: &TrackingResult,
    mapper: &PitchMapper,
) -> HashMap<u32, Vec<TimedPosition>> {
    let mut positions: HashMap<u32, Vec<TimedPosition>> = HashMap::new();

    for ft in &tracking.frame_tracks {
        for track in &ft.tracks {
            if track.class_name == "Player" {
                let pitch_pos = mapper.bbox_to_pitch_at(
                    ft.frame_index,
                    track.bbox.x1,
                    track.bbox.y1,
                    track.bbox.x2,
                    track.bbox.y2,
                );

                // Sanity check: position should be roughly on the pitch
                if pitch_pos.x >= -10.0
                    && pitch_pos.x <= PITCH_LENGTH + 10.0
                    && pitch_pos.y >= -10.0
                    && pitch_pos.y <= PITCH_WIDTH + 10.0
                    && pitch_pos.x.is_finite()
                    && pitch_pos.y.is_finite()
                {
                    positions
                        .entry(track.track_id)
                        .or_default()
                        .push(TimedPosition {
                            timestamp_secs: ft.timestamp_secs,
                            pitch_pos,
                            frame_index: ft.frame_index,
                        });
                }
            }
        }
    }

    positions
}

fn compute_area_occupancy(
    player_positions: &HashMap<u32, Vec<TimedPosition>>,
) -> (
    HashMap<u32, HashMap<PitchArea, u32>>,
    HashMap<u32, PitchArea>,
) {
    let mut occupancy = HashMap::new();
    let mut dominant = HashMap::new();

    for (&track_id, positions) in player_positions {
        let mut counts: HashMap<PitchArea, u32> = HashMap::new();
        for position in positions {
            let area = classify_pitch_area(&position.pitch_pos);
            *counts.entry(area).or_insert(0) += 1;
        }

        if let Some((&dominant_area, _)) = counts.iter().max_by_key(|(_, count)| **count) {
            dominant.insert(track_id, dominant_area);
        }

        occupancy.insert(track_id, counts);
    }

    (occupancy, dominant)
}

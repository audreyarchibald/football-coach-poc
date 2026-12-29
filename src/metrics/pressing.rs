// metrics/pressing.rs — Simple pressing intensity analysis

use crate::detection::COCO_SPORTS_BALL;
use crate::metrics::coach::{eligible_outfield_player, TeamId, TrackRole};
use crate::pitch_mapping::{pitch_distance, PitchMapper, Point2D, PITCH_LENGTH};
use crate::tracker::TrackingResult;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Distance threshold for "pressing" — player within X meters of ball carrier
const PRESSING_DISTANCE_M: f64 = 8.0;

/// Zone definitions for pressing analysis
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PitchZone {
    DefensiveThird,
    MiddleThird,
    AttackingThird,
}

impl std::fmt::Display for PitchZone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PitchZone::DefensiveThird => write!(f, "Defensive Third"),
            PitchZone::MiddleThird => write!(f, "Middle Third"),
            PitchZone::AttackingThird => write!(f, "Attacking Third"),
        }
    }
}

/// A pressing event
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PressingEvent {
    pub frame_index: u64,
    pub timestamp_secs: f64,
    pub zone: PitchZone,
    pub pressing_players: u32, // number of players pressing
    pub ball_position: Point2D,
    pub intensity: f32, // 0.0 - 1.0
}

/// Determine which third of the pitch a point is in
fn classify_zone(pos: &Point2D) -> PitchZone {
    let third = PITCH_LENGTH / 3.0;
    if pos.x < third {
        PitchZone::DefensiveThird
    } else if pos.x < third * 2.0 {
        PitchZone::MiddleThird
    } else {
        PitchZone::AttackingThird
    }
}

/// Compute pressing events from tracking data
pub fn compute_pressing(
    tracking: &TrackingResult,
    mapper: &PitchMapper,
    team_assignments: &HashMap<u32, TeamId>,
    track_roles: &HashMap<u32, TrackRole>,
) -> Vec<PressingEvent> {
    let mut events = Vec::new();

    for ft in &tracking.frame_tracks {
        let Some(ball) = ft.tracks.iter().find(|t| t.class_id == COCO_SPORTS_BALL) else {
            continue;
        };
        let ball_pos = mapper.bbox_to_pitch_at(
            ft.frame_index,
            ball.bbox.x1,
            ball.bbox.y1,
            ball.bbox.x2,
            ball.bbox.y2,
        );
        if !ball_pos.x.is_finite() || !ball_pos.y.is_finite() {
            continue;
        }

        let carrier = ft
            .tracks
            .iter()
            .filter(|track| {
                eligible_outfield_player(
                    &track.class_name,
                    track_roles.get(&track.track_id).copied(),
                )
            })
            .filter_map(|track| {
                let team = team_assignments.get(&track.track_id).copied()?;
                let pos = mapper.bbox_to_pitch_at(
                    ft.frame_index,
                    track.bbox.x1,
                    track.bbox.y1,
                    track.bbox.x2,
                    track.bbox.y2,
                );
                if !pos.x.is_finite() || !pos.y.is_finite() {
                    return None;
                }
                let dist = pitch_distance(&ball_pos, &pos);
                dist.is_finite().then_some((track.track_id, team, dist))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2));

        let Some((carrier_id, carrier_team, carrier_dist)) = carrier else {
            continue;
        };
        if carrier_dist > 4.0 {
            continue;
        }

        // Count opponents close enough to pressure the identified ball carrier.
        let mut pressing_count = 0u32;
        for track in &ft.tracks {
            if track.track_id == carrier_id {
                continue;
            }
            if !eligible_outfield_player(
                &track.class_name,
                track_roles.get(&track.track_id).copied(),
            ) {
                continue;
            }
            let Some(other_team) = team_assignments.get(&track.track_id).copied() else {
                continue;
            };
            if other_team == carrier_team {
                continue;
            }
            let pos = mapper.bbox_to_pitch_at(
                ft.frame_index,
                track.bbox.x1,
                track.bbox.y1,
                track.bbox.x2,
                track.bbox.y2,
            );
            if !pos.x.is_finite() || !pos.y.is_finite() {
                continue;
            }
            let distance = pitch_distance(&ball_pos, &pos);
            if distance.is_finite() && distance < PRESSING_DISTANCE_M {
                pressing_count += 1;
            }
        }

        if pressing_count >= 2 {
            // Intensity: normalized by max expected pressing players (e.g., 6)
            let intensity = (pressing_count as f32 / 6.0).min(1.0);

            events.push(PressingEvent {
                frame_index: ft.frame_index,
                timestamp_secs: ft.timestamp_secs,
                zone: classify_zone(&ball_pos),
                pressing_players: pressing_count,
                ball_position: ball_pos,
                intensity,
            });
        }
    }

    log::info!("Pressing: {} events detected", events.len());
    events
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detection::{BBox, COCO_SPORTS_BALL};
    use crate::metrics::coach::{TeamId, TrackRole};
    use crate::pitch_mapping::{HomographyCalibration, PitchMapper, Point2D};
    use crate::tracker::{FrameTracks, TrackedObject, TrackingResult};

    fn identity_mapper() -> PitchMapper {
        PitchMapper::from_calibration(HomographyCalibration::from_auto_detected(
            [
                Point2D { x: 0.0, y: 0.0 },
                Point2D { x: 100.0, y: 0.0 },
                Point2D { x: 100.0, y: 68.0 },
                Point2D { x: 0.0, y: 68.0 },
            ],
            [
                Point2D { x: 0.0, y: 0.0 },
                Point2D { x: 100.0, y: 0.0 },
                Point2D { x: 100.0, y: 68.0 },
                Point2D { x: 0.0, y: 68.0 },
            ],
        ))
        .unwrap()
    }

    fn tracked(track_id: u32, class_name: &str, x: f32, y: f32) -> TrackedObject {
        TrackedObject {
            track_id,
            bbox: BBox {
                x1: x - 0.4,
                y1: y - 0.8,
                x2: x + 0.4,
                y2: y + 0.8,
            },
            confidence: 0.9,
            class_id: if class_name == "Ball" {
                COCO_SPORTS_BALL
            } else {
                0
            },
            class_name: class_name.to_string(),
            age: 1,
            time_since_update: 0,
            velocity: (0.0, 0.0),
        }
    }

    #[test]
    fn pressing_ignores_detector_referees_and_colour_goalkeepers() {
        let mapper = identity_mapper();
        let tracking = TrackingResult {
            frame_tracks: vec![FrameTracks {
                frame_index: 0,
                timestamp_secs: 1.0,
                tracks: vec![
                    tracked(99, "Ball", 20.0, 34.0),
                    tracked(1, "Player", 20.3, 34.0),
                    tracked(2, "Player", 24.0, 34.0),
                    tracked(3, "Player", 26.0, 34.0),
                    tracked(4, "Referee", 21.0, 34.0),
                    tracked(5, "Player", 22.0, 34.0),
                ],
            }],
            track_classes: HashMap::new(),
            total_tracks: 6,
        };
        let mut teams = HashMap::new();
        teams.insert(1, TeamId::TeamA);
        teams.insert(2, TeamId::TeamB);
        teams.insert(3, TeamId::TeamB);
        let mut roles = HashMap::new();
        roles.insert(1, TrackRole::Team(TeamId::TeamA));
        roles.insert(2, TrackRole::Team(TeamId::TeamB));
        roles.insert(3, TrackRole::Team(TeamId::TeamB));
        roles.insert(5, TrackRole::Goalkeeper);

        let events = compute_pressing(&tracking, &mapper, &teams, &roles);

        assert_eq!(events.len(), 1);
        assert_eq!(events[0].pressing_players, 2);
    }
}

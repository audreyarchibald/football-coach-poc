// metrics/events.rs — Rule-based pass and shot detection.
//
// A player controls the ball on a real detection when it is at their feet:
// the ball sits in the lower part of their box, not merely somewhere inside
// the 3 m possession radius, and the box is a person rather than a ball-sized
// patch. A pass is that touch ending and the next touch belonging to someone
// else: a teammate completes it, an opponent intercepts it. A shot is a fast
// ball flight toward a goal that finishes on or past the goal line, inside
// the goal mouth. A hole with no ball detection longer than
// `ball_gap_tolerance_secs` ends a touch and also ends a pass or shot flight.
// Straight-line fills between sightings are not touches.

use crate::detection::{BBox, COCO_SPORTS_BALL};
use crate::metrics::coach::{eligible_outfield_player, TeamId, TrackRole};
use crate::pitch_mapping::{pitch_distance, PitchMapper, Point2D, PITCH_LENGTH, PITCH_WIDTH};
use crate::tracker::TrackingResult;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// FIFA goal width in meters.
pub const GOAL_WIDTH_M: f64 = 7.32;

/// Defaults aligned with `possession::TOUCH_DISTANCE_M` and typical broadcast
/// tracking noise. Exposed so tests and the report can name the rules.
#[derive(Debug, Clone, Copy)]
pub struct EventThresholds {
    /// A ball at the feet is still ignored when the pitch distance is beyond this.
    pub control_distance_m: f64,
    /// A ball-detector hole longer than this ends a touch, a pass, and a shot.
    pub ball_gap_tolerance_secs: f64,
    /// Ignore control changes closer than this; they are duels, not passes.
    pub min_pass_distance_m: f64,
    /// A pass must be received within this long after it is released.
    pub max_pass_flight_secs: f64,
    /// Straight-line ball speed required to call a flight a shot (m/s).
    pub min_shot_speed_mps: f64,
    /// The finish must be at least this far toward the goal from the release.
    pub min_shot_progress_m: f64,
    /// How far inside the pitch the finish may be and still count as "at the goal line".
    pub goal_line_margin_m: f64,
    /// How far past the goal line a finish may be (ball tracked just out of play).
    pub goal_line_beyond_m: f64,
    /// Extra lateral room around the 7.32m goal mouth.
    pub goal_mouth_margin_m: f64,
    /// Travel direction must point within this many degrees of the goal center.
    pub shot_aim_tolerance_deg: f64,
    /// A shot flight longer than this is a rolling ball, not a strike.
    pub max_shot_flight_secs: f64,
}

impl Default for EventThresholds {
    fn default() -> Self {
        Self {
            control_distance_m: 3.0,
            ball_gap_tolerance_secs: 0.5,
            min_pass_distance_m: 5.0,
            max_pass_flight_secs: 3.5,
            min_shot_speed_mps: 8.0,
            min_shot_progress_m: 8.0,
            goal_line_margin_m: 4.0,
            goal_line_beyond_m: 8.0,
            goal_mouth_margin_m: 2.0,
            shot_aim_tolerance_deg: 35.0,
            max_shot_flight_secs: 3.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PassOutcome {
    Completed,
    Intercepted,
    /// Team labels were missing, so the pass is counted but not graded.
    Unknown,
}

impl std::fmt::Display for PassOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PassOutcome::Completed => write!(f, "completed"),
            PassOutcome::Intercepted => write!(f, "intercepted"),
            PassOutcome::Unknown => write!(f, "unknown"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassEvent {
    pub start_frame: u64,
    pub end_frame: u64,
    pub start_secs: f64,
    pub end_secs: f64,
    pub passer_id: u32,
    pub receiver_id: u32,
    pub passer_team: Option<TeamId>,
    pub receiver_team: Option<TeamId>,
    pub outcome: PassOutcome,
    pub start_pos: Point2D,
    pub end_pos: Point2D,
    pub distance_m: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShotEvent {
    pub start_frame: u64,
    pub end_frame: u64,
    pub start_secs: f64,
    pub end_secs: f64,
    pub shooter_id: Option<u32>,
    pub team: Option<TeamId>,
    pub start_pos: Point2D,
    pub end_pos: Point2D,
    pub distance_m: f64,
    pub speed_mps: f64,
    /// `true` when the ball is traveling toward the goal at x = pitch length.
    pub attacking_right: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PassCounts {
    pub attempted: u32,
    pub completed: u32,
    pub intercepted: u32,
    /// `completed / attempted * 100`, or 0 when nothing was attempted.
    pub completion_pct: f64,
}

impl PassCounts {
    fn new() -> Self {
        Self {
            attempted: 0,
            completed: 0,
            intercepted: 0,
            completion_pct: 0.0,
        }
    }

    fn add(&mut self, outcome: PassOutcome) {
        self.attempted += 1;
        match outcome {
            PassOutcome::Completed => self.completed += 1,
            PassOutcome::Intercepted => self.intercepted += 1,
            PassOutcome::Unknown => {}
        }
        self.completion_pct = if self.attempted == 0 {
            0.0
        } else {
            self.completed as f64 / self.attempted as f64 * 100.0
        };
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerEventStats {
    pub track_id: u32,
    pub team: Option<TeamId>,
    pub passes: PassCounts,
    pub shots: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TeamEventStats {
    pub team: TeamId,
    pub passes: PassCounts,
    pub shots: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EventAnalysis {
    pub passes: Vec<PassEvent>,
    pub shots: Vec<ShotEvent>,
    pub by_player: Vec<PlayerEventStats>,
    pub by_team: Vec<TeamEventStats>,
}

impl EventAnalysis {
    pub fn empty() -> Self {
        Self {
            passes: Vec::new(),
            shots: Vec::new(),
            by_player: Vec::new(),
            by_team: vec![
                TeamEventStats {
                    team: TeamId::TeamA,
                    passes: PassCounts::new(),
                    shots: 0,
                },
                TeamEventStats {
                    team: TeamId::TeamB,
                    passes: PassCounts::new(),
                    shots: 0,
                },
            ],
        }
    }
}

/// How far past each side of a player box, in body-heights, the ball may sit
/// and still be at the feet. A foot is just outside the torso.
const FEET_SIDE_PAD: f32 = 0.30;
/// How far below the box, in body-heights, the ball may sit and still be on
/// the foot. Further below is grass in front of the player.
const FEET_BELOW_PAD: f32 = 0.18;
/// A box smaller than this multiple of the ball, on both sides, is not a person.
const MIN_PLAYER_TO_BALL: f32 = 2.0;

/// One real ball detection. Frames where the detector missed the ball are
/// omitted, so a hole shows up as a jump in the timestamps. Filled-in boxes
/// between sightings are not samples.
struct BallSample {
    frame: u64,
    t: f64,
    pos: Point2D,
    /// Player with the ball at their feet, when this detection is on the ground.
    carrier: Option<u32>,
    on_ground: bool,
}

struct ControlSpell {
    player_id: u32,
    team: Option<TeamId>,
    start_frame: u64,
    end_frame: u64,
    start_secs: f64,
    end_secs: f64,
    start_pos: Point2D,
    end_pos: Point2D,
}

/// Detect passes and shots from tracked pitch positions.
///
/// `team_assignments` is the jersey-colour clustering result: only outfield
/// players who were given a team. `track_roles` is the same classification,
/// including goalkeepers and referees. Carriers must pass
/// [`eligible_outfield_player`], the same check possession and pressing use.
pub fn detect_events(
    tracking: &TrackingResult,
    mapper: &PitchMapper,
    team_assignments: &HashMap<u32, TeamId>,
    track_roles: &HashMap<u32, TrackRole>,
) -> EventAnalysis {
    detect_events_with_thresholds(
        tracking,
        mapper,
        team_assignments,
        track_roles,
        EventThresholds::default(),
    )
}

pub fn detect_events_with_thresholds(
    tracking: &TrackingResult,
    mapper: &PitchMapper,
    team_assignments: &HashMap<u32, TeamId>,
    track_roles: &HashMap<u32, TrackRole>,
    thresholds: EventThresholds,
) -> EventAnalysis {
    let samples = collect_ball_samples(tracking, mapper, track_roles, &thresholds);
    let spells = control_spells(&samples, team_assignments, &thresholds);

    let mut passes = Vec::new();
    let mut shots = Vec::new();

    for pair in spells.windows(2) {
        let released = &pair[0];
        let received = &pair[1];
        if let Some(shot) = shot_from_release(released, &samples, received.start_secs, &thresholds)
        {
            shots.push(shot);
            continue;
        }
        if let Some(pass) = pass_between(released, received, &samples, &thresholds) {
            passes.push(pass);
        }
    }
    if let Some(released) = spells.last() {
        let already_shot = shots.iter().any(|shot| {
            shot.start_frame == released.end_frame
                && (shot.start_secs - released.end_secs).abs() < 1e-3
        });
        if !already_shot {
            if let Some(shot) = shot_from_release(released, &samples, f64::INFINITY, &thresholds) {
                shots.push(shot);
            }
        }
    }

    passes.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));
    shots.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));
    log::info!(
        "Events: {} passes ({} completed, {} intercepted), {} shots",
        passes.len(),
        passes
            .iter()
            .filter(|pass| pass.outcome == PassOutcome::Completed)
            .count(),
        passes
            .iter()
            .filter(|pass| pass.outcome == PassOutcome::Intercepted)
            .count(),
        shots.len()
    );

    EventAnalysis {
        by_player: player_stats(&passes, &shots, team_assignments),
        by_team: team_stats(&passes, &shots),
        passes,
        shots,
    }
}

fn collect_ball_samples(
    tracking: &TrackingResult,
    mapper: &PitchMapper,
    track_roles: &HashMap<u32, TrackRole>,
    thresholds: &EventThresholds,
) -> Vec<BallSample> {
    let mut samples = Vec::new();
    for frame in &tracking.frame_tracks {
        let Some(ball) = frame
            .tracks
            .iter()
            .find(|track| track.class_id == COCO_SPORTS_BALL && track.time_since_update == 0)
        else {
            continue;
        };
        let outfield: Vec<_> = frame
            .tracks
            .iter()
            .filter(|track| {
                eligible_outfield_player(
                    &track.class_name,
                    track_roles.get(&track.track_id).copied(),
                )
            })
            .collect();
        let projection = crate::pitch_mapping::project_ball_at(
            mapper,
            Some(frame.frame_index),
            (ball.bbox.x1, ball.bbox.y1, ball.bbox.x2, ball.bbox.y2),
            &outfield
                .iter()
                .map(|track| (track.bbox.x1, track.bbox.y1, track.bbox.x2, track.bbox.y2))
                .collect::<Vec<_>>(),
        );
        // The ball's own ground point. An airborne box is not snapped onto a
        // player's feet: that point is only a drawing aid, and it is not where
        // the ball was released or struck.
        let pos = mapper.bbox_to_pitch_at(
            frame.frame_index,
            ball.bbox.x1,
            ball.bbox.y1,
            ball.bbox.x2,
            ball.bbox.y2,
        );
        if !pos.x.is_finite() || !pos.y.is_finite() {
            continue;
        }

        let carrier = if projection.on_ground {
            outfield
                .iter()
                .filter(|player| !ball_sized_box(&player.bbox, &ball.bbox))
                .filter(|player| ball_at_feet(&ball.bbox, &player.bbox))
                .filter_map(|player| {
                    let player_pos = mapper.bbox_to_pitch_at(
                        frame.frame_index,
                        player.bbox.x1,
                        player.bbox.y1,
                        player.bbox.x2,
                        player.bbox.y2,
                    );
                    if !player_pos.x.is_finite() || !player_pos.y.is_finite() {
                        return None;
                    }
                    let distance = pitch_distance(&pos, &player_pos);
                    (distance.is_finite() && distance <= thresholds.control_distance_m)
                        .then_some((player.track_id, distance))
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(id, _)| id)
        } else {
            None
        };

        samples.push(BallSample {
            frame: frame.frame_index,
            t: frame.timestamp_secs,
            pos,
            carrier,
            on_ground: projection.on_ground,
        });
    }
    samples
}

fn control_spells(
    samples: &[BallSample],
    team_assignments: &HashMap<u32, TeamId>,
    thresholds: &EventThresholds,
) -> Vec<ControlSpell> {
    let mut spells = Vec::new();
    let mut open: Option<ControlSpell> = None;
    let mut previous_t: Option<f64> = None;

    for sample in samples {
        if let Some(previous) = previous_t {
            let gap = sample.t - previous;
            if gap > thresholds.ball_gap_tolerance_secs {
                if let Some(spell) = open.take() {
                    spells.push(spell);
                }
            }
        }
        previous_t = Some(sample.t);

        match (open.as_mut(), sample.carrier) {
            (Some(spell), Some(player_id)) if spell.player_id == player_id => {
                spell.end_frame = sample.frame;
                spell.end_secs = sample.t;
                spell.end_pos = sample.pos;
            }
            (_, Some(player_id)) => {
                if let Some(spell) = open.take() {
                    spells.push(spell);
                }
                open = Some(ControlSpell {
                    player_id,
                    team: team_assignments.get(&player_id).copied(),
                    start_frame: sample.frame,
                    end_frame: sample.frame,
                    start_secs: sample.t,
                    end_secs: sample.t,
                    start_pos: sample.pos,
                    end_pos: sample.pos,
                });
            }
            (Some(_), None) => {
                if let Some(spell) = open.take() {
                    spells.push(spell);
                }
            }
            (None, None) => {}
        }
    }

    if let Some(spell) = open {
        spells.push(spell);
    }
    spells
}

fn pass_between(
    released: &ControlSpell,
    received: &ControlSpell,
    samples: &[BallSample],
    thresholds: &EventThresholds,
) -> Option<PassEvent> {
    if released.player_id == received.player_id {
        return None;
    }
    let flight = received.start_secs - released.end_secs;
    if !(0.0..=thresholds.max_pass_flight_secs).contains(&flight) {
        return None;
    }
    // The 3.5 s flight limit is not a licence to skip a second with no ball.
    // The same short dropout allowed inside one touch is the longest hole a
    // pass may cross.
    if !flight_is_tracked(
        samples,
        released.end_secs,
        received.start_secs,
        thresholds.ball_gap_tolerance_secs,
    ) {
        return None;
    }
    let distance_m = pitch_distance(&released.end_pos, &received.start_pos);
    if !distance_m.is_finite() || distance_m < thresholds.min_pass_distance_m {
        return None;
    }
    let outcome = match (released.team, received.team) {
        (Some(passer), Some(receiver)) if passer == receiver => PassOutcome::Completed,
        (Some(_), Some(_)) => PassOutcome::Intercepted,
        _ => PassOutcome::Unknown,
    };
    Some(PassEvent {
        start_frame: released.end_frame,
        end_frame: received.start_frame,
        start_secs: released.end_secs,
        end_secs: received.start_secs,
        passer_id: released.player_id,
        receiver_id: received.player_id,
        passer_team: released.team,
        receiver_team: received.team,
        outcome,
        start_pos: released.end_pos,
        end_pos: received.start_pos,
        distance_m,
    })
}

fn shot_from_release(
    released: &ControlSpell,
    samples: &[BallSample],
    until_secs: f64,
    thresholds: &EventThresholds,
) -> Option<ShotEvent> {
    let mut previous_t = released.end_secs;
    for sample in samples {
        if sample.t <= released.end_secs + 1e-6 {
            continue;
        }
        if sample.t > until_secs + 1e-6 {
            break;
        }
        // Same hole limit as a pass: a strike is not inferred across a stretch
        // where the ball was not detected.
        if sample.t - previous_t > thresholds.ball_gap_tolerance_secs {
            break;
        }
        previous_t = sample.t;
        if !sample.on_ground {
            continue;
        }
        let flight = sample.t - released.end_secs;
        if flight > thresholds.max_shot_flight_secs {
            break;
        }
        let Some(attacking_right) = finish_side(&sample.pos, thresholds) else {
            continue;
        };
        if !aimed_at_goal(released.end_pos, sample.pos, attacking_right, thresholds) {
            continue;
        }
        let distance_m = pitch_distance(&released.end_pos, &sample.pos);
        if !distance_m.is_finite() || flight <= 0.0 {
            continue;
        }
        let speed_mps = distance_m / flight;
        if speed_mps < thresholds.min_shot_speed_mps {
            continue;
        }
        return Some(ShotEvent {
            start_frame: released.end_frame,
            end_frame: sample.frame,
            start_secs: released.end_secs,
            end_secs: sample.t,
            shooter_id: Some(released.player_id),
            team: released.team,
            start_pos: released.end_pos,
            end_pos: sample.pos,
            distance_m,
            speed_mps,
            attacking_right,
        });
    }
    None
}

/// `Some(true)` is the goal at x = pitch length. `Some(false)` is the goal at x = 0.
fn finish_side(pos: &Point2D, thresholds: &EventThresholds) -> Option<bool> {
    let half_mouth = GOAL_WIDTH_M / 2.0 + thresholds.goal_mouth_margin_m;
    if (pos.y - PITCH_WIDTH / 2.0).abs() > half_mouth {
        return None;
    }
    let near_line = |distance_to_line: f64| {
        distance_to_line <= thresholds.goal_line_margin_m
            && distance_to_line >= -thresholds.goal_line_beyond_m
    };
    let near_right = near_line(PITCH_LENGTH - pos.x);
    let near_left = near_line(pos.x);
    match (near_right, near_left) {
        (true, false) => Some(true),
        (false, true) => Some(false),
        _ => None,
    }
}

/// True when real detections cover `[start, end]` with no hole longer than `max_gap`.
fn flight_is_tracked(samples: &[BallSample], start: f64, end: f64, max_gap: f64) -> bool {
    let mut previous = start;
    let mut reached_end = false;
    for sample in samples {
        if sample.t + 1e-6 < start {
            continue;
        }
        if sample.t > end + 1e-6 {
            break;
        }
        if sample.t - previous > max_gap {
            return false;
        }
        previous = sample.t;
        if sample.t + 1e-3 >= end {
            reached_end = true;
        }
    }
    reached_end && end - previous <= max_gap
}

/// A standing player is several times the ball. A grass patch the size of the
/// ball is not someone who can pass it.
fn ball_sized_box(player: &BBox, ball: &BBox) -> bool {
    let height = (player.y2 - player.y1).abs();
    let width = (player.x2 - player.x1).abs();
    let ball_height = (ball.y2 - ball.y1).abs().max(1.0);
    let ball_width = (ball.x2 - ball.x1).abs().max(1.0);
    height < ball_height * MIN_PLAYER_TO_BALL && width < ball_width * MIN_PLAYER_TO_BALL
}

/// The ball is at the feet when it sits in the lower body, or just under the
/// box, and not a stride out in the grass.
fn ball_at_feet(ball: &BBox, player: &BBox) -> bool {
    let top = player.y1.min(player.y2);
    let feet = player.y1.max(player.y2);
    let height = (feet - top).max(1.0);
    let ball_cx = (ball.x1 + ball.x2) * 0.5;
    let side = height * FEET_SIDE_PAD;
    if ball_cx < player.x1.min(player.x2) - side || ball_cx > player.x1.max(player.x2) + side {
        return false;
    }
    let knees = top + height * 0.55;
    let ball_bottom = ball.y1.max(ball.y2);
    ball_bottom >= knees && ball_bottom <= feet + height * FEET_BELOW_PAD
}

fn aimed_at_goal(
    start: Point2D,
    end: Point2D,
    attacking_right: bool,
    thresholds: &EventThresholds,
) -> bool {
    let goal_x = if attacking_right { PITCH_LENGTH } else { 0.0 };
    let progress = if attacking_right {
        end.x - start.x
    } else {
        start.x - end.x
    };
    if progress < thresholds.min_shot_progress_m {
        return false;
    }
    let travel = (end.x - start.x, end.y - start.y);
    let to_goal = (goal_x - start.x, PITCH_WIDTH / 2.0 - start.y);
    let travel_len = (travel.0 * travel.0 + travel.1 * travel.1).sqrt();
    let goal_len = (to_goal.0 * to_goal.0 + to_goal.1 * to_goal.1).sqrt();
    if travel_len < 1e-6 || goal_len < 1e-6 {
        return false;
    }
    let cos =
        ((travel.0 * to_goal.0 + travel.1 * to_goal.1) / (travel_len * goal_len)).clamp(-1.0, 1.0);
    cos.acos().to_degrees() <= thresholds.shot_aim_tolerance_deg
}

fn player_stats(
    passes: &[PassEvent],
    shots: &[ShotEvent],
    team_assignments: &HashMap<u32, TeamId>,
) -> Vec<PlayerEventStats> {
    let mut stats: HashMap<u32, PlayerEventStats> = HashMap::new();
    for pass in passes {
        stats
            .entry(pass.passer_id)
            .or_insert_with(|| PlayerEventStats {
                track_id: pass.passer_id,
                team: team_assignments.get(&pass.passer_id).copied(),
                passes: PassCounts::new(),
                shots: 0,
            })
            .passes
            .add(pass.outcome);
    }
    for shot in shots {
        if let Some(shooter_id) = shot.shooter_id {
            stats
                .entry(shooter_id)
                .or_insert_with(|| PlayerEventStats {
                    track_id: shooter_id,
                    team: team_assignments.get(&shooter_id).copied(),
                    passes: PassCounts::new(),
                    shots: 0,
                })
                .shots += 1;
        }
    }
    let mut players: Vec<_> = stats.into_values().collect();
    players.sort_by(|a, b| {
        b.passes
            .attempted
            .cmp(&a.passes.attempted)
            .then(b.shots.cmp(&a.shots))
            .then(a.track_id.cmp(&b.track_id))
    });
    players
}

fn team_stats(passes: &[PassEvent], shots: &[ShotEvent]) -> Vec<TeamEventStats> {
    let mut teams = EventAnalysis::empty().by_team;
    for pass in passes {
        if let Some(team) = pass.passer_team {
            if let Some(stats) = teams.iter_mut().find(|stats| stats.team == team) {
                stats.passes.add(pass.outcome);
            }
        }
    }
    for shot in shots {
        if let Some(team) = shot.team {
            if let Some(stats) = teams.iter_mut().find(|stats| stats.team == team) {
                stats.shots += 1;
            }
        }
    }
    teams
}

/// One row of the Events tab timeline, in the same words the window shows.
#[derive(Debug, Clone, PartialEq)]
pub struct EventsTimelineRow {
    pub secs: f64,
    pub frame: u64,
    pub line: String,
}

/// The team totals, player totals, and timeline the Events tab draws.
///
/// `team_name` is the jersey label (`Red`, `Blue`, …). The window supplies
/// that from the coach metrics; this function only formats the event data.
#[derive(Debug, Clone, PartialEq)]
pub struct EventsTabText {
    pub team_lines: Vec<String>,
    pub player_lines: Vec<String>,
    pub timeline: Vec<EventsTimelineRow>,
    pub empty: bool,
    /// Set when pass distances and shot speeds are not a measured pitch fit.
    pub notice: Option<String>,
}

pub fn events_tab_text(
    events: &EventAnalysis,
    approximate: bool,
    mut team_name: impl FnMut(TeamId) -> String,
) -> EventsTabText {
    let team_lines = events
        .by_team
        .iter()
        .map(|stats| {
            format!(
                "{}: {}/{} passes ({:.0}% complete) · {} shots",
                team_name(stats.team),
                stats.passes.completed,
                stats.passes.attempted,
                stats.passes.completion_pct,
                stats.shots
            )
        })
        .collect();
    let player_lines = events
        .by_player
        .iter()
        .map(|player| {
            let team = player
                .team
                .map(&mut team_name)
                .unwrap_or_else(|| "Unassigned".to_string());
            format!(
                "#{}  {}  ·  {}/{} passes ({:.0}%)  ·  {} shots",
                player.track_id,
                team,
                player.passes.completed,
                player.passes.attempted,
                player.passes.completion_pct,
                player.shots
            )
        })
        .collect();
    let mut timeline = Vec::new();
    for pass in &events.passes {
        timeline.push(EventsTimelineRow {
            secs: pass.start_secs,
            frame: pass.start_frame,
            line: if approximate {
                format!(
                    "{:.1}s   {} pass   #{} → #{}   ≈{:.0} m",
                    pass.start_secs,
                    pass.outcome,
                    pass.passer_id,
                    pass.receiver_id,
                    pass.distance_m
                )
            } else {
                format!(
                    "{:.1}s   {} pass   #{} → #{}   {:.1}m",
                    pass.start_secs,
                    pass.outcome,
                    pass.passer_id,
                    pass.receiver_id,
                    pass.distance_m
                )
            },
        });
    }
    for shot in &events.shots {
        let shooter = shot
            .shooter_id
            .map(|id| format!("#{id}"))
            .unwrap_or_else(|| "unknown".to_string());
        let goal = if shot.attacking_right {
            "right goal"
        } else {
            "left goal"
        };
        timeline.push(EventsTimelineRow {
            secs: shot.start_secs,
            frame: shot.start_frame,
            line: if approximate {
                format!(
                    "{:.1}s   shot   {}   ≈{:.0} m/s   {goal}",
                    shot.start_secs, shooter, shot.speed_mps
                )
            } else {
                format!(
                    "{:.1}s   shot   {}   {:.0} m/s   {goal}",
                    shot.start_secs, shooter, shot.speed_mps
                )
            },
        });
    }
    timeline.sort_by(|a, b| a.secs.total_cmp(&b.secs).then(a.frame.cmp(&b.frame)));
    let empty = events.passes.is_empty() && events.shots.is_empty();
    EventsTabText {
        team_lines,
        player_lines,
        timeline,
        empty,
        notice: approximate.then(|| {
            "Distances and speeds are approximate. The pitch mapping is the grass outline, not measured markings.".to_string()
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::detection::{BBox, COCO_SPORTS_BALL};
    use crate::metrics::coach::TrackRole;
    use crate::pitch_mapping::{HomographyCalibration, PitchMapper, Point2D};
    use crate::tracker::{FrameTracks, TrackedObject, TrackingResult};
    use std::collections::HashMap;

    fn identity_mapper() -> PitchMapper {
        PitchMapper::from_calibration(HomographyCalibration::from_auto_detected(
            [
                Point2D { x: 0.0, y: 0.0 },
                Point2D { x: 105.0, y: 0.0 },
                Point2D { x: 105.0, y: 68.0 },
                Point2D { x: 0.0, y: 68.0 },
            ],
            [
                Point2D { x: 0.0, y: 0.0 },
                Point2D { x: 105.0, y: 0.0 },
                Point2D { x: 105.0, y: 68.0 },
                Point2D { x: 0.0, y: 68.0 },
            ],
        ))
        .unwrap()
    }

    fn tracked(track_id: u32, class_id: u32, class_name: &str, x: f32, y: f32) -> TrackedObject {
        TrackedObject {
            track_id,
            bbox: BBox {
                x1: x - 0.5,
                y1: y - 1.0,
                x2: x + 0.5,
                y2: y,
            },
            confidence: 0.9,
            class_id,
            class_name: class_name.to_string(),
            age: 1,
            time_since_update: 0,
            velocity: (0.0, 0.0),
        }
    }

    /// A standing player: much taller than the ball, feet at `y`.
    fn player(id: u32, x: f32, y: f32) -> TrackedObject {
        let mut person = tracked(id, 0, "Player", x, y);
        person.bbox = BBox {
            x1: x - 0.4,
            y1: y - 2.4,
            x2: x + 0.4,
            y2: y,
        };
        person
    }

    fn ball(x: f32, y: f32) -> TrackedObject {
        tracked(99, COCO_SPORTS_BALL, "Ball", x, y)
    }

    fn frame(index: u64, timestamp_secs: f64, tracks: Vec<TrackedObject>) -> FrameTracks {
        FrameTracks {
            frame_index: index,
            timestamp_secs,
            tracks,
        }
    }

    fn tracking(frames: Vec<FrameTracks>) -> TrackingResult {
        TrackingResult {
            total_tracks: 3,
            track_classes: HashMap::new(),
            frame_tracks: frames,
        }
    }

    fn teams(pairs: &[(u32, TeamId)]) -> HashMap<u32, TeamId> {
        pairs.iter().copied().collect()
    }

    fn near(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() < 0.6
    }

    /// Player 1 (Team A) has the ball, the detector misses it once, then it
    /// travels to a teammate. That is one completed pass, not two touches.
    #[test]
    fn completed_pass_between_teammates_survives_a_short_detection_gap() {
        let mapper = identity_mapper();
        let assignments = teams(&[(1, TeamId::TeamA), (2, TeamId::TeamA)]);
        let result = tracking(vec![
            frame(
                0,
                0.0,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(20.4, 34.0),
                ],
            ),
            frame(
                1,
                0.2,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(20.5, 34.0),
                ],
            ),
            // Ball detector drops a frame while player 1 is still on the ball.
            frame(2, 0.4, vec![player(1, 20.0, 34.0), player(2, 55.0, 34.0)]),
            frame(
                3,
                0.6,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(20.6, 34.0),
                ],
            ),
            frame(
                4,
                0.8,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(32.0, 34.0),
                ],
            ),
            // Another short miss while the ball is in flight.
            frame(5, 1.0, vec![player(1, 20.0, 34.0), player(2, 55.0, 34.0)]),
            frame(
                6,
                1.2,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(44.0, 34.0),
                ],
            ),
            frame(
                7,
                1.4,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(54.8, 34.0),
                ],
            ),
            frame(
                8,
                1.6,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(54.9, 34.0),
                ],
            ),
        ]);

        let events = detect_events(&result, &mapper, &assignments, &HashMap::new());

        assert_eq!(events.passes.len(), 1, "expected one completed pass");
        assert!(events.shots.is_empty(), "a midfield pass is not a shot");
        let pass = &events.passes[0];
        assert_eq!(pass.outcome, PassOutcome::Completed);
        assert_eq!(pass.passer_id, 1);
        assert_eq!(pass.receiver_id, 2);
        assert_eq!(pass.passer_team, Some(TeamId::TeamA));
        assert_eq!(pass.receiver_team, Some(TeamId::TeamA));
        assert!(near(pass.start_pos.x, 20.6), "start x {}", pass.start_pos.x);
        assert!(near(pass.start_pos.y, 34.0), "start y {}", pass.start_pos.y);
        assert!(near(pass.end_pos.x, 54.8), "end x {}", pass.end_pos.x);
        assert!(near(pass.end_pos.y, 34.0), "end y {}", pass.end_pos.y);
        assert!(near(pass.distance_m, 34.2), "distance {}", pass.distance_m);
        assert_eq!(pass.start_frame, 3);
        assert_eq!(pass.end_frame, 7);

        let team_a = events
            .by_team
            .iter()
            .find(|t| t.team == TeamId::TeamA)
            .unwrap();
        assert_eq!(team_a.passes.attempted, 1);
        assert_eq!(team_a.passes.completed, 1);
        assert_eq!(team_a.passes.intercepted, 0);
        assert!(near(team_a.passes.completion_pct, 100.0));

        let passer = events.by_player.iter().find(|p| p.track_id == 1).unwrap();
        assert_eq!(passer.passes.attempted, 1);
        assert_eq!(passer.passes.completed, 1);
        assert!(near(passer.passes.completion_pct, 100.0));
        assert_eq!(passer.shots, 0);
    }

    #[test]
    fn pass_to_an_opponent_is_intercepted() {
        let mapper = identity_mapper();
        let assignments = teams(&[(1, TeamId::TeamA), (2, TeamId::TeamB)]);
        let result = tracking(vec![
            frame(
                0,
                0.0,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 40.0),
                    ball(20.4, 34.0),
                ],
            ),
            frame(
                1,
                0.2,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 40.0),
                    ball(20.5, 34.0),
                ],
            ),
            frame(
                2,
                0.5,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 40.0),
                    ball(35.0, 36.0),
                ],
            ),
            frame(
                3,
                0.8,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 40.0),
                    ball(48.0, 39.0),
                ],
            ),
            frame(
                4,
                1.0,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 40.0),
                    ball(54.7, 40.0),
                ],
            ),
            frame(
                5,
                1.2,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 40.0),
                    ball(54.8, 40.0),
                ],
            ),
        ]);

        let events = detect_events(&result, &mapper, &assignments, &HashMap::new());

        assert_eq!(events.passes.len(), 1);
        assert!(events.shots.is_empty());
        let pass = &events.passes[0];
        assert_eq!(pass.outcome, PassOutcome::Intercepted);
        assert_eq!(pass.passer_id, 1);
        assert_eq!(pass.receiver_id, 2);
        assert_eq!(pass.passer_team, Some(TeamId::TeamA));
        assert_eq!(pass.receiver_team, Some(TeamId::TeamB));
        assert!(near(pass.start_pos.x, 20.5));
        assert!(near(pass.end_pos.x, 54.7));
        assert!(pass.distance_m > 30.0);

        let team_a = events
            .by_team
            .iter()
            .find(|t| t.team == TeamId::TeamA)
            .unwrap();
        assert_eq!(team_a.passes.attempted, 1);
        assert_eq!(team_a.passes.completed, 0);
        assert_eq!(team_a.passes.intercepted, 1);
        assert!(near(team_a.passes.completion_pct, 0.0));

        let passer = events.by_player.iter().find(|p| p.track_id == 1).unwrap();
        assert_eq!(passer.team, Some(TeamId::TeamA));
        assert_eq!(passer.passes.intercepted, 1);
        assert!(near(passer.passes.completion_pct, 0.0));
    }

    #[test]
    fn fast_ball_into_the_goal_is_a_shot_not_a_pass() {
        let mapper = identity_mapper();
        let assignments = teams(&[(1, TeamId::TeamA), (2, TeamId::TeamB)]);
        // Player 2 is a distant goalkeeper so they never take control of the strike.
        let result = tracking(vec![
            frame(
                0,
                0.0,
                vec![
                    player(1, 72.0, 34.0),
                    player(2, 104.0, 10.0),
                    ball(72.3, 34.0),
                ],
            ),
            frame(
                1,
                0.2,
                vec![
                    player(1, 72.0, 34.0),
                    player(2, 104.0, 10.0),
                    ball(72.4, 34.0),
                ],
            ),
            frame(
                2,
                0.4,
                vec![
                    player(1, 72.0, 34.0),
                    player(2, 104.0, 10.0),
                    ball(84.0, 34.0),
                ],
            ),
            // One missed detection on the way to goal.
            frame(3, 0.6, vec![player(1, 72.0, 34.0), player(2, 104.0, 10.0)]),
            frame(
                4,
                0.8,
                vec![
                    player(1, 72.0, 34.0),
                    player(2, 104.0, 10.0),
                    ball(96.0, 34.2),
                ],
            ),
            frame(
                5,
                1.0,
                vec![
                    player(1, 72.0, 34.0),
                    player(2, 104.0, 10.0),
                    ball(106.5, 34.1),
                ],
            ),
        ]);

        let events = detect_events(&result, &mapper, &assignments, &HashMap::new());

        assert!(events.passes.is_empty(), "a shot on goal is not a pass");
        assert_eq!(events.shots.len(), 1);
        let shot = &events.shots[0];
        assert_eq!(shot.shooter_id, Some(1));
        assert_eq!(shot.team, Some(TeamId::TeamA));
        assert!(shot.attacking_right);
        assert!(near(shot.start_pos.x, 72.4), "start x {}", shot.start_pos.x);
        assert!(shot.end_pos.x > 105.0, "end x {}", shot.end_pos.x);
        assert!(near(shot.end_pos.y, 34.1), "end y {}", shot.end_pos.y);
        assert!(shot.speed_mps >= 8.0, "speed {}", shot.speed_mps);
        assert_eq!(shot.start_frame, 1);
        assert_eq!(shot.end_frame, 5);

        let team_a = events
            .by_team
            .iter()
            .find(|t| t.team == TeamId::TeamA)
            .unwrap();
        assert_eq!(team_a.shots, 1);
        assert_eq!(team_a.passes.attempted, 0);
        let shooter = events.by_player.iter().find(|p| p.track_id == 1).unwrap();
        assert_eq!(shooter.shots, 1);
        assert_eq!(shooter.passes.attempted, 0);
    }

    /// A detector referee and a colour-classified goalkeeper stand on the ball.
    /// The pass is credited to the outfield teammate, who is slightly farther.
    #[test]
    fn referees_and_colour_goalkeepers_are_not_passers_or_receivers() {
        let mapper = identity_mapper();
        let assignments = teams(&[(1, TeamId::TeamA), (2, TeamId::TeamA)]);
        let mut roles = HashMap::new();
        roles.insert(9, TrackRole::Goalkeeper);
        let result = tracking(vec![
            frame(
                0,
                0.0,
                vec![
                    player(1, 20.0, 34.0),
                    tracked(8, 100, "Referee", 20.3, 34.0),
                    player(2, 55.0, 40.0),
                    player(9, 54.9, 40.0),
                    ball(20.4, 34.0),
                ],
            ),
            frame(
                1,
                0.2,
                vec![
                    player(1, 20.0, 34.0),
                    tracked(8, 100, "Referee", 20.3, 34.0),
                    player(2, 55.0, 40.0),
                    player(9, 54.9, 40.0),
                    ball(20.5, 34.0),
                ],
            ),
            frame(
                2,
                0.6,
                vec![
                    player(1, 20.0, 34.0),
                    tracked(8, 100, "Referee", 40.0, 36.0),
                    player(2, 55.0, 40.0),
                    player(9, 54.9, 40.0),
                    ball(40.0, 36.0),
                ],
            ),
            frame(
                3,
                1.0,
                vec![
                    player(1, 20.0, 34.0),
                    tracked(8, 100, "Referee", 54.6, 40.0),
                    player(2, 55.0, 40.0),
                    player(9, 54.9, 40.0),
                    ball(54.8, 40.0),
                ],
            ),
            frame(
                4,
                1.2,
                vec![
                    player(1, 20.0, 34.0),
                    tracked(8, 100, "Referee", 54.6, 40.0),
                    player(2, 55.0, 40.0),
                    player(9, 54.9, 40.0),
                    ball(54.9, 40.0),
                ],
            ),
        ]);

        let events = detect_events(&result, &mapper, &assignments, &roles);

        assert_eq!(events.passes.len(), 1);
        assert_eq!(events.passes[0].outcome, PassOutcome::Completed);
        assert_eq!(events.passes[0].passer_id, 1);
        assert_eq!(events.passes[0].receiver_id, 2);
        assert!(events.by_player.iter().all(|player| player.track_id != 8));
        assert!(events.by_player.iter().all(|player| player.track_id != 9));
    }

    /// The ball is above player 2's hips, so that player does not gain control.
    #[test]
    fn airborne_ball_near_a_player_is_not_control() {
        let mapper = identity_mapper();
        let assignments = teams(&[(1, TeamId::TeamA), (2, TeamId::TeamA)]);
        let result = tracking(vec![
            frame(
                0,
                0.0,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(20.4, 34.0),
                ],
            ),
            frame(
                1,
                0.2,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(20.5, 34.0),
                ],
            ),
            // Ball bottom is above player 2's hips and horizontally on top of them.
            frame(
                2,
                0.5,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(55.0, 32.0),
                ],
            ),
            frame(
                3,
                0.8,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(55.0, 32.0),
                ],
            ),
            frame(
                4,
                1.1,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(55.0, 32.0),
                ],
            ),
        ]);

        let events = detect_events(&result, &mapper, &assignments, &HashMap::new());

        assert!(
            events.passes.is_empty(),
            "an airborne ball is not player 2 receiving a pass"
        );
        assert!(events.shots.is_empty());
        assert!(events.by_player.iter().all(|player| player.track_id != 2));
    }

    /// The ball leaves a foot, is missed for well over the short dropout, then
    /// another player has it. That hole is not a pass, even though it is under
    /// the 3.5 s flight limit.
    #[test]
    fn a_pass_is_not_declared_across_a_long_detection_hole() {
        let mapper = identity_mapper();
        let assignments = teams(&[(1, TeamId::TeamA), (2, TeamId::TeamA)]);
        let result = tracking(vec![
            frame(
                0,
                0.0,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(20.3, 34.0),
                ],
            ),
            frame(
                1,
                0.2,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(20.4, 34.0),
                ],
            ),
            frame(
                2,
                1.6,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(54.7, 34.0),
                ],
            ),
            frame(
                3,
                1.8,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(54.8, 34.0),
                ],
            ),
        ]);

        let events = detect_events(&result, &mapper, &assignments, &HashMap::new());

        assert!(
            events.passes.is_empty(),
            "1.4 s with no ball is not a completed pass"
        );
        assert!(events.shots.is_empty());
    }

    /// After the ball leaves the foot it can still be the nearest player inside
    /// 3 m. The release stays the last frame at the feet, not that grass frame.
    #[test]
    fn release_is_the_last_touch_at_the_feet_not_a_nearby_loose_ball() {
        let mapper = identity_mapper();
        let assignments = teams(&[(1, TeamId::TeamA), (2, TeamId::TeamA)]);
        let result = tracking(vec![
            frame(
                0,
                0.0,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(20.3, 34.0),
                ],
            ),
            frame(
                1,
                0.2,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(20.4, 34.0),
                ],
            ),
            // 2.4 m to the side: inside the old 3 m radius, out in the grass.
            frame(
                2,
                0.4,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(22.8, 34.0),
                ],
            ),
            frame(
                3,
                0.6,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(23.0, 34.0),
                ],
            ),
            frame(
                4,
                0.8,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(40.0, 34.0),
                ],
            ),
            frame(
                5,
                1.0,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(54.7, 34.0),
                ],
            ),
            frame(
                6,
                1.2,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(54.8, 34.0),
                ],
            ),
        ]);

        let events = detect_events(&result, &mapper, &assignments, &HashMap::new());

        assert_eq!(events.passes.len(), 1);
        let pass = &events.passes[0];
        assert_eq!(pass.passer_id, 1);
        assert_eq!(pass.receiver_id, 2);
        assert_eq!(pass.outcome, PassOutcome::Completed);
        assert_eq!(pass.start_frame, 1, "release is the foot, not the grass");
        assert!(near(pass.start_pos.x, 20.4), "start x {}", pass.start_pos.x);
        assert!(near(pass.end_pos.x, 54.7), "end x {}", pass.end_pos.x);
    }

    /// A grass patch the size of the ball can be the nearest "player". It is
    /// not the passer; the real player at the ball is.
    #[test]
    fn a_ball_sized_box_is_not_the_passer() {
        let mapper = identity_mapper();
        let assignments = teams(&[(1, TeamId::TeamA), (2, TeamId::TeamA), (9, TeamId::TeamA)]);
        let mut blob = tracked(9, 0, "Player", 20.4, 34.0);
        blob.bbox = BBox {
            x1: 19.9,
            y1: 33.0,
            x2: 20.9,
            y2: 34.0,
        };
        let result = tracking(vec![
            frame(
                0,
                0.0,
                vec![
                    player(1, 20.0, 34.0),
                    blob.clone(),
                    player(2, 55.0, 34.0),
                    ball(20.4, 34.0),
                ],
            ),
            frame(
                1,
                0.2,
                vec![
                    player(1, 20.0, 34.0),
                    blob,
                    player(2, 55.0, 34.0),
                    ball(20.4, 34.0),
                ],
            ),
            frame(
                2,
                0.6,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(40.0, 34.0),
                ],
            ),
            frame(
                3,
                1.0,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(54.7, 34.0),
                ],
            ),
            frame(
                4,
                1.2,
                vec![
                    player(1, 20.0, 34.0),
                    player(2, 55.0, 34.0),
                    ball(54.8, 34.0),
                ],
            ),
        ]);

        let events = detect_events(&result, &mapper, &assignments, &HashMap::new());

        assert_eq!(events.passes.len(), 1);
        assert_eq!(events.passes[0].passer_id, 1);
        assert_eq!(events.passes[0].receiver_id, 2);
        assert!(events.by_player.iter().all(|player| player.track_id != 9));
    }

    /// A ball that appears in the goal after a long miss is not a shot.
    #[test]
    fn a_shot_is_not_declared_across_a_long_detection_hole() {
        let mapper = identity_mapper();
        let assignments = teams(&[(1, TeamId::TeamA)]);
        let result = tracking(vec![
            frame(0, 0.0, vec![player(1, 72.0, 34.0), ball(72.3, 34.0)]),
            frame(1, 0.2, vec![player(1, 72.0, 34.0), ball(72.4, 34.0)]),
            frame(2, 1.8, vec![player(1, 72.0, 34.0), ball(106.5, 34.1)]),
        ]);

        let events = detect_events(&result, &mapper, &assignments, &HashMap::new());

        assert!(events.shots.is_empty(), "a 1.6 s hole is not a strike");
        assert!(events.passes.is_empty());
    }

    #[test]
    fn events_tab_text_matches_the_window_wording() {
        let mut events = EventAnalysis::empty();
        events.passes.push(PassEvent {
            start_frame: 80,
            end_frame: 95,
            start_secs: 3.2,
            end_secs: 3.8,
            passer_id: 4,
            receiver_id: 7,
            passer_team: Some(TeamId::TeamA),
            receiver_team: Some(TeamId::TeamA),
            outcome: PassOutcome::Completed,
            start_pos: Point2D { x: 40.0, y: 30.0 },
            end_pos: Point2D { x: 52.0, y: 28.0 },
            distance_m: 12.0,
        });
        events.shots.push(ShotEvent {
            start_frame: 200,
            end_frame: 210,
            start_secs: 8.0,
            end_secs: 8.4,
            shooter_id: Some(4),
            team: Some(TeamId::TeamA),
            start_pos: Point2D { x: 90.0, y: 34.0 },
            end_pos: Point2D { x: 104.0, y: 34.0 },
            distance_m: 14.0,
            speed_mps: 18.4,
            attacking_right: true,
        });
        events.by_team[0].passes.attempted = 1;
        events.by_team[0].passes.completed = 1;
        events.by_team[0].passes.completion_pct = 100.0;
        events.by_team[0].shots = 1;
        events.by_player.push(PlayerEventStats {
            track_id: 4,
            team: Some(TeamId::TeamA),
            passes: events.by_team[0].passes,
            shots: 1,
        });

        let text = events_tab_text(&events, false, |team| match team {
            TeamId::TeamA => "Red".to_string(),
            TeamId::TeamB => "Blue".to_string(),
        });

        assert!(!text.empty);
        assert_eq!(
            text.team_lines,
            vec![
                "Red: 1/1 passes (100% complete) · 1 shots".to_string(),
                "Blue: 0/0 passes (0% complete) · 0 shots".to_string(),
            ]
        );
        assert_eq!(
            text.player_lines,
            vec!["#4  Red  ·  1/1 passes (100%)  ·  1 shots".to_string()]
        );
        assert_eq!(text.timeline.len(), 2);
        assert_eq!(
            text.timeline[0].line,
            "3.2s   completed pass   #4 → #7   12.0m"
        );
        assert_eq!(text.timeline[0].frame, 80);
        assert_eq!(
            text.timeline[1].line,
            "8.0s   shot   #4   18 m/s   right goal"
        );
        assert!(text.notice.is_none());

        let approximate = events_tab_text(&events, true, |team| match team {
            TeamId::TeamA => "Red".to_string(),
            TeamId::TeamB => "Blue".to_string(),
        });
        assert_eq!(
            approximate.timeline[0].line,
            "3.2s   completed pass   #4 → #7   ≈12 m"
        );
        assert_eq!(
            approximate.timeline[1].line,
            "8.0s   shot   #4   ≈18 m/s   right goal"
        );
        assert!(approximate.notice.is_some());
        assert_eq!(text.timeline[1].frame, 200);
    }
}

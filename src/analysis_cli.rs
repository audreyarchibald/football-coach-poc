// analysis_cli.rs — Run the coach analysis without opening the window.
//
// `football-coach-poc --analyze --video clip.mp4 --output report.json`
// decodes the clip into a bounded-memory frame cache, fits the pitch, and
// runs the same pipeline as Run Analysis. It prints the Events tab text and
// can save annotated frames.

use crate::detection::config::{
    finalize_for_model, load_config_file, resolve_model_path, selection_warning,
    startup_detector_config, startup_search_dirs, ModelSearch, ProfilePreference,
};
use crate::detection::{FrameDetections, COCO_SPORTS_BALL};
use crate::metrics::coach::{team_label, TeamId, TrackRole};
use crate::metrics::events::events_tab_text;
use crate::pitch_awareness::{auto_calibrate_frames, detect_relevant_segments};
use crate::pitch_mapping::{
    CalibrationBasis, HomographyCalibration, PitchMapper, Point2D, PITCH_LENGTH, PITCH_WIDTH,
};
use crate::tracker::{FrameTracks, TrackedObject, TrackingResult};
use crate::video_processor::{open_frame_store, FrameAccess, FrameStore};
use anyhow::{anyhow, Context, Result};
use image::{Rgb, RgbImage};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub fn run(args: &[String]) -> Result<()> {
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", usage());
        return Ok(());
    }
    let video = flag(args, "--video").ok_or_else(|| anyhow!("{}", usage()))?;
    let output = flag(args, "--output").ok_or_else(|| anyhow!("{}", usage()))?;
    let max_frames = match flag(args, "--max-frames") {
        Some(value) => {
            let parsed: u64 = value
                .parse()
                .context("--max-frames must be a positive integer")?;
            if parsed == 0 {
                return Err(anyhow!("--max-frames must be at least 1"));
            }
            Some(parsed)
        }
        None => None,
    };

    let (config, model_path) = resolve_detector(args)?;
    let video_path = PathBuf::from(&video);
    let frames = open_frame_store(&video_path, max_frames)?;
    if frames.is_empty() {
        return Err(anyhow!("The video decoded to zero frames"));
    }
    let info = frames.info().clone();

    let mut calibration = HomographyCalibration::default();
    if let Some(auto) = auto_calibrate_frames(&frames) {
        calibration = auto.calibration;
    }
    let trim = detect_relevant_segments(&frames, 10, 0.42, 1.5, 20);
    let use_trim = !args.iter().any(|arg| arg == "--no-trim");

    let analysis = crate::pipeline::analyse_frames(
        &frames,
        info.fps,
        &model_path,
        config,
        calibration,
        use_trim,
        Some(trim),
        |_| {},
    )
    .map_err(|error| anyhow!(error))?;

    crate::export::export_json(
        Path::new(&output),
        &video_path.display().to_string(),
        &analysis.tracking,
        &analysis.metrics,
        &analysis.insights,
    )?;

    print_report(&video_path, &info, &frames, &analysis);
    print_events_tab(&analysis.metrics);

    if let Some(dir) = flag(args, "--annotate") {
        let dir = PathBuf::from(dir);
        std::fs::create_dir_all(&dir)?;
        save_annotations(&dir, &frames, &analysis)?;
        println!("annotated_frames: {}", dir.display());
    }
    println!("json: {output}");
    Ok(())
}

fn resolve_detector(
    args: &[String],
) -> Result<(crate::detection::config::DetectorConfig, PathBuf)> {
    let (mut config, config_dir) = if let Some(path) = flag(args, "--config") {
        let path = PathBuf::from(path);
        let config = load_config_file(&path)?;
        let dir = path.parent().map(Path::to_path_buf);
        (config, dir)
    } else {
        startup_detector_config()
    };
    if let Some(profile) = flag(args, "--profile") {
        config.profile = ProfilePreference::parse(&profile)
            .ok_or_else(|| anyhow!("--profile must be auto, football, or coco (got {profile})"))?;
        if flag(args, "--model").is_none() {
            config.model_path = None;
        }
    }
    if let Some(model) = flag(args, "--model") {
        config.model_path = Some(PathBuf::from(model));
    }

    let env_model = std::env::var_os("FOOTBALL_COACH_MODEL").map(PathBuf::from);
    let explicit_from_env = flag(args, "--model").is_none() && config.model_path.is_none();
    let explicit = config.model_path.clone().or(env_model);
    let dirs = startup_search_dirs();
    let found = resolve_model_path(&ModelSearch {
        explicit: explicit.as_deref(),
        explicit_base: if explicit_from_env {
            None
        } else {
            config_dir.as_deref()
        },
        search_dirs: &dirs,
        profile: config.profile,
    });
    let Some(model_path) = found else {
        return Err(anyhow!(
            "No ONNX model found. Run scripts/fetch_football_model.py, or pass --model path/to/file.onnx.\n{}",
            usage()
        ));
    };
    let config = finalize_for_model(config, Some(&model_path));
    if let Some(warning) = selection_warning(config.profile, Some(&model_path)) {
        eprintln!("{warning}");
    }
    Ok((config, model_path))
}

fn print_report(
    video: &Path,
    info: &crate::video_processor::VideoInfo,
    frames: &FrameStore,
    analysis: &crate::pipeline::LoadedClipAnalysis,
) {
    let decoded = frames.len();
    let metrics = &analysis.metrics;
    let coach = &metrics.coach_metrics;
    println!("video: {}", video.display());
    println!(
        "source: {}x{} @ {:.3} fps, container {:.2}s",
        info.width, info.height, info.fps, info.duration_secs
    );
    println!("detector: {}", analysis.detector_summary);
    println!("decoded_frames: {decoded}");
    println!("pretrim_frames: {}", analysis.pretrim_frames);
    println!("analysed_frames: {}", analysis.analysed_frames);
    println!("calibration: {}", analysis.calibration.summary());
    println!(
        "calibration_basis: {}",
        basis_name(analysis.calibration.basis)
    );
    println!(
        "calibration_confidence: {}",
        analysis
            .calibration
            .confidence
            .map(|value| format!("{value:.3}"))
            .unwrap_or_else(|| "none".to_string())
    );
    println!(
        "line_landmarks: {}",
        analysis.calibration.line_correspondences.len()
    );
    println!(
        "frame_maps: {} of {} ({} fitted on their own lines)",
        analysis.mapper.frame_map_count(),
        analysis.analysed_frames,
        analysis.mapper.own_frame_fits()
    );
    let mut widths = Vec::new();
    let step = (frames.len() / 8).max(1);
    for index in (0..frames.len()).step_by(step) {
        frames.with_frame(index, |frame| {
            if let Some(width) = crate::pitch_awareness::estimated_pitch_width_at(
                &frame.image,
                &analysis.mapper,
                frame.index,
            ) {
                widths.push(width);
            }
        });
    }
    if !widths.is_empty() {
        widths.sort_by(|a, b| a.total_cmp(b));
        println!("estimated_pitch_width_m: {:.1}", widths[widths.len() / 2]);
    }
    print_attacking_direction(&analysis);
    println!(
        "measurements_are_approximate: {}",
        metrics.measurements_are_approximate
    );
    if !metrics.measurement_note.is_empty() {
        println!("measurement_note: {}", metrics.measurement_note);
    }
    let mut shapes: Vec<_> = coach.team_shapes.values().collect();
    shapes.sort_by_key(|shape| team_label(shape.team, coach));
    for shape in shapes {
        println!(
            "team_depth: {} {}",
            team_label(shape.team, coach),
            crate::pitch_mapping::format_measure(
                shape.depth_m,
                1,
                metrics.measurements_are_approximate
            )
        );
    }

    let (ball_frames, ball_boxes, player_boxes, keeper_boxes, referee_boxes) =
        count_detections(&analysis.detections);
    println!("ball_detection_frames: {ball_frames}");
    println!("ball_detection_boxes: {ball_boxes}");
    println!("player_detection_boxes: {player_boxes}");
    println!("goalkeeper_detection_boxes: {keeper_boxes}");
    println!("referee_detection_boxes: {referee_boxes}");

    let ball_track_frames = analysis
        .tracking
        .frame_tracks
        .iter()
        .filter(|frame| frame.tracks.iter().any(|track| track.class_name == "Ball"))
        .count();
    let ball_fresh_frames = analysis
        .tracking
        .frame_tracks
        .iter()
        .filter(|frame| {
            frame
                .tracks
                .iter()
                .any(|track| track.class_name == "Ball" && track.time_since_update == 0)
        })
        .count();
    println!("ball_track_frames: {ball_track_frames}");
    println!("ball_fresh_track_frames: {ball_fresh_frames}");

    let tracks = player_tracks(&analysis.tracking);
    let max_simultaneous = analysis
        .tracking
        .frame_tracks
        .iter()
        .map(|frame| {
            frame
                .tracks
                .iter()
                .filter(|track| track.class_name == "Player")
                .count()
        })
        .max()
        .unwrap_or(0);
    let short_tracks = tracks.iter().filter(|track| track.secs < 1.0).count();
    let mut lengths: Vec<f64> = tracks.iter().map(|track| track.secs).collect();
    lengths.sort_by(|a, b| a.total_cmp(b));
    let median = if lengths.is_empty() {
        0.0
    } else {
        lengths[lengths.len() / 2]
    };
    println!("unique_player_tracks: {}", tracks.len());
    println!("max_simultaneous_players: {max_simultaneous}");
    let max_secs = lengths.last().copied().unwrap_or(0.0);
    println!("player_tracks_under_1s: {short_tracks}");
    println!("median_player_track_secs: {median:.2}");
    println!("max_player_track_secs: {max_secs:.2}");

    let mut team_a = 0usize;
    let mut team_b = 0usize;
    let mut keepers = 0usize;
    let mut referees = 0usize;
    let mut other = 0usize;
    for track in &tracks {
        match coach.track_roles.get(&track.id) {
            Some(TrackRole::Team(TeamId::TeamA)) => team_a += 1,
            Some(TrackRole::Team(TeamId::TeamB)) => team_b += 1,
            Some(TrackRole::Goalkeeper) => keepers += 1,
            Some(TrackRole::Referee) => referees += 1,
            None => other += 1,
        }
    }
    // Detector keepers and referees are not in `tracks` (those are class Player only).
    let detector_keepers = analysis
        .tracking
        .track_classes
        .values()
        .filter(|name| *name == "Goalkeeper")
        .count();
    let detector_referees = analysis
        .tracking
        .track_classes
        .values()
        .filter(|name| *name == "Referee")
        .count();
    println!(
        "team_a_tracks: {team_a} ({})",
        team_label(TeamId::TeamA, coach)
    );
    println!(
        "team_b_tracks: {team_b} ({})",
        team_label(TeamId::TeamB, coach)
    );
    println!("colour_goalkeeper_tracks: {keepers}");
    println!("colour_referee_tracks: {referees}");
    println!("unassigned_player_tracks: {other}");
    println!("goalkeeper_tracks: {detector_keepers}");
    println!("referee_tracks: {detector_referees}");

    let possession = &metrics.match_analysis.possession;
    println!(
        "possession_sampled_secs: {:.2}",
        possession.total_sampled_secs
    );
    for team in &possession.teams {
        println!(
            "possession_{}: {} {:.2}s {:.1}%",
            match team.team {
                TeamId::TeamA => "a",
                TeamId::TeamB => "b",
            },
            team_label(team.team, coach),
            team.time_secs,
            team.share_pct
        );
    }
    println!("presses: {}", metrics.pressing_events.len());
    let mut zones: HashMap<String, usize> = HashMap::new();
    for event in &metrics.pressing_events {
        *zones
            .entry(crate::pitch_mapping::qualify_zone(
                &event.zone.to_string(),
                metrics.measurements_are_approximate,
            ))
            .or_insert(0) += 1;
    }
    let mut zone_parts: Vec<_> = zones.into_iter().collect();
    zone_parts.sort();
    println!(
        "press_zones: {}",
        if zone_parts.is_empty() {
            "none".to_string()
        } else {
            zone_parts
                .iter()
                .map(|(zone, count)| format!("{zone}={count}"))
                .collect::<Vec<_>>()
                .join(", ")
        }
    );
    let passes = &metrics.events.passes;
    let completed = passes
        .iter()
        .filter(|pass| pass.outcome == crate::metrics::events::PassOutcome::Completed)
        .count();
    let intercepted = passes
        .iter()
        .filter(|pass| pass.outcome == crate::metrics::events::PassOutcome::Intercepted)
        .count();
    let unknown = passes.len() - completed - intercepted;
    println!("passes: {}", passes.len());
    println!("passes_completed: {completed}");
    println!("passes_intercepted: {intercepted}");
    println!("passes_unknown: {unknown}");
    println!("shots: {}", metrics.events.shots.len());
}

fn print_attacking_direction(analysis: &crate::pipeline::LoadedClipAnalysis) {
    let coach = &analysis.metrics.coach_metrics;
    let mapper = &analysis.mapper;
    let tracks = &analysis.tracking.frame_tracks;
    if tracks.is_empty() {
        return;
    }
    let mid = tracks.len() / 2;
    let first = team_mean_x(&tracks[..mid.max(1)], mapper, &coach.team_assignments);
    let second = team_mean_x(&tracks[mid..], mapper, &coach.team_assignments);
    let label = |team: crate::metrics::coach::TeamId| team_label(team, coach);
    for team in [
        crate::metrics::coach::TeamId::TeamA,
        crate::metrics::coach::TeamId::TeamB,
    ] {
        let (Some(a), Some(b)) = (first.get(&team), second.get(&team)) else {
            continue;
        };
        println!(
            "team_mean_x: {} first_half {:.1} second_half {:.1}",
            label(team),
            a,
            b
        );
    }
    if let (Some(a1), Some(b1), Some(a2), Some(b2)) = (
        first.get(&crate::metrics::coach::TeamId::TeamA),
        first.get(&crate::metrics::coach::TeamId::TeamB),
        second.get(&crate::metrics::coach::TeamId::TeamA),
        second.get(&crate::metrics::coach::TeamId::TeamB),
    ) {
        let first_a_right = a1 >= b1;
        let second_a_right = a2 >= b2;
        println!(
            "attacking_direction_consistent: {}",
            first_a_right == second_a_right
        );
        println!(
            "attacking_direction: {} attacks {}",
            label(crate::metrics::coach::TeamId::TeamA),
            if first_a_right { "right" } else { "left" }
        );
    }
}

fn team_mean_x(
    frames: &[FrameTracks],
    mapper: &PitchMapper,
    assignments: &HashMap<u32, crate::metrics::coach::TeamId>,
) -> HashMap<crate::metrics::coach::TeamId, f64> {
    let mut sum: HashMap<crate::metrics::coach::TeamId, (f64, u64)> = HashMap::new();
    for frame in frames {
        for track in &frame.tracks {
            if track.class_name != "Player" {
                continue;
            }
            let Some(&team) = assignments.get(&track.track_id) else {
                continue;
            };
            let point = mapper.bbox_to_pitch_at(
                frame.frame_index,
                track.bbox.x1,
                track.bbox.y1,
                track.bbox.x2,
                track.bbox.y2,
            );
            if !point.x.is_finite() {
                continue;
            }
            let entry = sum.entry(team).or_insert((0.0, 0));
            entry.0 += point.x;
            entry.1 += 1;
        }
    }
    sum.into_iter()
        .filter_map(|(team, (total, count))| (count > 0).then_some((team, total / count as f64)))
        .collect()
}

fn print_events_tab(metrics: &crate::metrics::ClipMetrics) {
    let coach = &metrics.coach_metrics;
    let text = events_tab_text(
        &metrics.events,
        metrics.measurements_are_approximate,
        |team| team_label(team, coach),
    );
    println!("events_tab_empty: {}", text.empty);
    println!("--- events tab ---");
    if let Some(notice) = &text.notice {
        println!("{notice}");
    }
    if text.empty {
        println!("No passes or shots detected in this clip.");
        return;
    }
    println!("Teams");
    for line in &text.team_lines {
        println!("{line}");
    }
    if !text.player_lines.is_empty() {
        println!("Players");
        for line in &text.player_lines {
            println!("{line}");
        }
    }
    println!("Timeline");
    for row in &text.timeline {
        println!("{}", row.line);
    }
}

struct PlayerSpan {
    id: u32,
    secs: f64,
}

fn player_tracks(tracking: &TrackingResult) -> Vec<PlayerSpan> {
    let mut first: HashMap<u32, f64> = HashMap::new();
    let mut last: HashMap<u32, f64> = HashMap::new();
    for frame in &tracking.frame_tracks {
        for track in &frame.tracks {
            if track.class_name != "Player" {
                continue;
            }
            first.entry(track.track_id).or_insert(frame.timestamp_secs);
            last.insert(track.track_id, frame.timestamp_secs);
        }
    }
    let mut spans: Vec<_> = first
        .into_iter()
        .map(|(id, start)| PlayerSpan {
            id,
            secs: (last.get(&id).copied().unwrap_or(start) - start).max(0.0),
        })
        .collect();
    spans.sort_by_key(|span| span.id);
    spans
}

fn count_detections(detections: &[FrameDetections]) -> (usize, usize, usize, usize, usize) {
    let mut ball_frames = 0usize;
    let mut ball_boxes = 0usize;
    let mut player_boxes = 0usize;
    let mut keeper_boxes = 0usize;
    let mut referee_boxes = 0usize;
    for frame in detections {
        let mut saw_ball = false;
        for detection in &frame.detections {
            match detection.class_name.as_str() {
                "Ball" => {
                    ball_boxes += 1;
                    saw_ball = true;
                }
                "Player" => player_boxes += 1,
                "Goalkeeper" => keeper_boxes += 1,
                "Referee" => referee_boxes += 1,
                _ => {}
            }
        }
        if saw_ball {
            ball_frames += 1;
        }
    }
    (
        ball_frames,
        ball_boxes,
        player_boxes,
        keeper_boxes,
        referee_boxes,
    )
}

fn save_annotations(
    dir: &Path,
    frames: &FrameStore,
    analysis: &crate::pipeline::LoadedClipAnalysis,
) -> Result<()> {
    for secs in [2.0, 4.2, 10.0, 18.0, 26.0] {
        let Some(store_index) = nearest_frame_index(frames, secs) else {
            continue;
        };
        let frame = frames.cloned_frame(store_index);
        let Some(dets) = analysis
            .detections
            .iter()
            .find(|dets| dets.frame_index == frame.index)
        else {
            continue;
        };
        let mut image = frame.image.clone();
        for detection in &dets.detections {
            stroke_rect(
                &mut image,
                detection.bbox.x1,
                detection.bbox.y1,
                detection.bbox.x2,
                detection.bbox.y2,
                class_color(&detection.class_name),
                2,
            );
        }
        let path = dir.join(format!("boxes_{secs:.1}s_f{}.png", frame.index));
        image.save(&path)?;
        if let Some(tracks) = analysis
            .tracking
            .frame_tracks
            .iter()
            .find(|tracks| tracks.frame_index == frame.index)
        {
            let mut labelled = frame.image.clone();
            draw_tracks(
                &mut labelled,
                tracks,
                &analysis.metrics.coach_metrics.track_roles,
            );
            labelled.save(dir.join(format!("tracks_{secs:.1}s_f{}.png", frame.index)))?;
        }
    }

    let mut moments: Vec<(String, u64)> = Vec::new();
    for (index, pass) in analysis.metrics.events.passes.iter().enumerate() {
        moments.push((format!("pass_{index:02}"), pass.start_frame));
    }
    for (index, shot) in analysis.metrics.events.shots.iter().enumerate() {
        moments.push((format!("shot_{index:02}"), shot.start_frame));
    }
    let keep = spread_moments(&moments, 6);
    for (name, frame_index) in keep {
        let Some(store_index) =
            (0..frames.len()).find(|&index| frames.source_index(index) == frame_index)
        else {
            continue;
        };
        let frame = frames.cloned_frame(store_index);
        let Some(tracks) = analysis
            .tracking
            .frame_tracks
            .iter()
            .find(|tracks| tracks.frame_index == frame_index)
        else {
            continue;
        };
        let mut image = frame.image.clone();
        draw_tracks(
            &mut image,
            tracks,
            &analysis.metrics.coach_metrics.track_roles,
        );
        image.save(dir.join(format!("{name}_f{frame_index}.png")))?;
        let pitch = draw_pitch(
            &analysis.mapper,
            tracks,
            &analysis.metrics.coach_metrics.track_roles,
            frame.image.width(),
            frame.image.height(),
        );
        pitch.save(dir.join(format!("{name}_f{frame_index}_pitch.png")))?;
    }
    Ok(())
}

fn spread_moments(moments: &[(String, u64)], limit: usize) -> Vec<(String, u64)> {
    if moments.len() <= limit {
        return moments.to_vec();
    }
    let mut kept = Vec::new();
    let last = moments.len() - 1;
    for slot in 0..limit {
        let index = slot * last / (limit - 1);
        let item = &moments[index];
        if kept.last().map(|prev: &(String, u64)| prev.1) != Some(item.1) {
            kept.push(item.clone());
        }
    }
    kept
}

fn nearest_frame_index(frames: &FrameStore, secs: f64) -> Option<usize> {
    (0..frames.len()).min_by(|&a, &b| {
        (frames.timestamp_secs(a) - secs)
            .abs()
            .total_cmp(&(frames.timestamp_secs(b) - secs).abs())
    })
}

fn draw_tracks(image: &mut RgbImage, tracks: &FrameTracks, roles: &HashMap<u32, TrackRole>) {
    for track in &tracks.tracks {
        let color = track_color(track, roles);
        stroke_rect(
            image,
            track.bbox.x1,
            track.bbox.y1,
            track.bbox.x2,
            track.bbox.y2,
            color,
            2,
        );
        draw_label(
            image,
            track.bbox.x1,
            track.bbox.y1,
            &track.track_id.to_string(),
            color,
        );
    }
}

/// 3×5 digits, scaled up so a track id is readable on a 720p frame.
fn draw_label(image: &mut RgbImage, x: f32, y: f32, text: &str, color: [u8; 3]) {
    let scale = 3i32;
    let glyph_w = 3 * scale;
    let glyph_h = 5 * scale;
    let gap = scale;
    let width = text.len() as i32 * (glyph_w + gap);
    let left = x.round() as i32;
    let top = (y.round() as i32 - glyph_h - 4).max(0);
    for py in top..top + glyph_h + 2 {
        for px in left..left + width + 2 {
            if px >= 0 && py >= 0 && (px as u32) < image.width() && (py as u32) < image.height() {
                image.put_pixel(px as u32, py as u32, Rgb([0, 0, 0]));
            }
        }
    }
    let rgb = Rgb(color);
    for (index, ch) in text.chars().enumerate() {
        let Some(rows) = digit_rows(ch) else {
            continue;
        };
        let origin_x = left + index as i32 * (glyph_w + gap);
        for (row, bits) in rows.iter().enumerate() {
            for col in 0..3 {
                if bits & (1 << (2 - col)) == 0 {
                    continue;
                }
                for sy in 0..scale {
                    for sx in 0..scale {
                        let px = origin_x + col * scale + sx;
                        let py = top + row as i32 * scale + sy;
                        if px >= 0
                            && py >= 0
                            && (px as u32) < image.width()
                            && (py as u32) < image.height()
                        {
                            image.put_pixel(px as u32, py as u32, rgb);
                        }
                    }
                }
            }
        }
    }
}

fn digit_rows(ch: char) -> Option<[u8; 5]> {
    Some(match ch {
        '0' => [0b111, 0b101, 0b101, 0b101, 0b111],
        '1' => [0b010, 0b110, 0b010, 0b010, 0b111],
        '2' => [0b111, 0b001, 0b111, 0b100, 0b111],
        '3' => [0b111, 0b001, 0b111, 0b001, 0b111],
        '4' => [0b101, 0b101, 0b111, 0b001, 0b001],
        '5' => [0b111, 0b100, 0b111, 0b001, 0b111],
        '6' => [0b111, 0b100, 0b111, 0b101, 0b111],
        '7' => [0b111, 0b001, 0b001, 0b001, 0b001],
        '8' => [0b111, 0b101, 0b111, 0b101, 0b111],
        '9' => [0b111, 0b101, 0b111, 0b001, 0b111],
        _ => return None,
    })
}

fn draw_pitch(
    mapper: &PitchMapper,
    tracks: &FrameTracks,
    roles: &HashMap<u32, TrackRole>,
    frame_width: u32,
    frame_height: u32,
) -> RgbImage {
    let scale = 6.0;
    let margin = 16.0;
    let width = (PITCH_LENGTH * scale + margin * 2.0) as u32;
    let height = (PITCH_WIDTH * scale + margin * 2.0) as u32;
    let mut image = RgbImage::from_pixel(width, height, Rgb([24, 92, 42]));
    let map = |x: f64, y: f64| -> (i32, i32) {
        ((margin + x * scale) as i32, (margin + y * scale) as i32)
    };
    let (x0, y0) = map(0.0, 0.0);
    let (x1, y1) = map(PITCH_LENGTH, PITCH_WIDTH);
    stroke_rect(
        &mut image,
        x0 as f32,
        y0 as f32,
        x1 as f32,
        y1 as f32,
        [230, 230, 230],
        2,
    );
    let (hx, _) = map(PITCH_LENGTH / 2.0, 0.0);
    for y in y0..y1 {
        if let Some(pixel) = image.get_pixel_mut_checked(hx as u32, y as u32) {
            *pixel = Rgb([230, 230, 230]);
        }
    }
    draw_frame_footprint(
        &mut image,
        mapper,
        tracks.frame_index,
        frame_width,
        frame_height,
        &map,
    );

    let players: Vec<(f32, f32, f32, f32)> = tracks
        .tracks
        .iter()
        .filter(|track| track.class_name != "Ball")
        .map(|track| (track.bbox.x1, track.bbox.y1, track.bbox.x2, track.bbox.y2))
        .collect();
    if let Some(ball) = tracks
        .tracks
        .iter()
        .find(|track| track.class_id == COCO_SPORTS_BALL || track.class_name == "Ball")
    {
        let projected = crate::pitch_mapping::project_ball_at(
            mapper,
            Some(tracks.frame_index),
            (ball.bbox.x1, ball.bbox.y1, ball.bbox.x2, ball.bbox.y2),
            &players,
        );
        let (x, y) = map(projected.pitch.x, projected.pitch.y);
        fill_disc(&mut image, x, y, 4, [255, 140, 20]);
    }
    for track in &tracks.tracks {
        if track.class_name == "Ball" {
            continue;
        }
        let point = mapper.bbox_to_pitch_at(
            tracks.frame_index,
            track.bbox.x1,
            track.bbox.y1,
            track.bbox.x2,
            track.bbox.y2,
        );
        let (x, y) = map(point.x, point.y);
        fill_disc(&mut image, x, y, 5, track_color(track, roles));
    }
    image
}

fn track_color(track: &TrackedObject, roles: &HashMap<u32, TrackRole>) -> [u8; 3] {
    if track.class_name == "Ball" {
        return [255, 140, 20];
    }
    if track.class_name == "Goalkeeper" {
        return [170, 80, 220];
    }
    if track.class_name == "Referee" {
        return [240, 220, 40];
    }
    match roles.get(&track.track_id) {
        Some(TrackRole::Team(TeamId::TeamA)) => [220, 50, 50],
        Some(TrackRole::Team(TeamId::TeamB)) => [40, 90, 220],
        Some(TrackRole::Goalkeeper) => [170, 80, 220],
        Some(TrackRole::Referee) => [240, 220, 40],
        None => [230, 230, 230],
    }
}

fn class_color(name: &str) -> [u8; 3] {
    match name {
        "Ball" => [255, 140, 20],
        "Goalkeeper" => [170, 80, 220],
        "Referee" => [240, 220, 40],
        _ => [40, 220, 80],
    }
}

fn stroke_rect(
    image: &mut RgbImage,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    color: [u8; 3],
    thickness: i32,
) {
    let left = x1.min(x2).round() as i32;
    let right = x1.max(x2).round() as i32;
    let top = y1.min(y2).round() as i32;
    let bottom = y1.max(y2).round() as i32;
    let rgb = Rgb(color);
    for t in 0..thickness {
        hline(image, left, right, top + t, rgb);
        hline(image, left, right, bottom - t, rgb);
        vline(image, top, bottom, left + t, rgb);
        vline(image, top, bottom, right - t, rgb);
    }
}

fn hline(image: &mut RgbImage, x0: i32, x1: i32, y: i32, color: Rgb<u8>) {
    if y < 0 || y as u32 >= image.height() {
        return;
    }
    for x in x0.min(x1)..=x0.max(x1) {
        if x >= 0 && (x as u32) < image.width() {
            image.put_pixel(x as u32, y as u32, color);
        }
    }
}

fn vline(image: &mut RgbImage, y0: i32, y1: i32, x: i32, color: Rgb<u8>) {
    if x < 0 || x as u32 >= image.width() {
        return;
    }
    for y in y0.min(y1)..=y0.max(y1) {
        if y >= 0 && (y as u32) < image.height() {
            image.put_pixel(x as u32, y as u32, color);
        }
    }
}

fn fill_disc(image: &mut RgbImage, cx: i32, cy: i32, radius: i32, color: [u8; 3]) {
    let rgb = Rgb(color);
    for y in (cy - radius)..=(cy + radius) {
        for x in (cx - radius)..=(cx + radius) {
            let dx = x - cx;
            let dy = y - cy;
            if dx * dx + dy * dy > radius * radius {
                continue;
            }
            if x >= 0 && y >= 0 && (x as u32) < image.width() && (y as u32) < image.height() {
                image.put_pixel(x as u32, y as u32, rgb);
            }
        }
    }
}

fn basis_name(basis: CalibrationBasis) -> &'static str {
    match basis {
        CalibrationBasis::PitchLines => "pitch_lines",
        CalibrationBasis::CenterCircle => "center_circle",
        CalibrationBasis::GrassEdges => "grass_edges",
        CalibrationBasis::ManualLandmarks => "manual",
    }
}

/// Outline of the camera frame on the 105×68 diagram, so a midfield view is not
/// drawn as if the whole pitch were in shot.
fn draw_frame_footprint(
    image: &mut RgbImage,
    mapper: &PitchMapper,
    frame_index: u64,
    frame_width: u32,
    frame_height: u32,
    map: &impl Fn(f64, f64) -> (i32, i32),
) {
    let corners = [
        mapper.image_to_pitch_at(frame_index, 0.0, 0.0),
        mapper.image_to_pitch_at(frame_index, frame_width as f64, 0.0),
        mapper.image_to_pitch_at(frame_index, frame_width as f64, frame_height as f64),
        mapper.image_to_pitch_at(frame_index, 0.0, frame_height as f64),
    ];
    let on_diagram = |point: Point2D| {
        point.x.is_finite()
            && point.y.is_finite()
            && (-30.0..135.0).contains(&point.x)
            && (-30.0..100.0).contains(&point.y)
    };
    let color = Rgb([255, 214, 80]);
    for index in 0..4 {
        let a = corners[index];
        let b = corners[(index + 1) % 4];
        if !on_diagram(a) || !on_diagram(b) || (a.x - b.x).hypot(a.y - b.y) > 80.0 {
            continue;
        }
        let (x0, y0) = map(a.x, a.y);
        let (x1, y1) = map(b.x, b.y);
        let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
        for step in 0..=steps {
            let t = step as f64 / steps as f64;
            let x = (x0 as f64 + (x1 - x0) as f64 * t).round() as i32;
            let y = (y0 as f64 + (y1 - y0) as f64 * t).round() as i32;
            if x >= 0 && y >= 0 && (x as u32) < image.width() && (y as u32) < image.height() {
                image.put_pixel(x as u32, y as u32, color);
            }
        }
    }
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn usage() -> &'static str {
    "\
Run the full coach analysis without opening a window.

  football-coach-poc --analyze --video CLIP.mp4 --output report.json [--profile auto|football|coco] [--annotate DIR] [--max-frames N] [--no-trim]

This is the same path as Run Analysis: auto-trim of tactical wide shots, the pitch fit from load, tracking, possession, pressing, and the Events tab passes and shots. The JSON file is the Export JSON payload. --annotate writes a few frames with boxes and a top-down pitch. The window is not opened. By default the whole clip is decoded into a temporary frame cache; --max-frames stops after N frames."
}

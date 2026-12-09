// detection/sample_count.rs — headless detection counts for a short clip
//
// `football-coach-poc --count --video clip.mp4` prints how many ball, player,
// goalkeeper, and referee boxes the selected model finds. It does not open the GUI.

use super::config::{
    describe_detector, finalize_for_model, load_config_file, resolve_model_path, selection_warning,
    startup_detector_config, startup_search_dirs, ModelSearch, ProfilePreference,
};
use super::yolo::YoloDetector;
use crate::video_processor::decode_all_frames;
use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};

pub fn run(args: &[String]) -> Result<()> {
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", usage());
        return Ok(());
    }
    let video = flag(args, "--video").ok_or_else(|| anyhow!("{}", usage()))?;
    let frames: u64 = flag(args, "--frames")
        .unwrap_or_else(|| "40".to_string())
        .parse()
        .context("--frames must be a positive integer")?;
    if frames == 0 {
        return Err(anyhow!("--frames must be at least 1"));
    }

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

    let mut detector = YoloDetector::new(&model_path, &config)?;
    println!("model: {}", model_path.display());
    println!(
        "detector: {}",
        describe_detector(detector.config(), Some(&model_path))
    );
    println!("note: {}", detector.note());

    let (_info, frames) = decode_all_frames(Path::new(&video), Some(frames))?;
    let mut ball = 0usize;
    let mut player = 0usize;
    let mut goalkeeper = 0usize;
    let mut referee = 0usize;
    let mut other = 0usize;
    let mut frames_with_ball = 0usize;
    let mut frames_with_player = 0usize;

    for frame in &frames {
        let detections = detector.detect_frame(frame)?;
        let mut saw_ball = false;
        let mut saw_player = false;
        for detection in &detections.detections {
            match detection.class_name.as_str() {
                "Ball" => {
                    ball += 1;
                    saw_ball = true;
                }
                "Player" => {
                    player += 1;
                    saw_player = true;
                }
                "Goalkeeper" => goalkeeper += 1,
                "Referee" => referee += 1,
                _ => other += 1,
            }
        }
        if saw_ball {
            frames_with_ball += 1;
        }
        if saw_player {
            frames_with_player += 1;
        }
    }

    println!("frames: {}", frames.len());
    println!("ball_detections: {ball}");
    println!("player_detections: {player}");
    println!("goalkeeper_detections: {goalkeeper}");
    println!("referee_detections: {referee}");
    println!("other_detections: {other}");
    println!("frames_with_ball: {frames_with_ball}");
    println!("frames_with_player: {frames_with_player}");
    Ok(())
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == name)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn usage() -> &'static str {
    "\
Count detections on the first N frames of a clip (no window).

  football-coach-poc --count --video CLIP.mp4 [--frames 40] [--profile auto|football|coco] [--model FILE.onnx] [--config detector.json]

Auto uses models/football.onnx when that file exists, otherwise models/yolov8n.onnx.
Fetch the football weights with scripts/fetch_football_model.py. Those weights are AGPL-3.0; this app is MIT."
}

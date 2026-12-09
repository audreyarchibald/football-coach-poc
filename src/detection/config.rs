// detection/config.rs — where the ONNX file lives, and which class ids it uses

use super::{COCO_PERSON, COCO_SPORTS_BALL};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const DEFAULT_CONF_THRESHOLD: f32 = 0.35;
pub const DEFAULT_BALL_CONF_THRESHOLD: f32 = 0.15;
pub const DEFAULT_LOW_CONF_THRESHOLD: f32 = 0.10;
pub const DEFAULT_IOU_THRESHOLD: f32 = 0.45;
pub const DEFAULT_INPUT_SIZE: u32 = 640;

/// Internal id for a referee. Not a COCO class. Metrics treat only "Player" and the ball.
pub const CLASS_REFEREE: u32 = 100;

const DEFAULT_MODEL_NAMES: [&str; 2] = ["models/yolov8n.onnx", "yolov8n.onnx"];

fn default_input_size() -> u32 {
    DEFAULT_INPUT_SIZE
}
fn default_conf() -> f32 {
    DEFAULT_CONF_THRESHOLD
}
fn default_ball_conf() -> f32 {
    DEFAULT_BALL_CONF_THRESHOLD
}
fn default_iou() -> f32 {
    DEFAULT_IOU_THRESHOLD
}
fn default_player_ids() -> Vec<u32> {
    vec![COCO_PERSON]
}
fn default_ball_ids() -> Vec<u32> {
    vec![COCO_SPORTS_BALL]
}

/// Class ids coming out of the ONNX model, before they are renamed for the rest of the app.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ClassSpec {
    #[serde(default = "default_player_ids")]
    pub player: Vec<u32>,
    #[serde(default)]
    pub goalkeeper: Vec<u32>,
    #[serde(default)]
    pub referee: Vec<u32>,
    #[serde(default = "default_ball_ids")]
    pub ball: Vec<u32>,
}

impl Default for ClassSpec {
    fn default() -> Self {
        Self {
            player: default_player_ids(),
            goalkeeper: Vec::new(),
            referee: Vec::new(),
            ball: default_ball_ids(),
        }
    }
}

/// Role stored on a [`super::Detection`] so possession and pressing keep working.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CanonicalClass {
    Player,
    Referee,
    Ball,
}

impl CanonicalClass {
    pub fn id(self) -> u32 {
        match self {
            CanonicalClass::Player => COCO_PERSON,
            CanonicalClass::Referee => CLASS_REFEREE,
            CanonicalClass::Ball => COCO_SPORTS_BALL,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CanonicalClass::Player => "Player",
            CanonicalClass::Referee => "Referee",
            CanonicalClass::Ball => "Ball",
        }
    }
}

/// Map a raw model class id onto the roles the rest of the app already understands.
///
/// Goalkeepers become players so possession and pressing still count them.
/// Referees stay a separate role and are left out of those stats.
pub fn canonical_class(class_id: u32, classes: &ClassSpec) -> Option<CanonicalClass> {
    if classes.ball.contains(&class_id) {
        Some(CanonicalClass::Ball)
    } else if classes.referee.contains(&class_id) {
        Some(CanonicalClass::Referee)
    } else if classes.player.contains(&class_id) || classes.goalkeeper.contains(&class_id) {
        Some(CanonicalClass::Player)
    } else {
        None
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DetectorConfig {
    /// ONNX file. Relative paths are resolved against the config file's directory.
    #[serde(default)]
    pub model_path: Option<PathBuf>,
    #[serde(default = "default_input_size")]
    pub input_size: u32,
    #[serde(default = "default_conf")]
    pub conf_threshold: f32,
    #[serde(default = "default_ball_conf")]
    pub ball_conf_threshold: f32,
    #[serde(default = "default_iou")]
    pub iou_threshold: f32,
    #[serde(default)]
    pub classes: ClassSpec,
}

impl Default for DetectorConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            input_size: DEFAULT_INPUT_SIZE,
            conf_threshold: DEFAULT_CONF_THRESHOLD,
            ball_conf_threshold: DEFAULT_BALL_CONF_THRESHOLD,
            iou_threshold: DEFAULT_IOU_THRESHOLD,
            classes: ClassSpec::default(),
        }
    }
}

/// True when this score should be kept for the class the model reported.
pub fn score_kept(class_id: u32, score: f32, config: &DetectorConfig) -> bool {
    let Some(kind) = canonical_class(class_id, &config.classes) else {
        return false;
    };
    if !score.is_finite() {
        return false;
    }
    let threshold = match kind {
        CanonicalClass::Ball => config.ball_conf_threshold,
        CanonicalClass::Player | CanonicalClass::Referee => config.conf_threshold,
    };
    score >= threshold
}

/// Where to look for an ONNX file. `explicit`, when set, is the only candidate.
pub struct ModelSearch<'a> {
    pub explicit: Option<&'a Path>,
    pub explicit_base: Option<&'a Path>,
    pub search_dirs: &'a [PathBuf],
}

pub fn resolve_model_path(search: &ModelSearch<'_>) -> Option<PathBuf> {
    if let Some(explicit) = search.explicit {
        return resolve_explicit(explicit, search.explicit_base, search.search_dirs);
    }
    for dir in search.search_dirs {
        for name in DEFAULT_MODEL_NAMES {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn resolve_explicit(
    explicit: &Path,
    base: Option<&Path>,
    search_dirs: &[PathBuf],
) -> Option<PathBuf> {
    if explicit.is_absolute() {
        return explicit.is_file().then(|| explicit.to_path_buf());
    }
    if let Some(base) = base {
        let candidate = base.join(explicit);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    for dir in search_dirs {
        let candidate = dir.join(explicit);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    explicit.is_file().then(|| explicit.to_path_buf())
}

pub fn load_config_file(path: &Path) -> Result<DetectorConfig> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read detector config {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parse detector config {}", path.display()))
}

pub fn discover_config_file(explicit: Option<&Path>, search_dirs: &[PathBuf]) -> Option<PathBuf> {
    if let Some(path) = explicit {
        return path.is_file().then(|| path.to_path_buf());
    }
    for dir in search_dirs {
        let candidate = dir.join("detector.json");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

pub fn load_detector_config(explicit: Option<&Path>, search_dirs: &[PathBuf]) -> DetectorConfig {
    let Some(path) = discover_config_file(explicit, search_dirs) else {
        return DetectorConfig::default();
    };
    match load_config_file(&path) {
        Ok(config) => config,
        Err(err) => {
            log::warn!("Ignoring detector config {}: {err}", path.display());
            DetectorConfig::default()
        }
    }
}

pub fn startup_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.to_path_buf());
        }
    }
    dirs.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    if let Ok(cwd) = std::env::current_dir() {
        dirs.push(cwd);
    }
    dirs
}

/// Load `FOOTBALL_COACH_CONFIG`, or `detector.json` beside the exe / project.
/// Returns the config and the directory it was loaded from, when there was a file.
pub fn startup_detector_config() -> (DetectorConfig, Option<PathBuf>) {
    let dirs = startup_search_dirs();
    let explicit = std::env::var_os("FOOTBALL_COACH_CONFIG").map(PathBuf::from);
    if let Some(path) = explicit.as_ref() {
        if !path.is_file() {
            log::warn!(
                "FOOTBALL_COACH_CONFIG is not a file ({}), using defaults",
                path.display()
            );
        }
    }
    let config_path = discover_config_file(explicit.as_deref(), &dirs);
    let config = match &config_path {
        Some(path) => match load_config_file(path) {
            Ok(config) => config,
            Err(err) => {
                log::warn!("Ignoring detector config {}: {err}", path.display());
                DetectorConfig::default()
            }
        },
        None => DetectorConfig::default(),
    };
    let config_dir = config_path.and_then(|path| path.parent().map(Path::to_path_buf));
    (config, config_dir)
}

/// `FOOTBALL_COACH_MODEL`, then the config path, then `yolov8n.onnx` beside the exe or project.
pub fn startup_model_path(config: &DetectorConfig, config_dir: Option<&Path>) -> Option<PathBuf> {
    let dirs = startup_search_dirs();
    let env_model = std::env::var_os("FOOTBALL_COACH_MODEL").map(PathBuf::from);
    let from_env = env_model.is_some();
    let explicit = env_model.or_else(|| config.model_path.clone());
    let found = resolve_model_path(&ModelSearch {
        explicit: explicit.as_deref(),
        explicit_base: if from_env { None } else { config_dir },
        search_dirs: &dirs,
    });
    if found.is_none() {
        if let Some(path) = &explicit {
            log::warn!("Configured ONNX model was not found ({})", path.display());
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!("fc-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    #[test]
    fn football_model_classes_map_to_player_referee_and_ball() {
        let classes = ClassSpec {
            player: vec![0],
            goalkeeper: vec![1],
            referee: vec![2],
            ball: vec![3],
        };
        assert_eq!(canonical_class(0, &classes), Some(CanonicalClass::Player));
        assert_eq!(
            canonical_class(1, &classes),
            Some(CanonicalClass::Player),
            "a goalkeeper still counts as a player"
        );
        assert_eq!(canonical_class(2, &classes), Some(CanonicalClass::Referee));
        let ball = canonical_class(3, &classes).unwrap();
        assert_eq!(ball.id(), COCO_SPORTS_BALL);
        assert_eq!(ball.name(), "Ball");
        assert_eq!(canonical_class(32, &classes), None);
    }

    #[test]
    fn ball_score_uses_a_lower_threshold_than_players() {
        let config = DetectorConfig::default();
        assert!(!score_kept(COCO_PERSON, 0.20, &config));
        assert!(score_kept(COCO_SPORTS_BALL, 0.20, &config));
        assert!(score_kept(COCO_PERSON, 0.40, &config));
    }

    #[test]
    fn empty_detector_json_keeps_coco_defaults() {
        let config: DetectorConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(config.classes.player, vec![COCO_PERSON]);
        assert_eq!(config.classes.ball, vec![COCO_SPORTS_BALL]);
        assert!((config.conf_threshold - DEFAULT_CONF_THRESHOLD).abs() < 1e-6);
        assert!((config.ball_conf_threshold - DEFAULT_BALL_CONF_THRESHOLD).abs() < 1e-6);
    }

    #[test]
    fn resolve_model_path_prefers_an_explicit_file_then_a_bundled_name() {
        let root = scratch("model-search");
        std::fs::create_dir_all(root.join("models")).unwrap();
        let nested = root.join("models").join("yolov8n.onnx");
        std::fs::write(&nested, b"x").unwrap();
        std::fs::write(root.join("yolov8n.onnx"), b"x").unwrap();

        let found = resolve_model_path(&ModelSearch {
            explicit: None,
            explicit_base: None,
            search_dirs: std::slice::from_ref(&root),
        });
        assert_eq!(found, Some(nested));

        let custom = root.join("weights").join("football.onnx");
        std::fs::create_dir_all(custom.parent().unwrap()).unwrap();
        std::fs::write(&custom, b"x").unwrap();
        let found = resolve_model_path(&ModelSearch {
            explicit: Some(Path::new("weights/football.onnx")),
            explicit_base: Some(&root),
            search_dirs: std::slice::from_ref(&root),
        });
        assert_eq!(found, Some(custom));

        let missing = resolve_model_path(&ModelSearch {
            explicit: Some(Path::new("missing.onnx")),
            explicit_base: Some(&root),
            search_dirs: std::slice::from_ref(&root),
        });
        assert_eq!(missing, None);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn detector_json_selects_a_custom_model_and_classes() {
        let root = scratch("config");
        let json = r#"{
            "model_path": "football.onnx",
            "ball_conf_threshold": 0.12,
            "classes": {"player": [0], "goalkeeper": [1], "referee": [2], "ball": [3]}
        }"#;
        std::fs::write(root.join("detector.json"), json).unwrap();
        std::fs::write(root.join("football.onnx"), b"x").unwrap();

        let config = load_config_file(&root.join("detector.json")).unwrap();
        assert!((config.ball_conf_threshold - 0.12).abs() < 1e-6);
        assert!((config.conf_threshold - DEFAULT_CONF_THRESHOLD).abs() < 1e-6);
        assert_eq!(
            canonical_class(1, &config.classes),
            Some(CanonicalClass::Player)
        );
        assert_eq!(
            canonical_class(2, &config.classes),
            Some(CanonicalClass::Referee)
        );
        let found = resolve_model_path(&ModelSearch {
            explicit: config.model_path.as_deref(),
            explicit_base: Some(&root),
            search_dirs: std::slice::from_ref(&root),
        });
        assert_eq!(found, Some(root.join("football.onnx")));
        let _ = std::fs::remove_dir_all(&root);
    }
}

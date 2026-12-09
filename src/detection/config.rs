// detection/config.rs — model path, input size, thresholds, and class-to-role mapping

use super::{COCO_PERSON, COCO_SPORTS_BALL};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const DEFAULT_CONF_THRESHOLD: f32 = 0.35;
pub const DEFAULT_BALL_CONF_THRESHOLD: f32 = 0.15;
pub const DEFAULT_LOW_CONF_THRESHOLD: f32 = 0.10;
pub const DEFAULT_IOU_THRESHOLD: f32 = 0.45;
pub const DEFAULT_INPUT_SIZE: u32 = 640;

/// Football checkpoints are often run larger than COCO's 640 so the ball is more than a few pixels.
/// A fixed ONNX graph still uses the size baked into the file. This value is the fallback when the
/// graph is dynamic and the file does not record `imgsz`.
pub const FOOTBALL_INPUT_SIZE: u32 = 1280;
pub const FOOTBALL_CONF_THRESHOLD: f32 = 0.25;
pub const FOOTBALL_BALL_CONF_THRESHOLD: f32 = 0.10;

/// Internal id for a referee. Not a COCO class. Metrics treat only "Player" and the ball as in-play.
pub const CLASS_REFEREE: u32 = 100;
/// Internal id for a goalkeeper labelled by the detector. Jersey colour is the fallback when the
/// model has no goalkeeper class.
pub const CLASS_GOALKEEPER: u32 = 101;

const FOOTBALL_MODEL_NAMES: &[&str] = &["models/football.onnx", "football.onnx"];
const COCO_MODEL_NAMES: &[&str] = &["models/yolov8n.onnx", "yolov8n.onnx"];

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

/// Which weights to look for when no model path is pinned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProfilePreference {
    /// `models/football.onnx` when it exists, otherwise the bundled COCO model.
    Auto,
    /// Football weights, then the COCO file if those weights are not on disk.
    Football,
    /// The generic COCO model only.
    Coco,
}

impl Default for ProfilePreference {
    fn default() -> Self {
        Self::Auto
    }
}

impl ProfilePreference {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "football" | "soccer" => Some(Self::Football),
            "coco" | "yolov8n" => Some(Self::Coco),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (football if present)",
            Self::Football => "Football",
            Self::Coco => "COCO",
        }
    }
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
    Goalkeeper,
    Referee,
    Ball,
}

impl CanonicalClass {
    pub fn id(self) -> u32 {
        match self {
            CanonicalClass::Player => COCO_PERSON,
            CanonicalClass::Goalkeeper => CLASS_GOALKEEPER,
            CanonicalClass::Referee => CLASS_REFEREE,
            CanonicalClass::Ball => COCO_SPORTS_BALL,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CanonicalClass::Player => "Player",
            CanonicalClass::Goalkeeper => "Goalkeeper",
            CanonicalClass::Referee => "Referee",
            CanonicalClass::Ball => "Ball",
        }
    }
}

/// Whether the loaded file is the football class set or generic COCO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Football,
    Coco,
}

/// Roboflow `football-players-detection` order used by the recommended checkpoint:
/// 0 ball, 1 goalkeeper, 2 player, 3 referee. ONNX `names` metadata replaces this when present.
pub fn football_class_spec() -> ClassSpec {
    ClassSpec {
        player: vec![2],
        goalkeeper: vec![1],
        referee: vec![3],
        ball: vec![0],
    }
}

/// Map a raw model class id onto the roles the rest of the app already understands.
///
/// A detector goalkeeper stays a goalkeeper, so possession and pressing leave them out.
/// A COCO model has no goalkeeper id; jersey colour still makes that call.
/// Referees stay a separate role either way.
pub fn canonical_class(class_id: u32, classes: &ClassSpec) -> Option<CanonicalClass> {
    if classes.ball.contains(&class_id) {
        Some(CanonicalClass::Ball)
    } else if classes.referee.contains(&class_id) {
        Some(CanonicalClass::Referee)
    } else if classes.goalkeeper.contains(&class_id) {
        Some(CanonicalClass::Goalkeeper)
    } else if classes.player.contains(&class_id) {
        Some(CanonicalClass::Player)
    } else {
        None
    }
}

pub fn class_threshold(kind: CanonicalClass, config: &DetectorConfig) -> f32 {
    match kind {
        CanonicalClass::Ball => config.ball_conf_threshold,
        CanonicalClass::Player | CanonicalClass::Goalkeeper | CanonicalClass::Referee => {
            config.conf_threshold
        }
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct DetectorConfig {
    /// ONNX file. Relative paths are resolved against the config file's directory.
    #[serde(default)]
    pub model_path: Option<PathBuf>,
    #[serde(default = "default_input_size")]
    pub input_size: u32,
    /// Set when `input_size` was written in JSON or chosen in the UI.
    #[serde(skip)]
    pub input_size_explicit: bool,
    /// Set when the loaded graph has a fixed square input and that size won.
    #[serde(skip)]
    pub input_from_graph: bool,
    #[serde(default = "default_conf")]
    pub conf_threshold: f32,
    #[serde(skip)]
    pub conf_explicit: bool,
    #[serde(default = "default_ball_conf")]
    pub ball_conf_threshold: f32,
    #[serde(skip)]
    pub ball_conf_explicit: bool,
    #[serde(default = "default_iou")]
    pub iou_threshold: f32,
    #[serde(default)]
    pub classes: ClassSpec,
    /// Set when JSON included a `classes` object. Metadata does not replace those ids.
    #[serde(skip)]
    pub classes_explicit: bool,
    #[serde(default)]
    pub profile: ProfilePreference,
}

impl Default for DetectorConfig {
    fn default() -> Self {
        Self {
            model_path: None,
            input_size: DEFAULT_INPUT_SIZE,
            input_size_explicit: false,
            input_from_graph: false,
            conf_threshold: DEFAULT_CONF_THRESHOLD,
            conf_explicit: false,
            ball_conf_threshold: DEFAULT_BALL_CONF_THRESHOLD,
            ball_conf_explicit: false,
            iou_threshold: DEFAULT_IOU_THRESHOLD,
            classes: ClassSpec::default(),
            classes_explicit: false,
            profile: ProfilePreference::Auto,
        }
    }
}

#[derive(Debug, Deserialize)]
struct DetectorConfigFile {
    #[serde(default)]
    model_path: Option<PathBuf>,
    #[serde(default)]
    input_size: Option<u32>,
    #[serde(default)]
    conf_threshold: Option<f32>,
    #[serde(default)]
    ball_conf_threshold: Option<f32>,
    #[serde(default)]
    iou_threshold: Option<f32>,
    #[serde(default)]
    classes: Option<ClassSpec>,
    #[serde(default)]
    profile: Option<ProfilePreference>,
}

impl<'de> Deserialize<'de> for DetectorConfig {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let raw = DetectorConfigFile::deserialize(deserializer)?;
        Ok(Self::from_file(raw))
    }
}

impl DetectorConfig {
    fn from_file(raw: DetectorConfigFile) -> Self {
        let mut config = Self::default();
        config.model_path = raw.model_path;
        if let Some(size) = raw.input_size.filter(|size| *size > 0) {
            config.input_size = size;
            config.input_size_explicit = true;
        }
        if let Some(conf) = raw.conf_threshold {
            config.conf_threshold = conf;
            config.conf_explicit = true;
        }
        if let Some(ball) = raw.ball_conf_threshold {
            config.ball_conf_threshold = ball;
            config.ball_conf_explicit = true;
        }
        if let Some(iou) = raw.iou_threshold {
            config.iou_threshold = iou;
        }
        if let Some(classes) = raw.classes {
            config.classes = classes;
            config.classes_explicit = true;
        }
        if let Some(profile) = raw.profile {
            config.profile = profile;
        }
        config
    }
}

/// True when this score should be kept for the class the model reported.
pub fn score_kept(class_id: u32, score: f32, config: &DetectorConfig) -> bool {
    let Some(kind) = canonical_class(class_id, &config.classes) else {
        return false;
    };
    score.is_finite() && score >= class_threshold(kind, config)
}

/// Facts read from an ONNX session. Strings are the Ultralytics metadata values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelFacts {
    pub names: Option<String>,
    pub imgsz: Option<String>,
    pub input_dims: Option<Vec<i64>>,
}

/// Apply filename and profile defaults before the ONNX file is opened.
pub fn finalize_for_model(mut config: DetectorConfig, model_path: Option<&Path>) -> DetectorConfig {
    let kind = kind_for_path(config.profile, model_path);
    if !config.classes_explicit {
        config.classes = match kind {
            ModelKind::Football => football_class_spec(),
            ModelKind::Coco => ClassSpec::default(),
        };
    }
    apply_kind_defaults(&mut config, kind);
    config
}

pub fn kind_for_path(profile: ProfilePreference, model_path: Option<&Path>) -> ModelKind {
    if let Some(kind) = filename_kind(model_path) {
        return kind;
    }
    match profile {
        ProfilePreference::Football => ModelKind::Football,
        ProfilePreference::Coco | ProfilePreference::Auto => ModelKind::Coco,
    }
}

fn filename_kind(model_path: Option<&Path>) -> Option<ModelKind> {
    let name = model_path?.file_name()?.to_str()?.to_ascii_lowercase();
    if name.contains("football") || name.contains("soccer") {
        Some(ModelKind::Football)
    } else if name.contains("coco") || name.contains("yolo") {
        Some(ModelKind::Coco)
    } else {
        None
    }
}

fn apply_kind_defaults(config: &mut DetectorConfig, kind: ModelKind) {
    if !config.conf_explicit {
        config.conf_threshold = match kind {
            ModelKind::Football => FOOTBALL_CONF_THRESHOLD,
            ModelKind::Coco => DEFAULT_CONF_THRESHOLD,
        };
    }
    if !config.ball_conf_explicit {
        config.ball_conf_threshold = match kind {
            ModelKind::Football => FOOTBALL_BALL_CONF_THRESHOLD,
            ModelKind::Coco => DEFAULT_BALL_CONF_THRESHOLD,
        };
    }
}

/// Fold ONNX names, `imgsz`, and the input tensor into the config.
///
/// Explicit JSON classes and thresholds stay. A fixed square input wins over a requested size,
/// because a static graph cannot run at another resolution.
pub fn apply_model_facts(config: &mut DetectorConfig, facts: &ModelFacts) -> String {
    let mut notes = Vec::new();
    if let Some(names) = facts.names.as_deref() {
        if let Some(labels) = parse_class_names(names) {
            if let Some((spec, kind)) = class_spec_from_labels(&labels) {
                if config.classes_explicit {
                    notes.push("class ids kept from detector config".to_string());
                } else {
                    config.classes = spec;
                    apply_kind_defaults(config, kind);
                    notes.push(match kind {
                        ModelKind::Football => "football labels from ONNX metadata".to_string(),
                        ModelKind::Coco => {
                            "COCO labels from ONNX metadata (person, sports ball)".to_string()
                        }
                    });
                }
            }
        }
    }

    if let Some(size) = square_input_from_dims(facts.input_dims.as_deref()) {
        if config.input_size_explicit && config.input_size != size {
            notes.push(format!(
                "graph input is {size}, so requested {} is not used; re-export with imgsz={size} or dynamic=True to change it",
                config.input_size
            ));
        }
        config.input_size = size;
        config.input_from_graph = true;
        notes.push(format!("input {size} from the model graph"));
    } else if !config.input_size_explicit {
        if let Some(size) = facts.imgsz.as_deref().and_then(parse_imgsz) {
            config.input_size = size;
            notes.push(format!("input {size} from ONNX imgsz metadata"));
        } else if matches!(kind_of_classes(&config.classes), ModelKind::Football)
            && config.input_size == DEFAULT_INPUT_SIZE
        {
            config.input_size = FOOTBALL_INPUT_SIZE;
            notes.push(format!(
                "input {FOOTBALL_INPUT_SIZE} because the football graph does not fix a size"
            ));
        }
    }

    if notes.is_empty() {
        "no ONNX class metadata; using the selected profile".to_string()
    } else {
        notes.join("; ")
    }
}

pub fn kind_of_classes(classes: &ClassSpec) -> ModelKind {
    if !classes.goalkeeper.is_empty() || !classes.referee.is_empty() {
        ModelKind::Football
    } else {
        ModelKind::Coco
    }
}

pub fn describe_detector(config: &DetectorConfig, model_path: Option<&Path>) -> String {
    let file = model_path
        .and_then(|path| path.file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "no model file".to_string());
    let kind = match kind_of_classes(&config.classes) {
        ModelKind::Football => "football",
        ModelKind::Coco => "COCO",
    };
    let input = if config.input_from_graph {
        format!("{} from the model graph", config.input_size)
    } else if config.input_size_explicit {
        format!("{} requested", config.input_size)
    } else {
        format!("{} until the model graph is read", config.input_size)
    };
    format!(
        "{file} · {kind} classes (player {:?}, goalkeeper {:?}, referee {:?}, ball {:?}) · input {input} · players {:.2} · ball {:.2}",
        config.classes.player,
        config.classes.goalkeeper,
        config.classes.referee,
        config.classes.ball,
        config.conf_threshold,
        config.ball_conf_threshold
    )
}

pub fn selection_warning(
    profile: ProfilePreference,
    model_path: Option<&Path>,
) -> Option<&'static str> {
    if model_path.is_none() {
        return Some("No ONNX file found. The bundled COCO model is models/yolov8n.onnx. Football weights come from scripts/fetch_football_model.py.");
    }
    if matches!(
        profile,
        ProfilePreference::Auto | ProfilePreference::Football
    ) && filename_kind(model_path) == Some(ModelKind::Coco)
    {
        Some("Using the COCO model. Place a football ONNX file at models/football.onnx (scripts/fetch_football_model.py) to make that the default.")
    } else {
        None
    }
}

pub fn parse_class_names(raw: &str) -> Option<Vec<(u32, String)>> {
    let trimmed = raw.trim();
    if let Some(labels) = names_from_json_text(trimmed) {
        return Some(labels);
    }
    let quoted = trimmed.replace('\'', "\"");
    if let Some(labels) = names_from_json_text(&quoted) {
        return Some(labels);
    }
    names_from_json_text(&quote_bare_keys(&quoted))
}

fn names_from_json_text(text: &str) -> Option<Vec<(u32, String)>> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    match value {
        serde_json::Value::Array(items) => {
            let mut labels = Vec::with_capacity(items.len());
            for (index, item) in items.into_iter().enumerate() {
                labels.push((index as u32, item.as_str()?.to_string()));
            }
            Some(labels)
        }
        serde_json::Value::Object(map) => {
            let mut labels = Vec::with_capacity(map.len());
            for (key, value) in map {
                let id = key.parse().ok()?;
                labels.push((id, value.as_str()?.to_string()));
            }
            labels.sort_by_key(|(id, _)| *id);
            Some(labels)
        }
        _ => None,
    }
}

fn quote_bare_keys(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len() + 8);
    let mut index = 0;
    while index < chars.len() {
        let ch = chars[index];
        if ch == '{' || ch == ',' {
            out.push(ch);
            index += 1;
            while index < chars.len() && chars[index].is_whitespace() {
                out.push(chars[index]);
                index += 1;
            }
            let start = index;
            while index < chars.len() && chars[index].is_ascii_digit() {
                index += 1;
            }
            if start < index && index < chars.len() && chars[index] == ':' {
                out.push('"');
                for digit in &chars[start..index] {
                    out.push(*digit);
                }
                out.push('"');
            } else {
                for kept in &chars[start..index] {
                    out.push(*kept);
                }
            }
            continue;
        }
        out.push(ch);
        index += 1;
    }
    out
}

pub fn class_spec_from_labels(labels: &[(u32, String)]) -> Option<(ClassSpec, ModelKind)> {
    let mut spec = ClassSpec {
        player: Vec::new(),
        goalkeeper: Vec::new(),
        referee: Vec::new(),
        ball: Vec::new(),
    };
    let mut saw_football = false;
    let mut saw_known = false;
    for (id, name) in labels {
        let Some((role, kind)) = label_role(name) else {
            continue;
        };
        saw_known = true;
        if kind == ModelKind::Football {
            saw_football = true;
        }
        match role {
            CanonicalClass::Player => spec.player.push(*id),
            CanonicalClass::Goalkeeper => spec.goalkeeper.push(*id),
            CanonicalClass::Referee => spec.referee.push(*id),
            CanonicalClass::Ball => spec.ball.push(*id),
        }
    }
    if !saw_known || (spec.player.is_empty() && spec.ball.is_empty()) {
        return None;
    }
    let kind = if saw_football {
        ModelKind::Football
    } else {
        ModelKind::Coco
    };
    Some((spec, kind))
}

fn label_role(name: &str) -> Option<(CanonicalClass, ModelKind)> {
    let normalized = name
        .trim()
        .to_ascii_lowercase()
        .replace('_', " ")
        .replace('-', " ");
    let normalized = normalized.split_whitespace().collect::<Vec<_>>().join(" ");
    match normalized.as_str() {
        "person" => Some((CanonicalClass::Player, ModelKind::Coco)),
        "sports ball" => Some((CanonicalClass::Ball, ModelKind::Coco)),
        "player" | "football player" | "soccer player" => {
            Some((CanonicalClass::Player, ModelKind::Football))
        }
        "goalkeeper" | "goal keeper" | "goalie" | "keeper" => {
            Some((CanonicalClass::Goalkeeper, ModelKind::Football))
        }
        "referee" | "ref" | "official" => Some((CanonicalClass::Referee, ModelKind::Football)),
        "ball" | "football" | "soccer ball" => Some((CanonicalClass::Ball, ModelKind::Football)),
        _ => None,
    }
}

pub fn parse_imgsz(raw: &str) -> Option<u32> {
    let mut numbers = Vec::new();
    let mut current = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_digit() {
            current.push(ch);
        } else if !current.is_empty() {
            if let Ok(value) = current.parse::<u32>() {
                numbers.push(value);
            }
            current.clear();
        }
    }
    if !current.is_empty() {
        if let Ok(value) = current.parse::<u32>() {
            numbers.push(value);
        }
    }
    match numbers.as_slice() {
        [size] if *size > 0 => Some(*size),
        [height, width] if *height > 0 && height == width => Some(*height),
        _ => None,
    }
}

pub fn square_input_from_dims(dims: Option<&[i64]>) -> Option<u32> {
    let dims = dims?;
    if dims.len() != 4 {
        return None;
    }
    let (height, width) = if dims[1] == 3 {
        (dims[2], dims[3])
    } else if dims[3] == 3 {
        (dims[1], dims[2])
    } else {
        return None;
    };
    if height > 0 && height == width {
        u32::try_from(height).ok()
    } else {
        None
    }
}

pub fn apply_profile_override(config: &mut DetectorConfig, text: Option<&str>) -> bool {
    let Some(text) = text.map(str::trim).filter(|text| !text.is_empty()) else {
        return false;
    };
    match ProfilePreference::parse(text) {
        Some(profile) => {
            config.profile = profile;
            true
        }
        None => false,
    }
}

/// Where to look for an ONNX file. `explicit`, when set, is the only candidate.
pub struct ModelSearch<'a> {
    pub explicit: Option<&'a Path>,
    pub explicit_base: Option<&'a Path>,
    pub search_dirs: &'a [PathBuf],
    pub profile: ProfilePreference,
}

pub fn resolve_model_path(search: &ModelSearch<'_>) -> Option<PathBuf> {
    if let Some(explicit) = search.explicit {
        return resolve_explicit(explicit, search.explicit_base, search.search_dirs);
    }
    for dir in search.search_dirs {
        for name in search_names(search.profile) {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn search_names(profile: ProfilePreference) -> Vec<&'static str> {
    match profile {
        ProfilePreference::Coco => COCO_MODEL_NAMES.to_vec(),
        ProfilePreference::Auto | ProfilePreference::Football => {
            let mut names = FOOTBALL_MODEL_NAMES.to_vec();
            names.extend_from_slice(COCO_MODEL_NAMES);
            names
        }
    }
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
    let mut config = match &config_path {
        Some(path) => match load_config_file(path) {
            Ok(config) => config,
            Err(err) => {
                log::warn!("Ignoring detector config {}: {err}", path.display());
                DetectorConfig::default()
            }
        },
        None => DetectorConfig::default(),
    };
    let override_text = std::env::var("FOOTBALL_COACH_PROFILE").ok();
    if !apply_profile_override(&mut config, override_text.as_deref()) && override_text.is_some() {
        log::warn!(
            "Ignoring FOOTBALL_COACH_PROFILE={}; use auto, football, or coco",
            override_text.unwrap_or_default()
        );
    }
    let config_dir = config_path.and_then(|path| path.parent().map(Path::to_path_buf));
    (config, config_dir)
}

/// `FOOTBALL_COACH_MODEL`, then the config path, then football.onnx, then yolov8n.onnx.
pub fn startup_model_path(config: &DetectorConfig, config_dir: Option<&Path>) -> Option<PathBuf> {
    let dirs = startup_search_dirs();
    let env_model = std::env::var_os("FOOTBALL_COACH_MODEL").map(PathBuf::from);
    let from_env = env_model.is_some();
    let explicit = env_model.or_else(|| config.model_path.clone());
    let found = resolve_model_path(&ModelSearch {
        explicit: explicit.as_deref(),
        explicit_base: if from_env { None } else { config_dir },
        search_dirs: &dirs,
        profile: config.profile,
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

    fn search<'a>(root: &'a PathBuf, profile: ProfilePreference) -> ModelSearch<'a> {
        ModelSearch {
            explicit: None,
            explicit_base: None,
            search_dirs: std::slice::from_ref(root),
            profile,
        }
    }

    #[test]
    fn football_model_classes_map_goalkeeper_separately_from_players() {
        let classes = football_class_spec();
        assert_eq!(canonical_class(2, &classes), Some(CanonicalClass::Player));
        let keeper = canonical_class(1, &classes).unwrap();
        assert_eq!(keeper, CanonicalClass::Goalkeeper);
        assert_eq!(keeper.id(), CLASS_GOALKEEPER);
        assert_eq!(keeper.name(), "Goalkeeper");
        assert_eq!(canonical_class(3, &classes), Some(CanonicalClass::Referee));
        let ball = canonical_class(0, &classes).unwrap();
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
    fn football_thresholds_keep_a_low_ball_score_and_drop_a_weak_player() {
        let config =
            finalize_for_model(DetectorConfig::default(), Some(Path::new("football.onnx")));
        assert!(score_kept(0, 0.12, &config), "ball id 0");
        assert!(!score_kept(2, 0.12, &config), "player id 2");
        assert!(score_kept(1, 0.30, &config), "goalkeeper id 1");
        assert!(!score_kept(9, 0.99, &config));
    }

    #[test]
    fn empty_detector_json_keeps_coco_defaults() {
        let config: DetectorConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(config.classes.player, vec![COCO_PERSON]);
        assert_eq!(config.classes.ball, vec![COCO_SPORTS_BALL]);
        assert!(!config.classes_explicit);
        assert_eq!(config.profile, ProfilePreference::Auto);
        assert!((config.conf_threshold - DEFAULT_CONF_THRESHOLD).abs() < 1e-6);
        assert!((config.ball_conf_threshold - DEFAULT_BALL_CONF_THRESHOLD).abs() < 1e-6);
    }

    #[test]
    fn explicit_json_fields_are_marked_so_metadata_cannot_replace_them() {
        let config: DetectorConfig = serde_json::from_str(
            r#"{"input_size": 1280, "conf_threshold": 0.4, "profile": "football"}"#,
        )
        .unwrap();
        assert!(config.input_size_explicit);
        assert_eq!(config.input_size, 1280);
        assert!(config.conf_explicit);
        assert!(!config.classes_explicit);
        assert_eq!(config.profile, ProfilePreference::Football);
    }

    #[test]
    fn resolve_model_path_prefers_football_then_an_explicit_file() {
        let root = scratch("model-search");
        std::fs::create_dir_all(root.join("models")).unwrap();
        let coco = root.join("models").join("yolov8n.onnx");
        let football = root.join("models").join("football.onnx");
        std::fs::write(&coco, b"x").unwrap();
        std::fs::write(root.join("yolov8n.onnx"), b"x").unwrap();

        let found = resolve_model_path(&search(&root, ProfilePreference::Auto));
        assert_eq!(found.as_ref(), Some(&coco));

        std::fs::write(&football, b"x").unwrap();
        let found = resolve_model_path(&search(&root, ProfilePreference::Auto));
        assert_eq!(found.as_ref(), Some(&football));
        let coco_only = resolve_model_path(&search(&root, ProfilePreference::Coco));
        assert_eq!(coco_only.as_ref(), Some(&coco));

        let custom = root.join("weights").join("football.onnx");
        std::fs::create_dir_all(custom.parent().unwrap()).unwrap();
        std::fs::write(&custom, b"x").unwrap();
        let found = resolve_model_path(&ModelSearch {
            explicit: Some(Path::new("weights/football.onnx")),
            explicit_base: Some(&root),
            search_dirs: std::slice::from_ref(&root),
            profile: ProfilePreference::Coco,
        });
        assert_eq!(found, Some(custom));

        let missing = resolve_model_path(&ModelSearch {
            explicit: Some(Path::new("missing.onnx")),
            explicit_base: Some(&root),
            search_dirs: std::slice::from_ref(&root),
            profile: ProfilePreference::Auto,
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
            "classes": {"player": [2], "goalkeeper": [1], "referee": [3], "ball": [0]}
        }"#;
        std::fs::write(root.join("detector.json"), json).unwrap();
        std::fs::write(root.join("football.onnx"), b"x").unwrap();

        let config = load_config_file(&root.join("detector.json")).unwrap();
        assert!(config.classes_explicit);
        assert!((config.ball_conf_threshold - 0.12).abs() < 1e-6);
        assert!((config.conf_threshold - DEFAULT_CONF_THRESHOLD).abs() < 1e-6);
        assert_eq!(
            canonical_class(1, &config.classes),
            Some(CanonicalClass::Goalkeeper)
        );
        assert_eq!(
            canonical_class(3, &config.classes),
            Some(CanonicalClass::Referee)
        );
        let found = resolve_model_path(&ModelSearch {
            explicit: config.model_path.as_deref(),
            explicit_base: Some(&root),
            search_dirs: std::slice::from_ref(&root),
            profile: config.profile,
        });
        assert_eq!(found, Some(root.join("football.onnx")));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn ultralytics_names_map_football_and_coco_labels() {
        let football =
            parse_class_names("{0: 'ball', 1: 'goalkeeper', 2: 'player', 3: 'referee'}").unwrap();
        let (spec, kind) = class_spec_from_labels(&football).unwrap();
        assert_eq!(kind, ModelKind::Football);
        assert_eq!(spec, football_class_spec());

        let as_list = parse_class_names("['ball', 'goalkeeper', 'player', 'referee']").unwrap();
        assert_eq!(
            class_spec_from_labels(&as_list).unwrap().0,
            football_class_spec()
        );

        let coco =
            parse_class_names(r#"{"0": "person", "32": "sports ball", "2": "car"}"#).unwrap();
        let (spec, kind) = class_spec_from_labels(&coco).unwrap();
        assert_eq!(kind, ModelKind::Coco);
        assert_eq!(spec.player, vec![0]);
        assert_eq!(spec.ball, vec![32]);
        assert!(spec.goalkeeper.is_empty());
        assert!(
            canonical_class(2, &spec).is_none(),
            "car is not a football role"
        );
    }

    #[test]
    fn metadata_replaces_a_guess_but_not_explicit_classes_or_thresholds() {
        let mut config =
            finalize_for_model(DetectorConfig::default(), Some(Path::new("best.onnx")));
        assert_eq!(config.classes.player, vec![COCO_PERSON]);
        let note = apply_model_facts(
            &mut config,
            &ModelFacts {
                names: Some("{0: 'ball', 1: 'goalkeeper', 2: 'player', 3: 'referee'}".into()),
                imgsz: Some("[800, 800]".into()),
                input_dims: Some(vec![1, 3, 800, 800]),
            },
        );
        assert_eq!(config.classes, football_class_spec());
        assert_eq!(config.input_size, 800);
        assert!(config.input_from_graph);
        assert!((config.conf_threshold - FOOTBALL_CONF_THRESHOLD).abs() < 1e-6);
        assert!((config.ball_conf_threshold - FOOTBALL_BALL_CONF_THRESHOLD).abs() < 1e-6);
        assert!(note.contains("football labels"));
        assert!(note.contains("input 800"));

        let mut pinned = DetectorConfig::default();
        pinned.classes_explicit = true;
        pinned.conf_explicit = true;
        pinned.conf_threshold = 0.5;
        pinned.input_size = 1280;
        pinned.input_size_explicit = true;
        let note = apply_model_facts(
            &mut pinned,
            &ModelFacts {
                names: Some("{0: 'ball', 1: 'goalkeeper', 2: 'player', 3: 'referee'}".into()),
                imgsz: None,
                input_dims: Some(vec![1, 3, 800, 800]),
            },
        );
        assert_eq!(pinned.classes.player, vec![COCO_PERSON]);
        assert!((pinned.conf_threshold - 0.5).abs() < 1e-6);
        assert_eq!(pinned.input_size, 800, "a static graph cannot run at 1280");
        assert!(note.contains("requested 1280"));
    }

    #[test]
    fn dynamic_football_graph_uses_imgsz_then_1280() {
        let mut config = DetectorConfig {
            profile: ProfilePreference::Football,
            ..DetectorConfig::default()
        };
        config = finalize_for_model(config, None);
        assert!((config.ball_conf_threshold - FOOTBALL_BALL_CONF_THRESHOLD).abs() < 1e-6);
        let note = apply_model_facts(
            &mut config,
            &ModelFacts {
                names: None,
                imgsz: Some("1280".into()),
                input_dims: Some(vec![1, 3, -1, -1]),
            },
        );
        assert_eq!(config.input_size, 1280);
        assert!(!config.input_from_graph);
        assert!(note.contains("imgsz"));

        let mut bare = finalize_for_model(
            DetectorConfig {
                profile: ProfilePreference::Football,
                ..DetectorConfig::default()
            },
            None,
        );
        bare.classes = football_class_spec();
        apply_model_facts(
            &mut bare,
            &ModelFacts {
                names: None,
                imgsz: None,
                input_dims: Some(vec![-1, 3, -1, -1]),
            },
        );
        assert_eq!(bare.input_size, FOOTBALL_INPUT_SIZE);
    }

    #[test]
    fn coco_filename_is_not_given_football_class_ids() {
        let mut config = DetectorConfig {
            profile: ProfilePreference::Football,
            ..DetectorConfig::default()
        };
        config = finalize_for_model(config, Some(Path::new("models/yolov8n.onnx")));
        assert_eq!(config.classes, ClassSpec::default());
        assert!((config.conf_threshold - DEFAULT_CONF_THRESHOLD).abs() < 1e-6);
        assert!(
            selection_warning(ProfilePreference::Football, Some(Path::new("yolov8n.onnx")))
                .is_some()
        );
    }

    #[test]
    fn profile_override_accepts_the_cli_names() {
        let mut config = DetectorConfig::default();
        assert!(apply_profile_override(&mut config, Some("football")));
        assert_eq!(config.profile, ProfilePreference::Football);
        assert!(!apply_profile_override(&mut config, Some("nope")));
        assert_eq!(config.profile, ProfilePreference::Football);
    }
}

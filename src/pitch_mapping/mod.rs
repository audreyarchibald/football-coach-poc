// pitch_mapping/mod.rs — Homography for 2D pitch projection

use anyhow::Result;
use log::info;
use nalgebra::{Matrix3, Vector3};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Standard football pitch dimensions in meters (FIFA)
pub const PITCH_LENGTH: f64 = 105.0;
pub const PITCH_WIDTH: f64 = 68.0;
pub const CENTER_CIRCLE_RADIUS: f64 = 9.15;
pub const PENALTY_AREA_DEPTH: f64 = 16.5;
pub const PENALTY_AREA_WIDTH: f64 = 40.32;
pub const PENALTY_SPOT_DISTANCE: f64 = 11.0;

/// A point in 2D space
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f64,
    pub y: f64,
}

/// How the current pitch mapping was created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CalibrationMode {
    Manual,
    Automatic,
}

/// What evidence produced the current calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CalibrationBasis {
    #[default]
    ManualLandmarks,
    /// White pitch lines matched to the metre model, including a penalty area or goal line.
    PitchLines,
    /// Halfway line, both touchlines, and the centre circle. The 9.15 m radius
    /// supplies the scale when the penalty areas are off screen.
    CenterCircle,
    /// Visible grass edges, used when line evidence is too weak to measure metres.
    GrassEdges,
}

impl CalibrationBasis {
    /// Grass edges are the visible outline, not the 105×68 pitch. Metres, thirds,
    /// and speeds from that mapping are a rough picture, not a measurement.
    pub fn measurements_are_approximate(self) -> bool {
        matches!(self, CalibrationBasis::GrassEdges)
    }
}

/// A distance or speed for the UI, the Events tab, and the text report.
///
/// Approximate values are rounded and marked so they do not look measured.
pub fn format_measure(value: f64, places: usize, approximate: bool) -> String {
    if !value.is_finite() {
        return "n/a".to_string();
    }
    if approximate {
        format!("≈{value:.0}")
    } else {
        format!("{value:.prec$}", prec = places)
    }
}

/// Third and lane names. An unmeasured mapping keeps the geometric name and says so.
pub fn qualify_zone(label: &str, approximate: bool) -> String {
    if approximate {
        format!("{label} (approx)")
    } else {
        label.to_string()
    }
}

impl std::fmt::Display for CalibrationMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CalibrationMode::Manual => write!(f, "Manual"),
            CalibrationMode::Automatic => write!(f, "Automatic"),
        }
    }
}

/// Named pitch landmarks that can be used for manual homography calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PitchReferencePoint {
    TopLeftCorner,
    TopRightCorner,
    BottomRightCorner,
    BottomLeftCorner,
    CenterSpot,
    CenterLineTop,
    CenterLineBottom,
    CenterCircleTop,
    CenterCircleBottom,
    /// Leftmost point of the centre circle, 9.15 m toward the left goal.
    CenterCircleLeft,
    /// Rightmost point of the centre circle, 9.15 m toward the right goal.
    CenterCircleRight,
    LeftPenaltySpot,
    RightPenaltySpot,
    LeftPenaltyAreaTopRight,
    LeftPenaltyAreaBottomRight,
    RightPenaltyAreaTopLeft,
    RightPenaltyAreaBottomLeft,
}

impl PitchReferencePoint {
    pub fn all() -> &'static [Self] {
        const ALL: [PitchReferencePoint; 17] = [
            PitchReferencePoint::TopLeftCorner,
            PitchReferencePoint::TopRightCorner,
            PitchReferencePoint::BottomRightCorner,
            PitchReferencePoint::BottomLeftCorner,
            PitchReferencePoint::CenterSpot,
            PitchReferencePoint::CenterLineTop,
            PitchReferencePoint::CenterLineBottom,
            PitchReferencePoint::CenterCircleTop,
            PitchReferencePoint::CenterCircleBottom,
            PitchReferencePoint::CenterCircleLeft,
            PitchReferencePoint::CenterCircleRight,
            PitchReferencePoint::LeftPenaltySpot,
            PitchReferencePoint::RightPenaltySpot,
            PitchReferencePoint::LeftPenaltyAreaTopRight,
            PitchReferencePoint::LeftPenaltyAreaBottomRight,
            PitchReferencePoint::RightPenaltyAreaTopLeft,
            PitchReferencePoint::RightPenaltyAreaBottomLeft,
        ];
        &ALL
    }

    pub fn label(&self) -> &'static str {
        match self {
            PitchReferencePoint::TopLeftCorner => "Top-left corner",
            PitchReferencePoint::TopRightCorner => "Top-right corner",
            PitchReferencePoint::BottomRightCorner => "Bottom-right corner",
            PitchReferencePoint::BottomLeftCorner => "Bottom-left corner",
            PitchReferencePoint::CenterSpot => "Center spot",
            PitchReferencePoint::CenterLineTop => "Halfway line top touchline",
            PitchReferencePoint::CenterLineBottom => "Halfway line bottom touchline",
            PitchReferencePoint::CenterCircleTop => "Center circle top",
            PitchReferencePoint::CenterCircleBottom => "Center circle bottom",
            PitchReferencePoint::CenterCircleLeft => "Center circle left",
            PitchReferencePoint::CenterCircleRight => "Center circle right",
            PitchReferencePoint::LeftPenaltySpot => "Left penalty spot",
            PitchReferencePoint::RightPenaltySpot => "Right penalty spot",
            PitchReferencePoint::LeftPenaltyAreaTopRight => "Left penalty box top-right",
            PitchReferencePoint::LeftPenaltyAreaBottomRight => "Left penalty box bottom-right",
            PitchReferencePoint::RightPenaltyAreaTopLeft => "Right penalty box top-left",
            PitchReferencePoint::RightPenaltyAreaBottomLeft => "Right penalty box bottom-left",
        }
    }

    pub fn short_label(&self) -> &'static str {
        match self {
            PitchReferencePoint::TopLeftCorner => "TL",
            PitchReferencePoint::TopRightCorner => "TR",
            PitchReferencePoint::BottomRightCorner => "BR",
            PitchReferencePoint::BottomLeftCorner => "BL",
            PitchReferencePoint::CenterSpot => "C",
            PitchReferencePoint::CenterLineTop => "HL-T",
            PitchReferencePoint::CenterLineBottom => "HL-B",
            PitchReferencePoint::CenterCircleTop => "CC-T",
            PitchReferencePoint::CenterCircleBottom => "CC-B",
            PitchReferencePoint::CenterCircleLeft => "CC-L",
            PitchReferencePoint::CenterCircleRight => "CC-R",
            PitchReferencePoint::LeftPenaltySpot => "L-PS",
            PitchReferencePoint::RightPenaltySpot => "R-PS",
            PitchReferencePoint::LeftPenaltyAreaTopRight => "L-PB-T",
            PitchReferencePoint::LeftPenaltyAreaBottomRight => "L-PB-B",
            PitchReferencePoint::RightPenaltyAreaTopLeft => "R-PB-T",
            PitchReferencePoint::RightPenaltyAreaBottomLeft => "R-PB-B",
        }
    }

    pub fn pitch_point(&self) -> Point2D {
        let penalty_top = (PITCH_WIDTH - PENALTY_AREA_WIDTH) / 2.0;
        let penalty_bottom = penalty_top + PENALTY_AREA_WIDTH;

        match self {
            PitchReferencePoint::TopLeftCorner => Point2D { x: 0.0, y: 0.0 },
            PitchReferencePoint::TopRightCorner => Point2D {
                x: PITCH_LENGTH,
                y: 0.0,
            },
            PitchReferencePoint::BottomRightCorner => Point2D {
                x: PITCH_LENGTH,
                y: PITCH_WIDTH,
            },
            PitchReferencePoint::BottomLeftCorner => Point2D {
                x: 0.0,
                y: PITCH_WIDTH,
            },
            PitchReferencePoint::CenterSpot => Point2D {
                x: PITCH_LENGTH / 2.0,
                y: PITCH_WIDTH / 2.0,
            },
            PitchReferencePoint::CenterLineTop => Point2D {
                x: PITCH_LENGTH / 2.0,
                y: 0.0,
            },
            PitchReferencePoint::CenterLineBottom => Point2D {
                x: PITCH_LENGTH / 2.0,
                y: PITCH_WIDTH,
            },
            PitchReferencePoint::CenterCircleTop => Point2D {
                x: PITCH_LENGTH / 2.0,
                y: PITCH_WIDTH / 2.0 - CENTER_CIRCLE_RADIUS,
            },
            PitchReferencePoint::CenterCircleBottom => Point2D {
                x: PITCH_LENGTH / 2.0,
                y: PITCH_WIDTH / 2.0 + CENTER_CIRCLE_RADIUS,
            },
            PitchReferencePoint::CenterCircleLeft => Point2D {
                x: PITCH_LENGTH / 2.0 - CENTER_CIRCLE_RADIUS,
                y: PITCH_WIDTH / 2.0,
            },
            PitchReferencePoint::CenterCircleRight => Point2D {
                x: PITCH_LENGTH / 2.0 + CENTER_CIRCLE_RADIUS,
                y: PITCH_WIDTH / 2.0,
            },
            PitchReferencePoint::LeftPenaltySpot => Point2D {
                x: PENALTY_SPOT_DISTANCE,
                y: PITCH_WIDTH / 2.0,
            },
            PitchReferencePoint::RightPenaltySpot => Point2D {
                x: PITCH_LENGTH - PENALTY_SPOT_DISTANCE,
                y: PITCH_WIDTH / 2.0,
            },
            PitchReferencePoint::LeftPenaltyAreaTopRight => Point2D {
                x: PENALTY_AREA_DEPTH,
                y: penalty_top,
            },
            PitchReferencePoint::LeftPenaltyAreaBottomRight => Point2D {
                x: PENALTY_AREA_DEPTH,
                y: penalty_bottom,
            },
            PitchReferencePoint::RightPenaltyAreaTopLeft => Point2D {
                x: PITCH_LENGTH - PENALTY_AREA_DEPTH,
                y: penalty_top,
            },
            PitchReferencePoint::RightPenaltyAreaBottomLeft => Point2D {
                x: PITCH_LENGTH - PENALTY_AREA_DEPTH,
                y: penalty_bottom,
            },
        }
    }
}

impl std::fmt::Display for PitchReferencePoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.label())
    }
}

/// Coarse field-area awareness used throughout the UI and reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PitchArea {
    DefensiveLeft,
    DefensiveCenter,
    DefensiveRight,
    MiddleLeft,
    MiddleCenter,
    MiddleRight,
    AttackingLeft,
    AttackingCenter,
    AttackingRight,
}

impl std::fmt::Display for PitchArea {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PitchArea::DefensiveLeft => write!(f, "Defensive Left"),
            PitchArea::DefensiveCenter => write!(f, "Defensive Center"),
            PitchArea::DefensiveRight => write!(f, "Defensive Right"),
            PitchArea::MiddleLeft => write!(f, "Middle Left"),
            PitchArea::MiddleCenter => write!(f, "Middle Center"),
            PitchArea::MiddleRight => write!(f, "Middle Right"),
            PitchArea::AttackingLeft => write!(f, "Attacking Left"),
            PitchArea::AttackingCenter => write!(f, "Attacking Center"),
            PitchArea::AttackingRight => write!(f, "Attacking Right"),
        }
    }
}

/// One image point paired with its pitch-model location in metres.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CalibrationCorrespondence {
    pub image: Point2D,
    pub pitch: Point2D,
}

/// Four image-to-pitch correspondences for manual or automatic homography calibration.
///
/// Automatic line fits also keep every supporting keypoint in
/// `line_correspondences`. Manual correction clears that list and uses the
/// four editable landmarks.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HomographyCalibration {
    /// Four clicked or auto-generated points in the image (pixel coords)
    pub image_points: [Option<Point2D>; 4],
    /// The real-world pitch landmarks those clicks correspond to.
    pub reference_points: [PitchReferencePoint; 4],
    /// When present, use these pitch points directly instead of named landmarks.
    pub explicit_pitch_points: Option<[Point2D; 4]>,
    pub mode: CalibrationMode,
    /// Extra keypoints used by an automatic line fit. Ignored after a manual edit.
    #[serde(default)]
    pub line_correspondences: Vec<CalibrationCorrespondence>,
    /// 0..1 quality of an automatic fit. Empty for a hand-set calibration.
    #[serde(default)]
    pub confidence: Option<f32>,
    #[serde(default)]
    pub basis: CalibrationBasis,
}

impl HomographyCalibration {
    pub fn completion_count(&self) -> usize {
        self.image_points
            .iter()
            .filter(|point| point.is_some())
            .count()
    }

    pub fn is_ready(&self) -> bool {
        self.completion_count() == 4
    }

    pub fn correspondences(&self) -> Result<([Point2D; 4], [Point2D; 4])> {
        let mut image_points = [Point2D { x: 0.0, y: 0.0 }; 4];
        let mut pitch_points = [Point2D { x: 0.0, y: 0.0 }; 4];
        let mut seen = HashSet::new();

        for i in 0..4 {
            let reference_point = self.reference_points[i];
            if self.explicit_pitch_points.is_none() && !seen.insert(reference_point) {
                return Err(anyhow::anyhow!(
                    "Calibration points must use 4 different pitch landmarks"
                ));
            }

            let image_point = self.image_points[i].ok_or_else(|| {
                anyhow::anyhow!(
                    "Set calibration point #{} ({}) before running analysis",
                    i + 1,
                    reference_point.label()
                )
            })?;

            image_points[i] = image_point;
            pitch_points[i] = self
                .explicit_pitch_points
                .map(|points| points[i])
                .unwrap_or_else(|| reference_point.pitch_point());
        }

        Ok((image_points, pitch_points))
    }

    pub fn from_auto_detected(image_points: [Point2D; 4], pitch_points: [Point2D; 4]) -> Self {
        Self {
            image_points: image_points.map(Some),
            reference_points: [
                PitchReferencePoint::TopLeftCorner,
                PitchReferencePoint::TopRightCorner,
                PitchReferencePoint::BottomRightCorner,
                PitchReferencePoint::BottomLeftCorner,
            ],
            explicit_pitch_points: Some(pitch_points),
            mode: CalibrationMode::Automatic,
            line_correspondences: Vec::new(),
            confidence: None,
            basis: CalibrationBasis::GrassEdges,
        }
    }

    /// Pitch metres shown for one of the four editable slots.
    pub fn pitch_point_for_slot(&self, index: usize) -> Point2D {
        self.explicit_pitch_points
            .map(|points| points[index])
            .unwrap_or_else(|| self.reference_points[index].pitch_point())
    }

    /// A click or landmark change takes over from the automatic fit.
    pub fn begin_manual_correction(&mut self) {
        self.mode = CalibrationMode::Manual;
        self.basis = CalibrationBasis::ManualLandmarks;
        self.line_correspondences.clear();
        self.confidence = None;
    }

    pub fn summary(&self) -> String {
        match self.basis {
            CalibrationBasis::PitchLines => {
                let confidence = self.confidence.unwrap_or(0.0) * 100.0;
                let count = self.line_correspondences.len().max(self.completion_count());
                format!(
                    "Pitch lines {confidence:.0}% confidence ({count} landmarks). Distances use the line fit. Edit a landmark to correct it."
                )
            }
            CalibrationBasis::CenterCircle => {
                let confidence = self.confidence.unwrap_or(0.0) * 100.0;
                let count = self.line_correspondences.len().max(self.completion_count());
                format!(
                    "Centre circle and halfway line {confidence:.0}% confidence ({count} landmarks). The scale is the 9.15 m circle because a penalty area was not used. Each frame is mapped from its own lines, since the camera pans. Positions toward a goal that is off screen are extrapolated. Edit a landmark to correct it."
                )
            }
            CalibrationBasis::GrassEdges => {
                let confidence = self.confidence.unwrap_or(0.0) * 100.0;
                format!(
                    "Grass outline only (line fit {confidence:.0}%). Distances, thirds, and speeds are approximate until you set 4 landmarks."
                )
            }
            CalibrationBasis::ManualLandmarks => {
                "Manual landmarks. These clicks override automatic calibration.".to_string()
            }
        }
    }
}

impl Default for HomographyCalibration {
    fn default() -> Self {
        Self {
            image_points: [None; 4],
            reference_points: [
                PitchReferencePoint::TopLeftCorner,
                PitchReferencePoint::TopRightCorner,
                PitchReferencePoint::BottomRightCorner,
                PitchReferencePoint::BottomLeftCorner,
            ],
            explicit_pitch_points: None,
            mode: CalibrationMode::Manual,
            line_correspondences: Vec::new(),
            confidence: None,
            basis: CalibrationBasis::ManualLandmarks,
        }
    }
}

/// Fit a homography from image/pitch pairs and wrap it in a mapper.
pub fn mapper_from_correspondences(pairs: &[(Point2D, Point2D)]) -> Result<PitchMapper> {
    if pairs.len() < 4 {
        return Err(anyhow::anyhow!(
            "Homography needs at least 4 correspondences"
        ));
    }
    let mut calibration = HomographyCalibration::default();
    calibration.mode = CalibrationMode::Automatic;
    calibration.basis = CalibrationBasis::PitchLines;
    calibration.confidence = Some(1.0);
    calibration.line_correspondences = pairs
        .iter()
        .map(|(image, pitch)| CalibrationCorrespondence {
            image: *image,
            pitch: *pitch,
        })
        .collect();
    PitchMapper::from_calibration(calibration)
}

/// Where a ball box lands on the pitch plane, and whether that point is trustworthy.
#[derive(Debug, Clone, Copy)]
pub struct BallProjection {
    pub pitch: Point2D,
    /// False when the ball is clearly above a nearby player's feet.
    pub on_ground: bool,
}

/// Project a ball onto the pitch.
///
/// The bottom of a player box is their feet, so it lies on the ground plane.
/// The bottom of a ball box only does when the ball is at foot height. When the
/// ball is clearly above a nearby player's hips, the ground location of the
/// play is that player's feet and `on_ground` is false.
pub fn project_ball(
    mapper: &PitchMapper,
    ball: (f32, f32, f32, f32),
    players: &[(f32, f32, f32, f32)],
) -> BallProjection {
    project_ball_at(mapper, None, ball, players)
}

/// Same as [`project_ball`], using the pitch fit for `frame_index` when one exists.
pub fn project_ball_at(
    mapper: &PitchMapper,
    frame_index: Option<u64>,
    ball: (f32, f32, f32, f32),
    players: &[(f32, f32, f32, f32)],
) -> BallProjection {
    let map_box = |x1: f32, y1: f32, x2: f32, y2: f32| match frame_index {
        Some(index) => mapper.bbox_to_pitch_at(index, x1, y1, x2, y2),
        None => mapper.bbox_to_pitch(x1, y1, x2, y2),
    };
    let (x1, y1, x2, y2) = ball;
    let ground = map_box(x1, y1, x2, y2);
    let ball_cx = (x1 + x2) * 0.5;
    let mut nearest_feet: Option<(f32, Point2D)> = None;
    for &(px1, py1, px2, py2) in players {
        let width = (px2 - px1).abs().max(1.0);
        let height = (py2 - py1).abs().max(1.0);
        let player_cx = (px1 + px2) * 0.5;
        let dx = (ball_cx - player_cx).abs();
        let gate = width.max(height * 0.45) * 1.6;
        if dx > gate {
            continue;
        }
        let hip_y = py1 + height * 0.55;
        if y2 >= hip_y {
            continue;
        }
        if nearest_feet
            .as_ref()
            .map(|(best_dx, _)| dx < *best_dx)
            .unwrap_or(true)
        {
            nearest_feet = Some((dx, map_box(px1, py1, px2, py2)));
        }
    }

    if let Some((_, feet)) = nearest_feet {
        BallProjection {
            pitch: feet,
            on_ground: false,
        }
    } else {
        BallProjection {
            pitch: ground,
            on_ground: true,
        }
    }
}

/// Homography transformer: maps image points to pitch coordinates
#[derive(Clone)]
pub struct PitchMapper {
    /// 3x3 homography matrix (image -> pitch)
    homography: Matrix3<f64>,
    /// Inverse homography (pitch -> image)
    inverse: Matrix3<f64>,
    pub calibration: HomographyCalibration,
    /// Per-frame fits. A panning camera moves the lines, so one homography
    /// from the opening frame does not map the rest of the clip.
    frames: HashMap<u64, (Matrix3<f64>, Matrix3<f64>)>,
    own_frame_fits: usize,
}

impl PitchMapper {
    /// Compute homography from the calibration's correspondences.
    ///
    /// An automatic line fit uses every detected keypoint. Manual mode, and the
    /// grass-edge fallback, use the four stored points.
    pub fn from_calibration(calibration: HomographyCalibration) -> Result<Self> {
        Self::from_calibration_logged(calibration, true)
    }

    pub(crate) fn from_calibration_logged(
        calibration: HomographyCalibration,
        log_success: bool,
    ) -> Result<Self> {
        let h = if calibration.mode == CalibrationMode::Automatic
            && calibration.line_correspondences.len() >= 4
        {
            let src: Vec<Point2D> = calibration
                .line_correspondences
                .iter()
                .map(|pair| pair.image)
                .collect();
            let dst: Vec<Point2D> = calibration
                .line_correspondences
                .iter()
                .map(|pair| pair.pitch)
                .collect();
            fit_homography(&src, &dst)?
        } else {
            let (image_points, pitch_points) = calibration.correspondences()?;
            fit_homography(&image_points, &pitch_points)?
        };
        let inv = h
            .try_inverse()
            .ok_or_else(|| anyhow::anyhow!("Homography matrix is singular"))?;

        if log_success {
            info!("Homography computed successfully ({})", calibration.mode);
        }

        Ok(Self {
            homography: h,
            inverse: inv,
            calibration,
            frames: HashMap::new(),
            own_frame_fits: 0,
        })
    }

    /// Use a separate line fit for each frame. Manual landmarks stay on one fit.
    pub fn attach_frame_calibrations(&mut self, calibrations: Vec<(u64, HomographyCalibration)>) {
        for (index, calibration) in calibrations {
            let Ok(mapper) = Self::from_calibration_logged(calibration, false) else {
                continue;
            };
            self.frames
                .insert(index, (mapper.homography, mapper.inverse));
        }
    }

    pub fn frame_map_count(&self) -> usize {
        self.frames.len()
    }

    pub fn set_own_frame_fits(&mut self, own_frame_fits: usize) {
        self.own_frame_fits = own_frame_fits;
    }

    pub fn own_frame_fits(&self) -> usize {
        self.own_frame_fits
    }

    fn frame_homography(&self, frame_index: u64) -> (&Matrix3<f64>, &Matrix3<f64>) {
        self.frames
            .get(&frame_index)
            .map(|(homography, inverse)| (homography, inverse))
            .unwrap_or((&self.homography, &self.inverse))
    }

    /// Map a pixel coordinate to pitch coordinate (meters)
    pub fn image_to_pitch(&self, px: f64, py: f64) -> Point2D {
        apply_h(&self.homography, px, py)
    }

    /// Map a pixel with the fit for this frame, or the clip fit if that frame has none.
    pub fn image_to_pitch_at(&self, frame_index: u64, px: f64, py: f64) -> Point2D {
        apply_h(self.frame_homography(frame_index).0, px, py)
    }

    /// Map a pitch coordinate (meters) to image pixel
    pub fn pitch_to_image(&self, mx: f64, my: f64) -> Point2D {
        apply_h(&self.inverse, mx, my)
    }

    pub fn pitch_to_image_at(&self, frame_index: u64, mx: f64, my: f64) -> Point2D {
        apply_h(self.frame_homography(frame_index).1, mx, my)
    }

    /// Map bottom-center of a bounding box to pitch coords (feet position)
    pub fn bbox_to_pitch(&self, x1: f32, _y1: f32, x2: f32, y2: f32) -> Point2D {
        let foot_x = (x1 + x2) as f64 / 2.0;
        let foot_y = y2 as f64; // bottom of bbox = feet
        self.image_to_pitch(foot_x, foot_y)
    }

    pub fn bbox_to_pitch_at(
        &self,
        frame_index: u64,
        x1: f32,
        _y1: f32,
        x2: f32,
        y2: f32,
    ) -> Point2D {
        let foot_x = (x1 + x2) as f64 / 2.0;
        let foot_y = y2 as f64;
        self.image_to_pitch_at(frame_index, foot_x, foot_y)
    }
}

fn apply_h(homography: &Matrix3<f64>, x: f64, y: f64) -> Point2D {
    let p = Vector3::new(x, y, 1.0);
    let result = homography * p;
    Point2D {
        x: result[0] / result[2],
        y: result[1] / result[2],
    }
}

/// Least-squares homography from N>=4 image points (`src`) to pitch metres (`dst`).
///
/// Hartley normalization keeps the DLT stable when pixels and metres have very
/// different scales. Four exact correspondences determine a homography; extra
/// keypoints pull the fit toward the pitch lines that are actually visible.
pub(crate) fn fit_homography(src: &[Point2D], dst: &[Point2D]) -> Result<Matrix3<f64>> {
    if src.len() != dst.len() || src.len() < 4 {
        return Err(anyhow::anyhow!(
            "Homography needs at least 4 correspondences"
        ));
    }

    let (src_n, t_src) = normalize_points(src)?;
    let (dst_n, t_dst) = normalize_points(dst)?;
    let count = src_n.len();
    // Pad to at least 9 rows. nalgebra's thin SVD on an 8x9 matrix does not
    // expose the 9th right-singular vector, which is the DLT solution.
    let rows = (count * 2).max(9);
    let mut a = nalgebra::DMatrix::<f64>::zeros(rows, 9);

    for i in 0..count {
        let (sx, sy) = (src_n[i].x, src_n[i].y);
        let (dx, dy) = (dst_n[i].x, dst_n[i].y);
        if !sx.is_finite() || !sy.is_finite() || !dx.is_finite() || !dy.is_finite() {
            return Err(anyhow::anyhow!("Non-finite point in homography input"));
        }

        let row1 = i * 2;
        let row2 = i * 2 + 1;
        a[(row1, 0)] = -sx;
        a[(row1, 1)] = -sy;
        a[(row1, 2)] = -1.0;
        a[(row1, 6)] = dx * sx;
        a[(row1, 7)] = dx * sy;
        a[(row1, 8)] = dx;

        a[(row2, 3)] = -sx;
        a[(row2, 4)] = -sy;
        a[(row2, 5)] = -1.0;
        a[(row2, 6)] = dy * sx;
        a[(row2, 7)] = dy * sy;
        a[(row2, 8)] = dy;
    }

    let svd = a.svd(true, true);
    let v_t = svd.v_t.ok_or_else(|| anyhow::anyhow!("SVD failed"))?;
    if v_t.ncols() < 9 || v_t.nrows() == 0 {
        return Err(anyhow::anyhow!(
            "SVD returned unexpected V^T shape: {}x{}",
            v_t.nrows(),
            v_t.ncols()
        ));
    }
    let mut singular_index = 0usize;
    let mut smallest = f64::MAX;
    for (index, value) in svd.singular_values.iter().enumerate() {
        if index < v_t.nrows() && *value < smallest {
            smallest = *value;
            singular_index = index;
        }
    }
    let h_vec = v_t.row(singular_index);
    let h_norm = Matrix3::new(
        h_vec[0], h_vec[1], h_vec[2], h_vec[3], h_vec[4], h_vec[5], h_vec[6], h_vec[7], h_vec[8],
    );
    let t_dst_inv = t_dst
        .try_inverse()
        .ok_or_else(|| anyhow::anyhow!("Failed to invert destination normalization"))?;
    let h = t_dst_inv * h_norm * t_src;
    let scale = h[(2, 2)];
    if !scale.is_finite() || scale.abs() < 1e-12 {
        return Err(anyhow::anyhow!("Degenerate homography"));
    }
    let h = h / scale;
    if h.iter().any(|value| !value.is_finite()) {
        return Err(anyhow::anyhow!("Non-finite homography"));
    }
    Ok(h)
}

fn normalize_points(points: &[Point2D]) -> Result<(Vec<Point2D>, Matrix3<f64>)> {
    let count = points.len() as f64;
    let mean_x = points.iter().map(|point| point.x).sum::<f64>() / count;
    let mean_y = points.iter().map(|point| point.y).sum::<f64>() / count;
    let mean_dist = points
        .iter()
        .map(|point| (point.x - mean_x).hypot(point.y - mean_y))
        .sum::<f64>()
        / count;
    if !mean_dist.is_finite() || mean_dist < 1e-9 {
        return Err(anyhow::anyhow!("Homography points are degenerate"));
    }
    let scale = std::f64::consts::SQRT_2 / mean_dist;
    let transform = Matrix3::new(
        scale,
        0.0,
        -scale * mean_x,
        0.0,
        scale,
        -scale * mean_y,
        0.0,
        0.0,
        1.0,
    );
    let normalized = points
        .iter()
        .map(|point| {
            let mapped = transform * Vector3::new(point.x, point.y, 1.0);
            Point2D {
                x: mapped[0] / mapped[2],
                y: mapped[1] / mapped[2],
            }
        })
        .collect();
    Ok((normalized, transform))
}

/// Compute Euclidean distance between two pitch points (meters)
pub fn pitch_distance(a: &Point2D, b: &Point2D) -> f64 {
    ((a.x - b.x).powi(2) + (a.y - b.y).powi(2)).sqrt()
}

/// Classify a pitch position into a coarse 3x3 tactical area.
pub fn classify_pitch_area(pos: &Point2D) -> PitchArea {
    let x = pos.x.clamp(0.0, PITCH_LENGTH - f64::EPSILON);
    let y = pos.y.clamp(0.0, PITCH_WIDTH - f64::EPSILON);

    let third_x = if x < PITCH_LENGTH / 3.0 {
        0
    } else if x < PITCH_LENGTH * 2.0 / 3.0 {
        1
    } else {
        2
    };

    let lane_y = if y < PITCH_WIDTH / 3.0 {
        0
    } else if y < PITCH_WIDTH * 2.0 / 3.0 {
        1
    } else {
        2
    };

    match (third_x, lane_y) {
        (0, 0) => PitchArea::DefensiveLeft,
        (0, 1) => PitchArea::DefensiveCenter,
        (0, 2) => PitchArea::DefensiveRight,
        (1, 0) => PitchArea::MiddleLeft,
        (1, 1) => PitchArea::MiddleCenter,
        (1, 2) => PitchArea::MiddleRight,
        (2, 0) => PitchArea::AttackingLeft,
        (2, 1) => PitchArea::AttackingCenter,
        (2, 2) => PitchArea::AttackingRight,
        _ => PitchArea::MiddleCenter,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn broadcast_project(x: f64, y: f64) -> Point2D {
        let denom = 0.0012 * x + 0.0018 * y + 1.0;
        Point2D {
            x: (2.4 * x + 0.25 * y + 40.0) / denom,
            y: (0.05 * x + 2.1 * y + 25.0) / denom,
        }
    }

    #[test]
    fn homography_from_synthetic_keypoints_round_trips_within_tolerance() {
        let pitch_points = [
            Point2D { x: 0.0, y: 0.0 },
            Point2D { x: 105.0, y: 0.0 },
            Point2D { x: 105.0, y: 68.0 },
            Point2D { x: 0.0, y: 68.0 },
            Point2D { x: 52.5, y: 0.0 },
            Point2D { x: 52.5, y: 68.0 },
            Point2D { x: 16.5, y: 13.84 },
            Point2D { x: 16.5, y: 54.16 },
            Point2D { x: 88.5, y: 13.84 },
            Point2D { x: 88.5, y: 54.16 },
            Point2D { x: 52.5, y: 34.0 },
        ];
        let pairs: Vec<(Point2D, Point2D)> = pitch_points
            .iter()
            .map(|pitch| (broadcast_project(pitch.x, pitch.y), *pitch))
            .collect();

        let mapper = mapper_from_correspondences(&pairs).unwrap();
        for (image, pitch) in &pairs {
            let back = mapper.image_to_pitch(image.x, image.y);
            assert!(
                (back.x - pitch.x).abs() < 0.05 && (back.y - pitch.y).abs() < 0.05,
                "keypoint ({}, {}) came back as ({}, {})",
                pitch.x,
                pitch.y,
                back.x,
                back.y
            );
        }

        let held_out = Point2D { x: 30.0, y: 20.0 };
        let held_image = broadcast_project(held_out.x, held_out.y);
        let back = mapper.image_to_pitch(held_image.x, held_image.y);
        assert!(
            (back.x - held_out.x).abs() < 0.05 && (back.y - held_out.y).abs() < 0.05,
            "held-out metres ({}, {}), got ({}, {})",
            held_out.x,
            held_out.y,
            back.x,
            back.y
        );
        let image_again = mapper.pitch_to_image(held_out.x, held_out.y);
        assert!(
            (image_again.x - held_image.x).abs() < 0.05
                && (image_again.y - held_image.y).abs() < 0.05,
            "pixel round-trip drifted to ({}, {})",
            image_again.x,
            image_again.y
        );

        let mut manual = HomographyCalibration::default();
        manual.image_points = [
            Some(broadcast_project(0.0, 0.0)),
            Some(broadcast_project(PITCH_LENGTH, 0.0)),
            Some(broadcast_project(PITCH_LENGTH, PITCH_WIDTH)),
            Some(broadcast_project(0.0, PITCH_WIDTH)),
        ];
        let manual_mapper = PitchMapper::from_calibration(manual).unwrap();
        let manual_back = manual_mapper.image_to_pitch(held_image.x, held_image.y);
        assert!(
            (manual_back.x - held_out.x).abs() < 0.05 && (manual_back.y - held_out.y).abs() < 0.05,
            "manual 4-corner homography drifted to ({}, {})",
            manual_back.x,
            manual_back.y
        );
    }

    #[test]
    fn airborne_ball_uses_carrier_feet_and_grounded_ball_stays_on_its_box() {
        let mapper = PitchMapper::from_calibration(HomographyCalibration::from_auto_detected(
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
        .unwrap();
        let player = (10.0, 20.0, 16.0, 48.0);
        let airborne = project_ball(&mapper, (12.0, 8.0, 15.0, 16.0), &[player]);
        assert!(!airborne.on_ground);
        assert!((airborne.pitch.x - 13.0).abs() < 0.05);
        assert!((airborne.pitch.y - 48.0).abs() < 0.05);

        let grounded = project_ball(&mapper, (12.0, 36.0, 15.0, 46.0), &[player]);
        assert!(grounded.on_ground);
        assert!((grounded.pitch.x - 13.5).abs() < 0.05);
        assert!((grounded.pitch.y - 46.0).abs() < 0.05);
    }

    #[test]
    fn manual_correction_discards_the_automatic_line_fit() {
        let mut calibration = HomographyCalibration::default();
        calibration.mode = CalibrationMode::Automatic;
        calibration.basis = CalibrationBasis::PitchLines;
        calibration.confidence = Some(0.91);
        calibration.line_correspondences = vec![CalibrationCorrespondence {
            image: Point2D { x: 1.0, y: 2.0 },
            pitch: Point2D { x: 52.5, y: 0.0 },
        }];
        calibration.begin_manual_correction();
        assert_eq!(calibration.mode, CalibrationMode::Manual);
        assert_eq!(calibration.basis, CalibrationBasis::ManualLandmarks);
        assert!(calibration.line_correspondences.is_empty());
        assert!(calibration.confidence.is_none());
    }
}

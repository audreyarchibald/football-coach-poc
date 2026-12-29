// White pitch-line detection and homography from known pitch-model keypoints.
//
// Broadcast cameras rarely show all four corners, so the grass outline is only
// a rough frame. This module finds touchlines, the halfway line and penalty
// lines, pairs their intersections with the metre model, and scores the fit.

use super::is_pitch_green;
use crate::pitch_mapping::{
    fit_homography, CalibrationCorrespondence, PitchReferencePoint, Point2D, CENTER_CIRCLE_RADIUS,
    PENALTY_AREA_DEPTH, PENALTY_AREA_WIDTH, PITCH_LENGTH, PITCH_WIDTH,
};
use image::RgbImage;
use nalgebra::Matrix3;

#[derive(Debug, Clone)]
pub(crate) struct LineFitAttempt {
    pub correspondences: Vec<CalibrationCorrespondence>,
    pub confidence: f32,
    pub rmse_m: f64,
    /// Scale came from the centre circle because the penalty areas were not usable.
    pub uses_center_circle: bool,
}

pub(crate) fn detect_line_fit(image: &RgbImage) -> LineFitAttempt {
    let empty = LineFitAttempt {
        correspondences: Vec::new(),
        confidence: 0.0,
        rmse_m: f64::INFINITY,
        uses_center_circle: false,
    };
    if image.width() < 64 || image.height() < 64 {
        return empty;
    }

    let pixels = line_pixels(image);
    if pixels.len() < 40 {
        return empty;
    }

    let mut lines = fit_hough_lines(&pixels, image.width(), image.height());
    // The far touchline is often a faint line under the boards. Hough can miss
    // it even when the near touchline and the halfway line are clear.
    recover_missing_touchline(image, &mut lines);
    // Box fronts on a wide shot are often a dim green-white ridge. The bright
    // paint gate misses them, so the fit falls back to the centre circle even
    // when both penalty areas are in view.
    recover_dim_diagonals(image, &mut lines);
    if lines.len() < 3 {
        return empty;
    }

    let Some((top, bottom)) = touchlines(&lines, image) else {
        return empty;
    };

    let transverse: Vec<&FittedLine> = lines
        .iter()
        // A sideline camera makes the penalty lines diagonal. On the wide
        // 08fd33 view those lines sit about 32° off the touchline, so a 35°
        // cut dropped the boxes and left only the centre circle.
        .filter(|line| angle_between(line, top) > 22.0_f64.to_radians())
        .collect();

    let mut full = Vec::new();
    let mut partial = Vec::new();
    for line in &transverse {
        match span_class(line, top, bottom) {
            SpanClass::Full => full.push(*line),
            SpanClass::Partial => partial.push(*line),
            SpanClass::Ignore => {}
        }
    }

    // A halfway line that fades before the advertising boards is only a partial
    // span. Use those when nothing reaches both touchlines.
    let halfway_pool: Vec<&FittedLine> = if full.is_empty() {
        partial.clone()
    } else {
        full.clone()
    };
    let Some(halfway) = identify_halfway(&halfway_pool, top, bottom, image) else {
        return empty;
    };
    // The goal line is the diagonal that reaches a touchline. The box front is
    // the parallel line just inside it, and it stops short of both touchlines.
    // Clone first: recovery can reallocate `lines`, which would invalidate the
    // touchline and halfway references.
    let top_owned = top.clone();
    let bottom_owned = bottom.clone();
    let halfway_owned = halfway.clone();
    recover_inset_box_fronts(image, &mut lines, &top_owned, &bottom_owned, &halfway_owned);

    let Some((top, bottom)) = touchlines(&lines, image) else {
        return empty;
    };
    let transverse: Vec<&FittedLine> = lines
        .iter()
        .filter(|line| angle_between(line, top) > 22.0_f64.to_radians())
        .collect();
    let mut full = Vec::new();
    let mut partial = Vec::new();
    for line in &transverse {
        match span_class(line, top, bottom) {
            SpanClass::Full => full.push(*line),
            SpanClass::Partial => partial.push(*line),
            SpanClass::Ignore => {}
        }
    }
    let halfway_pool: Vec<&FittedLine> = if full.is_empty() {
        partial.clone()
    } else {
        full.clone()
    };
    let Some(halfway) = identify_halfway(&halfway_pool, top, bottom, image) else {
        return empty;
    };

    let mut pairs = Vec::new();
    if let Some(hit) = intersect(halfway, top) {
        push_pair(&mut pairs, hit, pitch_point(PITCH_LENGTH / 2.0, 0.0));
    }
    if let Some(hit) = intersect(halfway, bottom) {
        push_pair(
            &mut pairs,
            hit,
            pitch_point(PITCH_LENGTH / 2.0, PITCH_WIDTH),
        );
    }

    let halfway_x = intersect(halfway, top)
        .map(|p| p.x)
        .unwrap_or(halfway.mean_x);
    let penalty_top = (PITCH_WIDTH - PENALTY_AREA_WIDTH) / 2.0;
    let penalty_bottom = penalty_top + PENALTY_AREA_WIDTH;

    add_goal_lines(&full, halfway, halfway_x, top, bottom, image, &mut pairs);
    // A box side or a penalty-arc chord can look like a partial transverse
    // line. Check those candidates against the centre-circle scale before
    // treating their ends as the 16.5 m box corners.
    let circle_marks = center_circle_landmarks(image, halfway, top, bottom);
    let preview = preview_homography(&pairs, circle_marks.as_deref());
    let pairs_before_boxes = pairs.len();
    add_penalty_corners(
        &partial,
        &lines,
        top,
        bottom,
        halfway_x,
        penalty_top,
        penalty_bottom,
        preview.as_ref(),
        &mut pairs,
    );
    // On a wide shot the far corner of the box sits on the far touchline, so
    // the segment ends are not the 40 m corners. The middle of that front is
    // still the penalty line at y = 34.
    if pairs.len() == pairs_before_boxes {
        add_penalty_mids(
            &partial,
            top,
            bottom,
            halfway_x,
            preview.as_ref(),
            &mut pairs,
        );
    }

    // A view of the halfway line and centre circle has only two intersections
    // until the circle's known 9.15 m radius supplies the off-axis points.
    // Keep those points even when a penalty box is visible: four box and
    // halfway corners alone let the touchline scale drift.
    let mut uses_center_circle = false;
    if let Some(extra) = circle_marks {
        if pairs.len() < 4 {
            uses_center_circle = true;
        }
        pairs.extend(extra);
    }

    dedup_pairs(&mut pairs);
    if pairs.len() < 4 {
        return LineFitAttempt {
            correspondences: pairs,
            confidence: 0.0,
            rmse_m: f64::INFINITY,
            uses_center_circle: false,
        };
    }

    let src: Vec<_> = pairs.iter().map(|pair| pair.image).collect();
    let dst: Vec<_> = pairs.iter().map(|pair| pair.pitch).collect();
    let Ok(homography) = fit_homography(&src, &dst) else {
        return LineFitAttempt {
            correspondences: pairs,
            confidence: 0.0,
            rmse_m: f64::INFINITY,
            uses_center_circle: false,
        };
    };

    // Pitch markings are the same at both ends. A penalty arc or box on one
    // side of the picture is what tells the left goal from the right. If that
    // mark landed on the wrong half, mirror the correspondences and refit.
    if orient_pairs_with_penalty_marks(image, &mut pairs) {
        let src: Vec<_> = pairs.iter().map(|pair| pair.image).collect();
        let dst: Vec<_> = pairs.iter().map(|pair| pair.pitch).collect();
        let Ok(oriented) = fit_homography(&src, &dst) else {
            return LineFitAttempt {
                correspondences: pairs,
                confidence: 0.0,
                rmse_m: f64::INFINITY,
                uses_center_circle: false,
            };
        };
        return finish_line_fit(image, &lines, pairs, oriented, uses_center_circle);
    }

    finish_line_fit(image, &lines, pairs, homography, uses_center_circle)
}

fn finish_line_fit(
    image: &RgbImage,
    lines: &[FittedLine],
    pairs: Vec<CalibrationCorrespondence>,
    homography: Matrix3<f64>,
    mut uses_center_circle: bool,
) -> LineFitAttempt {
    let dst: Vec<_> = pairs.iter().map(|pair| pair.pitch).collect();
    let rmse = reprojection_rmse(&homography, &pairs);
    let mut confidence = score_correspondences(&dst, pairs.len(), rmse);
    if !circle_agrees(image, lines, &homography) {
        confidence *= 0.4;
    }
    if !homography_is_plausible(image, &homography) {
        confidence = 0.0;
    }

    let span_x = pairs
        .iter()
        .map(|pair| pair.pitch.x)
        .fold(f64::MIN, f64::max)
        - pairs
            .iter()
            .map(|pair| pair.pitch.x)
            .fold(f64::MAX, f64::min);
    // Penalty or goal landmarks span much more than the 18.3 m circle diameter.
    if span_x >= 30.0 {
        uses_center_circle = false;
    }

    LineFitAttempt {
        correspondences: pairs,
        confidence,
        rmse_m: rmse,
        uses_center_circle,
    }
}

/// Mirror pitch `x` when a visible penalty mark sits on the opposite half
/// from the one the current labelling assumed. Returns true when pairs changed.
fn orient_pairs_with_penalty_marks(
    image: &RgbImage,
    pairs: &mut [CalibrationCorrespondence],
) -> bool {
    let src: Vec<_> = pairs.iter().map(|pair| pair.image).collect();
    let dst: Vec<_> = pairs.iter().map(|pair| pair.pitch).collect();
    let Ok(homography) = fit_homography(&src, &dst) else {
        return false;
    };
    let (left_score, right_score) = penalty_mark_scores(image, &homography);
    // Need a clear mark, and it must disagree with the current half.
    let flip = (right_score >= 18.0 && right_score > left_score * 1.6 && left_score < 12.0 && {
        // right_score counted marks that landed on the right half. If the
        // only visible box is on the left of the picture, those hits are
        // the left box labelled as the right one.
        image_side_of_penalty_marks(image, &homography) == Some(ImageSide::Left)
    }) || (left_score >= 18.0
        && left_score > right_score * 1.6
        && right_score < 12.0
        && { image_side_of_penalty_marks(image, &homography) == Some(ImageSide::Right) });
    if !flip {
        return false;
    }
    for pair in pairs.iter_mut() {
        pair.pitch.x = PITCH_LENGTH - pair.pitch.x;
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ImageSide {
    Left,
    Right,
}

fn image_side_of_penalty_marks(image: &RgbImage, homography: &Matrix3<f64>) -> Option<ImageSide> {
    let mut left_x = 0.0;
    let mut right_x = 0.0;
    let mut left_n = 0.0;
    let mut right_n = 0.0;
    let width = image.width() as f64;
    for y in (4..image.height().saturating_sub(4)).step_by(2) {
        for x in (4..image.width().saturating_sub(4)).step_by(2) {
            if !is_paint_ridge(image, x as i32, y as i32) {
                continue;
            }
            let Some(pitch) = apply_homography(homography, x as f64, y as f64) else {
                continue;
            };
            if !near_penalty_mark(pitch) {
                continue;
            }
            if (x as f64) < width * 0.5 {
                left_x += 1.0;
                left_n += 1.0;
            } else {
                right_x += 1.0;
                right_n += 1.0;
            }
        }
    }
    let _ = (left_x, right_x);
    if left_n >= 12.0 && left_n > right_n * 1.4 {
        Some(ImageSide::Left)
    } else if right_n >= 12.0 && right_n > left_n * 1.4 {
        Some(ImageSide::Right)
    } else {
        None
    }
}

fn penalty_mark_scores(image: &RgbImage, homography: &Matrix3<f64>) -> (f64, f64) {
    let mut left = 0.0;
    let mut right = 0.0;
    for y in (4..image.height().saturating_sub(4)).step_by(2) {
        for x in (4..image.width().saturating_sub(4)).step_by(2) {
            if !is_paint_ridge(image, x as i32, y as i32) {
                continue;
            }
            let Some(pitch) = apply_homography(homography, x as f64, y as f64) else {
                continue;
            };
            if near_left_penalty_mark(pitch) {
                left += 1.0;
            }
            if near_right_penalty_mark(pitch) {
                right += 1.0;
            }
        }
    }
    (left, right)
}

fn near_penalty_mark(pitch: Point2D) -> bool {
    near_left_penalty_mark(pitch) || near_right_penalty_mark(pitch)
}

fn near_left_penalty_mark(pitch: Point2D) -> bool {
    if !pitch.x.is_finite() || !pitch.y.is_finite() {
        return false;
    }
    let arc =
        (pitch.x - crate::pitch_mapping::PENALTY_SPOT_DISTANCE).hypot(pitch.y - PITCH_WIDTH / 2.0);
    let on_arc = (arc - CENTER_CIRCLE_RADIUS).abs() < 1.8
        && pitch.x > PENALTY_AREA_DEPTH - 0.4
        && pitch.x < PENALTY_AREA_DEPTH + CENTER_CIRCLE_RADIUS + 1.5;
    let on_box = (pitch.x - PENALTY_AREA_DEPTH).abs() < 1.6
        && pitch.y > (PITCH_WIDTH - PENALTY_AREA_WIDTH) / 2.0 - 1.5
        && pitch.y < (PITCH_WIDTH + PENALTY_AREA_WIDTH) / 2.0 + 1.5;
    on_arc || on_box
}

fn near_right_penalty_mark(pitch: Point2D) -> bool {
    if !pitch.x.is_finite() || !pitch.y.is_finite() {
        return false;
    }
    let spot = PITCH_LENGTH - crate::pitch_mapping::PENALTY_SPOT_DISTANCE;
    let arc = (pitch.x - spot).hypot(pitch.y - PITCH_WIDTH / 2.0);
    let box_x = PITCH_LENGTH - PENALTY_AREA_DEPTH;
    let on_arc = (arc - CENTER_CIRCLE_RADIUS).abs() < 1.8
        && pitch.x < box_x + 0.4
        && pitch.x > box_x - CENTER_CIRCLE_RADIUS - 1.5;
    let on_box = (pitch.x - box_x).abs() < 1.6
        && pitch.y > (PITCH_WIDTH - PENALTY_AREA_WIDTH) / 2.0 - 1.5
        && pitch.y < (PITCH_WIDTH + PENALTY_AREA_WIDTH) / 2.0 + 1.5;
    on_arc || on_box
}

/// A fit that sends ordinary image points hundreds of metres off the pitch is
/// not a pitch mapping, even when the landmarks reproject onto themselves.
fn homography_is_plausible(image: &RgbImage, homography: &Matrix3<f64>) -> bool {
    let samples = [
        (image.width() as f64 * 0.25, image.height() as f64 * 0.40),
        (image.width() as f64 * 0.50, image.height() as f64 * 0.50),
        (image.width() as f64 * 0.75, image.height() as f64 * 0.60),
    ];
    let mut mapped = Vec::new();
    for (x, y) in samples {
        let Some(point) = apply_homography(homography, x, y) else {
            return false;
        };
        if !point.x.is_finite()
            || !point.y.is_finite()
            || point.x < -30.0
            || point.x > PITCH_LENGTH + 30.0
            || point.y < -20.0
            || point.y > PITCH_WIDTH + 20.0
        {
            return false;
        }
        mapped.push(point);
    }
    let span = (mapped[2].x - mapped[0].x).abs();
    span > 4.0 && span < 90.0
}

fn apply_homography(homography: &Matrix3<f64>, x: f64, y: f64) -> Option<Point2D> {
    let p = homography * nalgebra::Vector3::new(x, y, 1.0);
    if !p[2].is_finite() || p[2].abs() < 1e-9 {
        return None;
    }
    Some(Point2D {
        x: p[0] / p[2],
        y: p[1] / p[2],
    })
}

/// Landmarks from the halfway line, both touchlines, and the centre circle.
///
/// The circle is a known 9.15 m radius. Its intersections with the halfway line
/// and with the pitch's horizontal through the centre are not collinear, so
/// they fix a homography when the penalty boxes are off screen.
fn center_circle_landmarks(
    image: &RgbImage,
    halfway: &FittedLine,
    top: &FittedLine,
    bottom: &FittedLine,
) -> Option<Vec<CalibrationCorrespondence>> {
    let top_hit = intersect(halfway, top)?;
    let bottom_hit = intersect(halfway, bottom)?;
    let t_top = halfway.parameter(top_hit.x, top_hit.y);
    let t_bot = halfway.parameter(bottom_hit.x, bottom_hit.y);
    let t_lo = t_top.min(t_bot);
    let t_hi = t_top.max(t_bot);
    let span = t_hi - t_lo;
    if span < 40.0 {
        return None;
    }

    let probe = halfway.point_at((t_lo + t_hi) * 0.5);
    let (dir_x, dir_y) = center_parallel_direction(top, bottom, probe)?;
    let max_step = span * 0.85;
    let mut samples: Vec<(f64, Vec<(Point2D, Point2D, f64)>)> = Vec::new();
    let mut t = t_lo + span * 0.12;
    while t < t_hi - span * 0.12 {
        let origin = halfway.point_at(t);
        let chords = symmetric_chords(image, origin, dir_x, dir_y, 8.0, max_step);
        if !chords.is_empty() {
            samples.push((t, chords));
        }
        t += 3.0;
    }
    // A player edge is a short chord and a penalty arc is a long one. The
    // circle is the chord that stays continuous from one sample to the next.
    let hits = follow_circle_chords(&samples);
    // Players make isolated long chords. The circle is the run whose chords
    // widen to a peak and narrow again. Perspective puts that peak above the
    // image midpoint of the two touchlines, so the midpoint is the wrong pick.
    let mut runs: Vec<Vec<(f64, f64, Point2D, Point2D)>> = Vec::new();
    for hit in &hits {
        let split = runs
            .last()
            .and_then(|run| run.last())
            .map(|prev| hit.0 - prev.0 > 18.0 || (hit.1 - prev.1).abs() > prev.1 * 0.28 + 10.0)
            .unwrap_or(true);
        if split {
            runs.push(vec![*hit]);
        } else {
            runs.last_mut().unwrap().push(*hit);
        }
    }
    let chosen = runs
        .into_iter()
        .filter(|run| run.len() >= 3)
        .filter(|run| {
            let slim: Vec<(f64, f64)> = run.iter().map(|hit| (hit.0, hit.1)).collect();
            let peak = slim.iter().map(|(_, chord)| *chord).fold(0.0, f64::max);
            peak >= 40.0 && circle_run_score(&slim) > 0.0
        })
        .max_by(|a, b| {
            let sa: Vec<(f64, f64)> = a.iter().map(|hit| (hit.0, hit.1)).collect();
            let sb: Vec<(f64, f64)> = b.iter().map(|hit| (hit.0, hit.1)).collect();
            circle_run_score(&sa).total_cmp(&circle_run_score(&sb))
        });
    let Some(run) = chosen else {
        log::debug!("centre circle: no central chord run, span {span:.0}");
        return None;
    };
    let peak = stable_peak(&run);
    let (t_peak, best_score, peak_left, peak_right) = peak;

    let toward_lo = chord_limit(
        image, halfway, t_peak, t_lo, dir_x, dir_y, max_step, best_score,
    );
    let toward_hi = chord_limit(
        image, halfway, t_peak, t_hi, dir_x, dir_y, max_step, best_score,
    );
    let (t_ct, t_cb) = if (toward_lo - t_top).abs() <= (toward_hi - t_top).abs() {
        (toward_lo, toward_hi)
    } else {
        (toward_hi, toward_lo)
    };
    let between = |value: f64| value > t_lo + span * 0.04 && value < t_hi - span * 0.04;
    let ends_separated = between(t_ct) && between(t_cb) && (t_ct - t_cb).abs() >= span * 0.08;

    let y_top = PITCH_WIDTH / 2.0 - CENTER_CIRCLE_RADIUS;
    let y_bottom = PITCH_WIDTH / 2.0 + CENTER_CIRCLE_RADIUS;
    let expected = cross_ratio(0.0, PITCH_WIDTH, y_top, y_bottom)?;
    let actual = cross_ratio(t_top, t_bot, t_ct, t_cb);
    let ends_are_metric = ends_separated
        && actual
            .map(|value| (value - expected).abs() / expected.abs() < 0.35)
            .unwrap_or(false);
    // The widest constant-width chord is the circle's horizontal diameter even
    // when the along-line ends are short of the tangent. Those ends are only
    // used as extra landmarks when their cross-ratio matches 9.15 m.
    let t_center = if ends_are_metric {
        match fit_axis_homography([(t_top, 0.0), (t_ct, y_top), (t_bot, PITCH_WIDTH)]) {
            Some((a, b, c)) => {
                let predicted = apply_axis_homography(a, b, c, t_cb);
                if (predicted - y_bottom).abs() > 4.0 {
                    log::debug!(
                        "centre circle: bottom maps to {predicted:.1} m, expected {y_bottom:.1}"
                    );
                    t_peak
                } else {
                    invert_axis_homography(a, b, c, PITCH_WIDTH / 2.0)
                        .filter(|t_center| between(*t_center))
                        .unwrap_or(t_peak)
                }
            }
            None => t_peak,
        }
    } else {
        t_peak
    };
    let center = halfway.point_at(t_center);
    let (dir_x, dir_y) = center_parallel_direction(top, bottom, center)?;
    // Re-measure at the centre, but stay with the chord the run already
    // followed. The nearest ridge there is often a player standing on the line.
    let (left, right, _) = chord_near(image, center, dir_x, dir_y, 8.0, max_step, best_score)
        .unwrap_or((peak_left, peak_right, best_score));
    let separation = (left.x - right.x).hypot(left.y - right.y);
    if separation < 16.0 {
        return None;
    }
    let side = |point: Point2D| {
        halfway.dir_x * (point.y - center.y) - halfway.dir_y * (point.x - center.x)
    };
    if side(left) * side(right) >= 0.0 {
        return None;
    }
    let mut pairs = Vec::new();
    if ends_are_metric {
        push_pair(
            &mut pairs,
            halfway.point_at(t_ct),
            pitch_point(PITCH_LENGTH / 2.0, y_top),
        );
        push_pair(
            &mut pairs,
            halfway.point_at(t_cb),
            pitch_point(PITCH_LENGTH / 2.0, y_bottom),
        );
    }
    push_pair(
        &mut pairs,
        left,
        pitch_point(PITCH_LENGTH / 2.0 - CENTER_CIRCLE_RADIUS, PITCH_WIDTH / 2.0),
    );
    push_pair(
        &mut pairs,
        right,
        pitch_point(PITCH_LENGTH / 2.0 + CENTER_CIRCLE_RADIUS, PITCH_WIDTH / 2.0),
    );
    push_pair(
        &mut pairs,
        center,
        pitch_point(PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0),
    );
    (pairs.len() >= 3).then_some(pairs)
}

fn symmetric_chord(
    image: &RgbImage,
    origin: Point2D,
    dir_x: f64,
    dir_y: f64,
    min_step: f64,
    max_step: f64,
) -> Option<(Point2D, Point2D, f64)> {
    symmetric_chords(image, origin, dir_x, dir_y, min_step, max_step)
        .into_iter()
        .min_by(|a, b| a.2.total_cmp(&b.2))
}

fn symmetric_chords(
    image: &RgbImage,
    origin: Point2D,
    dir_x: f64,
    dir_y: f64,
    min_step: f64,
    max_step: f64,
) -> Vec<(Point2D, Point2D, f64)> {
    let one_side = thin_crossings(image, origin, dir_x, dir_y, min_step, max_step);
    let other_side = thin_crossings(image, origin, -dir_x, -dir_y, min_step, max_step);
    let mut chords = Vec::new();
    for one in &one_side {
        let d_one = (one.x - origin.x).hypot(one.y - origin.y);
        for other in &other_side {
            let d_other = (other.x - origin.x).hypot(other.y - origin.y);
            let ratio = d_one.min(d_other) / d_one.max(d_other).max(1e-6);
            if ratio < 0.55 || d_one.max(d_other) < 12.0 {
                continue;
            }
            let chord = d_one.min(d_other);
            let (left, right) = if one.x <= other.x {
                (*one, *other)
            } else {
                (*other, *one)
            };
            chords.push((left, right, chord));
        }
    }
    chords.sort_by(|a, b| a.2.total_cmp(&b.2));
    chords
}

/// Pick the chord that continues the circle. The nearest ridge is often a
/// player, and the farthest is often the penalty arc.
fn follow_circle_chords(
    samples: &[(f64, Vec<(Point2D, Point2D, f64)>)],
) -> Vec<(f64, f64, Point2D, Point2D)> {
    if samples.is_empty() {
        return Vec::new();
    }
    let mut seed: Vec<f64> = samples
        .iter()
        .filter_map(|(_, chords)| {
            if chords.is_empty() {
                None
            } else {
                Some(chords[chords.len() / 2].2)
            }
        })
        .collect();
    if seed.is_empty() {
        return Vec::new();
    }
    seed.sort_by(|a, b| a.total_cmp(b));
    let mut reference = seed[seed.len() / 2];
    let mut hits = Vec::new();
    for (t, chords) in samples {
        let Some(chosen) = chords
            .iter()
            .min_by(|a, b| (a.2 - reference).abs().total_cmp(&(b.2 - reference).abs()))
        else {
            continue;
        };
        if (chosen.2 - reference).abs() > reference * 0.35 + 12.0 {
            continue;
        }
        hits.push((*t, chosen.2, chosen.0, chosen.1));
        reference = reference * 0.65 + chosen.2 * 0.35;
    }
    hits
}

fn chord_near(
    image: &RgbImage,
    origin: Point2D,
    dir_x: f64,
    dir_y: f64,
    min_step: f64,
    max_step: f64,
    target: f64,
) -> Option<(Point2D, Point2D, f64)> {
    symmetric_chords(image, origin, dir_x, dir_y, min_step, max_step)
        .into_iter()
        .min_by(|a, b| (a.2 - target).abs().total_cmp(&(b.2 - target).abs()))
        .filter(|chord| (chord.2 - target).abs() <= target * 0.35 + 12.0)
}

/// Keep the widest chord unless one end jumped away from its neighbours.
fn stable_peak(run: &[(f64, f64, Point2D, Point2D)]) -> (f64, f64, Point2D, Point2D) {
    let (index, widest) = run
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
        .unwrap();
    let mut neighbour_left = 0.0;
    let mut neighbour_right = 0.0;
    let mut count = 0.0;
    if index > 0 {
        neighbour_left += run[index - 1].2.x;
        neighbour_right += run[index - 1].3.x;
        count += 1.0;
    }
    if index + 1 < run.len() {
        neighbour_left += run[index + 1].2.x;
        neighbour_right += run[index + 1].3.x;
        count += 1.0;
    }
    if count < 1.0 {
        return widest;
    }
    let left_jump = (widest.2.x - neighbour_left / count).abs() > 28.0;
    let right_jump = (widest.3.x - neighbour_right / count).abs() > 28.0;
    if !left_jump && !right_jump {
        return widest;
    }
    let prev = index.checked_sub(1).map(|i| run[i]);
    let next = run.get(index + 1).copied();
    match (prev, next) {
        (Some(prev), Some(next)) => {
            let prev_cost = (prev.2.x - neighbour_left / count).abs()
                + (prev.3.x - neighbour_right / count).abs();
            let next_cost = (next.2.x - neighbour_left / count).abs()
                + (next.3.x - neighbour_right / count).abs();
            if prev_cost <= next_cost {
                prev
            } else {
                next
            }
        }
        (Some(prev), None) => prev,
        (None, Some(next)) => next,
        (None, None) => widest,
    }
}

/// A centre-circle chord run widens toward the diameter and narrows at both
/// ends. A flat run of long chords is usually a box line or a jumped arc.
fn circle_run_score(run: &[(f64, f64)]) -> f64 {
    if run.len() < 3 {
        return 0.0;
    }
    let peak = run.iter().map(|(_, chord)| *chord).fold(0.0, f64::max);
    let ends = 0.5 * (run[0].1 + run[run.len() - 1].1);
    let profile = peak - ends;
    if profile < 6.0 {
        return 0.0;
    }
    profile + run.len() as f64 * 1.5
}

/// Last position, walking from `from` toward `toward`, that still sees the circle.
fn chord_limit(
    image: &RgbImage,
    halfway: &FittedLine,
    from: f64,
    toward: f64,
    dir_x: f64,
    dir_y: f64,
    max_step: f64,
    peak: f64,
) -> f64 {
    let step = (toward - from).signum() * 2.0;
    if step.abs() < 1e-6 {
        return from;
    }
    let mut t = from;
    let mut last = from;
    while (toward - t).abs() > 2.0 {
        t += step;
        let origin = halfway.point_at(t);
        match chord_near(image, origin, dir_x, dir_y, 4.0, max_step, peak) {
            Some((_, _, chord)) if chord >= 6.0 && chord <= peak * 1.25 => last = t,
            _ => break,
        }
    }
    last
}

fn thin_crossings(
    image: &RgbImage,
    origin: Point2D,
    dx: f64,
    dy: f64,
    min_step: f64,
    max_step: f64,
) -> Vec<Point2D> {
    let norm = (dx * dx + dy * dy).sqrt().max(1e-6);
    let dx = dx / norm;
    let dy = dy / norm;
    let width = image.width() as i32;
    let height = image.height() as i32;
    let mut hits = Vec::new();
    let mut step = min_step;
    while step < max_step {
        let x = (origin.x + dx * step).round() as i32;
        let y = (origin.y + dy * step).round() as i32;
        if x < 0 || y < 0 || x >= width || y >= height {
            break;
        }
        if is_paint_ridge(image, x, y) {
            let mut run = 0.0;
            while step + run < max_step && run < 16.0 {
                let ax = (origin.x + dx * (step + run)).round() as i32;
                let ay = (origin.y + dy * (step + run)).round() as i32;
                if ax < 0 || ay < 0 || ax >= width || ay >= height || !is_paint_ridge(image, ax, ay)
                {
                    break;
                }
                run += 1.0;
            }
            if (1.0..=8.0).contains(&run) {
                let mid = step + run * 0.5;
                hits.push(Point2D {
                    x: origin.x + dx * mid,
                    y: origin.y + dy * mid,
                });
            }
            step += run.max(1.0);
            continue;
        }
        step += 1.0;
    }
    hits
}

fn farthest_thin_crossing(
    image: &RgbImage,
    origin: Point2D,
    dx: f64,
    dy: f64,
    min_step: f64,
    max_step: f64,
) -> Option<Point2D> {
    thin_crossings(image, origin, dx, dy, min_step, max_step)
        .into_iter()
        .last()
}

fn center_parallel_direction(
    top: &FittedLine,
    bottom: &FittedLine,
    center: Point2D,
) -> Option<(f64, f64)> {
    if let Some(vanishing) = intersect(top, bottom) {
        let dx = vanishing.x - center.x;
        let dy = vanishing.y - center.y;
        let distance = dx.hypot(dy);
        if distance > 40.0 && distance < 50_000.0 {
            return Some((dx / distance, dy / distance));
        }
    }
    let mut dx = top.dir_x;
    let mut dy = top.dir_y;
    if top.dir_x * bottom.dir_x + top.dir_y * bottom.dir_y < 0.0 {
        dx = -dx;
        dy = -dy;
    }
    let norm = dx.hypot(dy);
    (norm > 1e-6).then_some((dx / norm, dy / norm))
}

fn cross_ratio(a: f64, b: f64, c: f64, d: f64) -> Option<f64> {
    let numer = (c - a) / (d - a);
    let denom = (c - b) / (d - b);
    if !numer.is_finite() || !denom.is_finite() || denom.abs() < 1e-8 {
        return None;
    }
    let ratio = numer / denom;
    ratio.is_finite().then_some(ratio)
}

fn fit_axis_homography(points: [(f64, f64); 3]) -> Option<(f64, f64, f64)> {
    let mut matrix = Matrix3::zeros();
    let mut rhs = nalgebra::Vector3::zeros();
    for (index, (t, y)) in points.iter().enumerate() {
        matrix[(index, 0)] = *t;
        matrix[(index, 1)] = 1.0;
        matrix[(index, 2)] = -t * y;
        rhs[index] = *y;
    }
    let solved = matrix.lu().solve(&rhs)?;
    solved
        .iter()
        .all(|value| value.is_finite())
        .then_some((solved[0], solved[1], solved[2]))
}

fn apply_axis_homography(a: f64, b: f64, c: f64, t: f64) -> f64 {
    (a * t + b) / (c * t + 1.0)
}

fn invert_axis_homography(a: f64, b: f64, c: f64, y: f64) -> Option<f64> {
    let denom = y * c - a;
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = (b - y) / denom;
    t.is_finite().then_some(t)
}

fn pitch_point(x: f64, y: f64) -> Point2D {
    Point2D { x, y }
}

fn push_pair(pairs: &mut Vec<CalibrationCorrespondence>, image: Point2D, pitch: Point2D) {
    if !image.x.is_finite() || !image.y.is_finite() {
        return;
    }
    pairs.push(CalibrationCorrespondence { image, pitch });
}

fn dedup_pairs(pairs: &mut Vec<CalibrationCorrespondence>) {
    let mut kept = Vec::new();
    for pair in pairs.drain(..) {
        let duplicate = kept.iter().any(|other: &CalibrationCorrespondence| {
            (other.image.x - pair.image.x).hypot(other.image.y - pair.image.y) < 4.0
                && (other.pitch.x - pair.pitch.x).hypot(other.pitch.y - pair.pitch.y) < 1.0
        });
        if !duplicate {
            kept.push(pair);
        }
    }
    *pairs = kept;
}

fn add_goal_lines(
    full: &[&FittedLine],
    halfway: &FittedLine,
    halfway_x: f64,
    top: &FittedLine,
    bottom: &FittedLine,
    image: &RgbImage,
    pairs: &mut Vec<CalibrationCorrespondence>,
) {
    let width = image.width() as f64;
    let height = image.height() as f64;
    let margin = width.max(height) * 0.08;
    for line in full {
        if std::ptr::eq(*line, halfway) {
            continue;
        }
        let Some(top_hit) = intersect(line, top) else {
            continue;
        };
        // A second fit of the halfway line sits a few pixels away. A goal line
        // is most of the way to the edge of a wide shot, not beside the middle.
        if (top_hit.x - halfway_x).abs() < width * 0.12 {
            continue;
        }
        let on_left = top_hit.x < halfway_x;
        let x = if on_left { 0.0 } else { PITCH_LENGTH };
        if in_frame(top_hit, width, height, margin) {
            push_pair(pairs, top_hit, pitch_point(x, 0.0));
        }
        if let Some(bottom_hit) = intersect(line, bottom) {
            if in_frame(bottom_hit, width, height, margin) {
                push_pair(pairs, bottom_hit, pitch_point(x, PITCH_WIDTH));
            }
        }
    }
}

fn preview_homography(
    pairs: &[CalibrationCorrespondence],
    circle_marks: Option<&[CalibrationCorrespondence]>,
) -> Option<Matrix3<f64>> {
    let mut preview = pairs.to_vec();
    if let Some(extra) = circle_marks {
        preview.extend(extra.iter().cloned());
    }
    dedup_pairs(&mut preview);
    if preview.len() < 4 {
        return None;
    }
    let src: Vec<_> = preview.iter().map(|pair| pair.image).collect();
    let dst: Vec<_> = preview.iter().map(|pair| pair.pitch).collect();
    fit_homography(&src, &dst).ok()
}

fn add_penalty_corners(
    partial: &[&FittedLine],
    all_lines: &[FittedLine],
    top: &FittedLine,
    bottom: &FittedLine,
    halfway_x: f64,
    penalty_top: f64,
    penalty_bottom: f64,
    preview: Option<&Matrix3<f64>>,
    pairs: &mut Vec<CalibrationCorrespondence>,
) {
    let mut left: Vec<&FittedLine> = Vec::new();
    let mut right: Vec<&FittedLine> = Vec::new();
    for line in partial {
        let x = line.mean_x;
        if x < halfway_x {
            left.push(*line);
        } else {
            right.push(*line);
        }
    }
    // The penalty front is the partial line closest to that goal. A longer
    // diagonal, such as a box side or a badly fitted arc, is not the front.
    left.sort_by(|a, b| a.mean_x.total_cmp(&b.mean_x));
    right.sort_by(|a, b| b.mean_x.total_cmp(&a.mean_x));

    if let Some(line) = left.iter().copied().find(|line| {
        penalty_front_candidate(line, top, bottom)
            && penalty_line_matches_corners(
                line,
                all_lines,
                top,
                bottom,
                penalty_top,
                penalty_bottom,
                preview,
            )
    }) {
        push_penalty_line(
            line,
            all_lines,
            top,
            bottom,
            PENALTY_AREA_DEPTH,
            penalty_top,
            penalty_bottom,
            pairs,
        );
    }
    if let Some(line) = right.iter().copied().find(|line| {
        penalty_front_candidate(line, top, bottom)
            && penalty_line_matches_corners(
                line,
                all_lines,
                top,
                bottom,
                penalty_top,
                penalty_bottom,
                preview,
            )
    }) {
        push_penalty_line(
            line,
            all_lines,
            top,
            bottom,
            PITCH_LENGTH - PENALTY_AREA_DEPTH,
            penalty_top,
            penalty_bottom,
            pairs,
        );
    }
}

/// Ends of a real box front land on the two penalty corners. A box side or an
/// arc chord does not, even when the segment is long enough to look usable.
fn penalty_line_matches_corners(
    line: &FittedLine,
    all_lines: &[FittedLine],
    top: &FittedLine,
    bottom: &FittedLine,
    penalty_top: f64,
    penalty_bottom: f64,
    preview: Option<&Matrix3<f64>>,
) -> bool {
    let Some((a, b)) = penalty_corner_points(line, all_lines, top, bottom) else {
        return false;
    };
    // A goal line runs into a touchline. The box front stops short of both.
    if !penalty_ends_are_inset(a, b, top, bottom) {
        return false;
    }
    let Some(homography) = preview else {
        return true;
    };
    let Some(pa) = apply_homography(homography, a.x, a.y) else {
        return false;
    };
    let Some(pb) = apply_homography(homography, b.x, b.y) else {
        return false;
    };
    // Both ends of a box front share one pitch x. A centre-circle preview can
    // be several metres off toward a goal, so the corner window is wider than
    // the final landmark tolerance.
    if (pa.x - pb.x).abs() > 8.0 {
        return false;
    }
    let y_span = (pa.y - pb.y).abs();
    for box_x in [PENALTY_AREA_DEPTH, PITCH_LENGTH - PENALTY_AREA_DEPTH] {
        let near_box = (pa.x - box_x).abs() < 9.0 && (pb.x - box_x).abs() < 9.0;
        let direct = near_penalty_corner(pa, box_x, penalty_top)
            && near_penalty_corner(pb, box_x, penalty_bottom);
        let swapped = near_penalty_corner(pa, box_x, penalty_bottom)
            && near_penalty_corner(pb, box_x, penalty_top);
        // A short fragment of the box front must not be stretched onto both
        // corners. The painted front spans about 40 m.
        if direct || swapped || (near_box && (30.0..52.0).contains(&y_span)) {
            return true;
        }
    }
    false
}

fn near_penalty_corner(point: Point2D, box_x: f64, box_y: f64) -> bool {
    (point.x - box_x).abs() < 4.5 && (point.y - box_y).abs() < 5.5
}

fn penalty_ends_are_inset(a: Point2D, b: Point2D, top: &FittedLine, bottom: &FittedLine) -> bool {
    let gap = (bottom.mean_y - top.mean_y).abs().max(1.0);
    let top_end = a.y.min(b.y);
    let bottom_end = a.y.max(b.y);
    let far_inset = top_end - top.mean_y;
    let near_inset = bottom.mean_y - bottom_end;
    far_inset > gap * 0.03 && near_inset > gap * 0.03
}

/// Use the middle of a visible box front when its ends are not the corners.
fn add_penalty_mids(
    partial: &[&FittedLine],
    top: &FittedLine,
    bottom: &FittedLine,
    halfway_x: f64,
    preview: Option<&Matrix3<f64>>,
    pairs: &mut Vec<CalibrationCorrespondence>,
) {
    let Some(homography) = preview else {
        return;
    };
    let gap = (bottom.mean_y - top.mean_y).abs().max(1.0);
    // The penalty arc sits inside the box, closer to the halfway line than
    // the box front. Keep the outer line on each side.
    let mut chosen: [Option<&FittedLine>; 2] = [None, None];
    for line in partial {
        if !penalty_front_candidate(line, top, bottom) {
            continue;
        }
        let side = if line.mean_x < halfway_x { 0 } else { 1 };
        let farther = chosen[side]
            .map(|current| (line.mean_x - halfway_x).abs() > (current.mean_x - halfway_x).abs())
            .unwrap_or(true);
        if farther {
            chosen[side] = Some(*line);
        }
    }
    for line in chosen.into_iter().flatten() {
        let Some((upper, lower)) = segment_ends(line) else {
            continue;
        };
        let near_gap = bottom.distance(
            if upper.y >= lower.y { upper.x } else { lower.x },
            upper.y.max(lower.y),
        );
        if near_gap < gap * 0.10 {
            continue;
        }
        let mid = Point2D {
            x: (upper.x + lower.x) * 0.5,
            y: (upper.y + lower.y) * 0.5,
        };
        let Some(mapped) = apply_homography(homography, mid.x, mid.y) else {
            continue;
        };
        let box_x = if line.mean_x < halfway_x {
            PENALTY_AREA_DEPTH
        } else {
            PITCH_LENGTH - PENALTY_AREA_DEPTH
        };
        if (mapped.x - box_x).abs() > 10.0 || (mapped.y - PITCH_WIDTH / 2.0).abs() > 12.0 {
            continue;
        }
        push_pair(pairs, mid, pitch_point(box_x, PITCH_WIDTH / 2.0));
    }
}

fn penalty_corner_points(
    line: &FittedLine,
    all_lines: &[FittedLine],
    top: &FittedLine,
    bottom: &FittedLine,
) -> Option<(Point2D, Point2D)> {
    let mut hits = penalty_horizontal_hits(line, all_lines, top, bottom);
    if hits.len() >= 2 {
        hits.sort_by(|a, b| a.y.total_cmp(&b.y));
        return Some((hits[0], hits[hits.len() - 1]));
    }
    let (upper, lower) = segment_ends(line)?;
    Some((upper, lower))
}

fn penalty_front_candidate(line: &FittedLine, top: &FittedLine, bottom: &FittedLine) -> bool {
    let Some((upper, lower)) = segment_ends(line) else {
        return false;
    };
    let gap = (bottom.mean_y - top.mean_y).abs().max(1.0);
    let height = (upper.y - lower.y).abs();
    // The box front covers the middle of the pitch, not nearly the whole
    // touchline gap and not a short fragment.
    height > gap * 0.22 && height < gap * 0.82
}

fn push_penalty_line(
    line: &FittedLine,
    all_lines: &[FittedLine],
    top: &FittedLine,
    bottom: &FittedLine,
    pitch_x: f64,
    penalty_top: f64,
    penalty_bottom: f64,
    pairs: &mut Vec<CalibrationCorrespondence>,
) {
    let mut hits = penalty_horizontal_hits(line, all_lines, top, bottom);
    if hits.len() >= 2 {
        hits.sort_by(|a, b| a.y.total_cmp(&b.y));
        push_pair(pairs, hits[0], pitch_point(pitch_x, penalty_top));
        push_pair(
            pairs,
            hits[hits.len() - 1],
            pitch_point(pitch_x, penalty_bottom),
        );
        return;
    }

    let Some((upper, lower)) = segment_ends(line) else {
        return;
    };
    let (top_end, bottom_end) = if upper.y <= lower.y {
        (upper, lower)
    } else {
        (lower, upper)
    };
    // A goal line runs into both touchlines. A penalty line can end close to
    // the far touchline in a wide shot, where 13.84 m is only a few pixels.
    // Reject only a segment that meets both touchlines.
    let touch_gap = 8.0;
    let near_top = top_end.y <= top.mean_y + touch_gap;
    let near_bottom = bottom_end.y >= bottom.mean_y - touch_gap;
    if near_top && near_bottom {
        return;
    }
    if (bottom_end.y - top_end.y).abs() < 16.0 {
        return;
    }
    push_pair(pairs, top_end, pitch_point(pitch_x, penalty_top));
    push_pair(pairs, bottom_end, pitch_point(pitch_x, penalty_bottom));
}

fn penalty_horizontal_hits(
    vertical: &FittedLine,
    all_lines: &[FittedLine],
    top: &FittedLine,
    bottom: &FittedLine,
) -> Vec<Point2D> {
    let mut hits = Vec::new();
    for line in all_lines {
        if std::ptr::eq(line, top) || std::ptr::eq(line, bottom) || std::ptr::eq(line, vertical) {
            continue;
        }
        if angle_between(line, top) > 20.0_f64.to_radians() {
            continue;
        }
        if line.span > top.span * 0.55 {
            continue;
        }
        let Some(hit) = intersect(vertical, line) else {
            continue;
        };
        if !point_on_segment(line, hit, 10.0) || !point_on_segment(vertical, hit, 10.0) {
            continue;
        }
        if hit.y <= top.mean_y + 6.0 || hit.y >= bottom.mean_y - 6.0 {
            continue;
        }
        hits.push(hit);
    }
    hits
}

fn point_on_segment(line: &FittedLine, point: Point2D, slack: f64) -> bool {
    let t = line.parameter(point.x, point.y);
    t >= line.min_t - slack && t <= line.max_t + slack
}

fn segment_ends(line: &FittedLine) -> Option<(Point2D, Point2D)> {
    if line.inliers.len() < 8 {
        return None;
    }
    let mut ts: Vec<f64> = line
        .inliers
        .iter()
        .map(|pixel| line.parameter(pixel.0, pixel.1))
        .collect();
    ts.sort_by(|a, b| a.total_cmp(b));
    let lo = ts[((ts.len() - 1) as f64 * 0.04).round() as usize];
    let hi = ts[((ts.len() - 1) as f64 * 0.96).round() as usize];
    if hi - lo < 12.0 {
        return None;
    }
    Some((line.point_at(lo), line.point_at(hi)))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum SpanClass {
    Full,
    Partial,
    Ignore,
}

fn span_class(line: &FittedLine, top: &FittedLine, bottom: &FittedLine) -> SpanClass {
    let Some(top_hit) = intersect(line, top) else {
        return SpanClass::Ignore;
    };
    let Some(bottom_hit) = intersect(line, bottom) else {
        return SpanClass::Ignore;
    };
    let t_top = line.parameter(top_hit.x, top_hit.y);
    let t_bottom = line.parameter(bottom_hit.x, bottom_hit.y);
    let full_span = (t_bottom - t_top).abs();
    if full_span < 20.0 {
        return SpanClass::Ignore;
    }
    let (t_lo, t_hi) = if t_top < t_bottom {
        (t_top, t_bottom)
    } else {
        (t_bottom, t_top)
    };
    // Touchline pixels sit on the infinite extension of a penalty line, so they
    // must not count as part of that segment. A real goal line still has paint
    // almost all the way between the two touchlines.
    let mut inside: Vec<f64> = line
        .inliers
        .iter()
        .filter(|pixel| {
            top.distance(pixel.0, pixel.1) > 6.0 && bottom.distance(pixel.0, pixel.1) > 6.0
        })
        .map(|pixel| line.parameter(pixel.0, pixel.1))
        .filter(|t| *t >= t_lo - 4.0 && *t <= t_hi + 4.0)
        .collect();
    if inside.len() < 12 {
        return SpanClass::Ignore;
    }
    inside.sort_by(|a, b| a.total_cmp(b));
    let seg = inside[inside.len() - 1] - inside[0];
    let coverage = seg / full_span;
    let near_start = (inside[0] - t_lo).abs() < full_span * 0.14;
    let near_end = (t_hi - inside[inside.len() - 1]).abs() < full_span * 0.14;
    if coverage > 0.72 && near_start && near_end {
        SpanClass::Full
    } else if (0.30..0.78).contains(&coverage) && !(near_start && near_end) {
        SpanClass::Partial
    } else {
        SpanClass::Ignore
    }
}

fn identify_halfway<'a>(
    full: &[&'a FittedLine],
    top: &FittedLine,
    bottom: &FittedLine,
    image: &RgbImage,
) -> Option<&'a FittedLine> {
    if full.is_empty() {
        return None;
    }
    let mut best: Option<(&FittedLine, f32)> = None;
    for line in full {
        let score = circle_score(line, top, bottom, image);
        if best
            .map(|(_, best_score)| score > best_score)
            .unwrap_or(true)
        {
            best = Some((*line, score));
        }
    }
    let (best_line, best_score) = best?;
    // The circle only crosses the middle of the halfway line, so a strict
    // fraction of every sample stays low even when the circle is obvious.
    if best_score >= 0.18 || (full.len() <= 2 && best_score >= 0.05) {
        return Some(best_line);
    }
    if full.len() >= 3 {
        let mut ordered: Vec<&FittedLine> = full.to_vec();
        ordered.sort_by(|a, b| {
            let ax = intersect(a, top).map(|p| p.x).unwrap_or(a.mean_x);
            let bx = intersect(b, top).map(|p| p.x).unwrap_or(b.mean_x);
            ax.total_cmp(&bx)
        });
        return Some(ordered[ordered.len() / 2]);
    }
    None
}

fn circle_score(line: &FittedLine, top: &FittedLine, bottom: &FittedLine, image: &RgbImage) -> f32 {
    let Some(top_hit) = intersect(line, top) else {
        return 0.0;
    };
    let Some(bottom_hit) = intersect(line, bottom) else {
        return 0.0;
    };
    let samples = 18;
    let mut both_sides = 0;
    let span = (bottom_hit.x - top_hit.x).hypot(bottom_hit.y - top_hit.y);
    // The old 70 px cap only sees the circle on a small synthetic frame. On a
    // 720p broadcast the same 9.15 m radius is well over 100 px.
    let max_step = ((span * 0.72) as i32).clamp(70, 420);
    for i in 1..samples {
        let t = i as f64 / samples as f64;
        let x = top_hit.x + (bottom_hit.x - top_hit.x) * t;
        let y = top_hit.y + (bottom_hit.y - top_hit.y) * t;
        let origin = Point2D { x, y };
        // The first bright pixel is often a player. The circle is the nearest
        // thin ridge that matches on both sides of the halfway line.
        if symmetric_chord(image, origin, -line.dir_y, line.dir_x, 8.0, max_step as f64).is_some() {
            both_sides += 1;
        }
    }
    both_sides as f32 / (samples - 1) as f32
}

fn circle_agrees(image: &RgbImage, lines: &[FittedLine], homography: &Matrix3<f64>) -> bool {
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for y in 0..image.height() {
        for x in 0..image.width() {
            if !is_paint_ridge(image, x as i32, y as i32) {
                continue;
            }
            let px = x as f64;
            let py = y as f64;
            let near_line = lines.iter().any(|line| line.distance(px, py) < 3.5);
            if near_line {
                continue;
            }
            xs.push(px);
            ys.push(py);
        }
    }
    if xs.len() < 30 {
        return true;
    }
    let n = xs.len() as f64;
    let cx = xs.iter().sum::<f64>() / n;
    let cy = ys.iter().sum::<f64>() / n;
    let variance = xs
        .iter()
        .zip(ys.iter())
        .map(|(x, y)| (x - cx).powi(2) + (y - cy).powi(2))
        .sum::<f64>()
        / n;
    let diagonal = (image.width() as f64).hypot(image.height() as f64);
    // Scattered white pixels (shirts, boards) are not a centre circle.
    if variance.sqrt() > diagonal * 0.18 {
        return true;
    }
    let Some(center) = apply_inverse_approx(homography, PITCH_LENGTH / 2.0, PITCH_WIDTH / 2.0)
    else {
        return false;
    };
    (center.x - cx).hypot(center.y - cy) < diagonal * 0.12
}

fn apply_inverse_approx(homography: &Matrix3<f64>, x: f64, y: f64) -> Option<Point2D> {
    let inverse = homography.try_inverse()?;
    let p = inverse * nalgebra::Vector3::new(x, y, 1.0);
    if !p[2].is_finite() || p[2].abs() < 1e-9 {
        return None;
    }
    Some(Point2D {
        x: p[0] / p[2],
        y: p[1] / p[2],
    })
}

fn in_frame(point: Point2D, width: f64, height: f64, margin: f64) -> bool {
    point.x >= -margin
        && point.y >= -margin
        && point.x <= width + margin
        && point.y <= height + margin
}

fn score_correspondences(pitch_points: &[Point2D], count: usize, rmse: f64) -> f32 {
    if count < 4 || !rmse.is_finite() {
        return 0.0;
    }
    if max_triangle_area(pitch_points) < 200.0 {
        return 0.0;
    }
    let mut min_x = f64::MAX;
    let mut max_x = f64::MIN;
    let mut min_y = f64::MAX;
    let mut max_y = f64::MIN;
    for point in pitch_points {
        min_x = min_x.min(point.x);
        max_x = max_x.max(point.x);
        min_y = min_y.min(point.y);
        max_y = max_y.max(point.y);
    }
    let span_x = max_x - min_x;
    let span_y = max_y - min_y;
    // A centre-circle fit is only 18.3 m wide, but it runs the full 68 m between
    // the touchlines. A small cluster that is short in both directions is still rejected.
    let full_width_circle = span_x >= 15.0 && span_y >= 50.0;
    let wide_landmarks = span_x >= 20.0 && span_y >= 20.0;
    if !full_width_circle && !wide_landmarks {
        return 0.0;
    }
    let count_score = ((count as f32 - 3.0) / 4.0).clamp(0.0, 1.0);
    let error_score = (1.0 - rmse as f32 / 2.5).clamp(0.0, 1.0);
    let span_score = ((span_x / 45.0).min(1.0) * (span_y / 30.0).min(1.0)) as f32;
    (0.45 * error_score + 0.30 * count_score + 0.25 * span_score).clamp(0.0, 1.0)
}

fn max_triangle_area(points: &[Point2D]) -> f64 {
    let mut best = 0.0_f64;
    for i in 0..points.len() {
        for j in (i + 1)..points.len() {
            for k in (j + 1)..points.len() {
                let a = points[i];
                let b = points[j];
                let c = points[k];
                let area = ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)).abs() * 0.5;
                best = best.max(area);
            }
        }
    }
    best
}

fn reprojection_rmse(homography: &Matrix3<f64>, pairs: &[CalibrationCorrespondence]) -> f64 {
    if pairs.is_empty() {
        return f64::INFINITY;
    }
    let mut sum = 0.0;
    for pair in pairs {
        let p = homography * nalgebra::Vector3::new(pair.image.x, pair.image.y, 1.0);
        if !p[2].is_finite() || p[2].abs() < 1e-9 {
            return f64::INFINITY;
        }
        let x = p[0] / p[2];
        let y = p[1] / p[2];
        sum += (x - pair.pitch.x).hypot(y - pair.pitch.y);
    }
    sum / pairs.len() as f64
}

#[derive(Clone)]
struct FittedLine {
    theta: f64,
    rho: f64,
    dir_x: f64,
    dir_y: f64,
    inliers: Vec<(f64, f64)>,
    mean_x: f64,
    mean_y: f64,
    span: f64,
    min_t: f64,
    max_t: f64,
}

impl FittedLine {
    fn distance(&self, x: f64, y: f64) -> f64 {
        (x * self.theta.cos() + y * self.theta.sin() - self.rho).abs()
    }

    fn parameter(&self, x: f64, y: f64) -> f64 {
        x * self.dir_x + y * self.dir_y
    }

    fn point_at(&self, t: f64) -> Point2D {
        let cos = self.theta.cos();
        let sin = self.theta.sin();
        Point2D {
            x: self.rho * cos - t * sin,
            y: self.rho * sin + t * cos,
        }
    }
}

fn line_pixels(image: &RgbImage) -> Vec<(f64, f64)> {
    // Full HD frames are scanned on a 2px grid. Coordinates stay in the original
    // image so the homography still maps real pixels. Thin lines remain visible.
    let stride = if image.width() > 900 { 2 } else { 1 };
    let mut pixels = Vec::new();
    let mut y = 3u32;
    while y + 3 < image.height() {
        let mut x = 3u32;
        while x + 3 < image.width() {
            if is_paint_ridge(image, x as i32, y as i32) {
                pixels.push((x as f64, y as f64));
            }
            x += stride;
        }
        y += stride;
    }
    pixels
}

/// Broadcast white paint is a thin bright ridge, often slightly green from the
/// grass on either side. A flat colour gate misses it; a shirt is too wide to
/// be a ridge except at its edge.
fn is_paint_ridge(image: &RgbImage, x: i32, y: i32) -> bool {
    let width = image.width() as i32;
    let height = image.height() as i32;
    if x < 3 || y < 3 || x + 3 >= width || y + 3 >= height {
        return false;
    }
    let pixel = image.get_pixel(x as u32, y as u32).0;
    if !looks_like_paint(pixel) || !has_green_neighbor(image, x, y, 3) {
        return false;
    }
    let here = luma(pixel);
    let horiz = here > luma(image.get_pixel((x - 3) as u32, y as u32).0) + 12.0
        && here > luma(image.get_pixel((x + 3) as u32, y as u32).0) + 12.0;
    let vert = here > luma(image.get_pixel(x as u32, (y - 3) as u32).0) + 12.0
        && here > luma(image.get_pixel(x as u32, (y + 3) as u32).0) + 12.0;
    horiz || vert
}

fn looks_like_paint(pixel: [u8; 3]) -> bool {
    let r = pixel[0] as f64;
    let g = pixel[1] as f64;
    let b = pixel[2] as f64;
    let luma = (r + g + b) / 3.0;
    let chroma = (r - g).abs().max((g - b).abs()).max((r - b).abs());
    luma > 150.0 && chroma < 115.0 && b > 100.0 && !(r > g + 30.0 && r > b + 30.0)
}

fn luma(pixel: [u8; 3]) -> f64 {
    (pixel[0] as f64 + pixel[1] as f64 + pixel[2] as f64) / 3.0
}

fn has_green_neighbor(image: &RgbImage, x: i32, y: i32, radius: i32) -> bool {
    let width = image.width() as i32;
    let height = image.height() as i32;
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx == 0 && dy == 0 {
                continue;
            }
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || nx >= width || ny >= height {
                continue;
            }
            if is_pitch_green(image.get_pixel(nx as u32, ny as u32).0) {
                return true;
            }
        }
    }
    false
}

fn fit_hough_lines(pixels: &[(f64, f64)], width: u32, height: u32) -> Vec<FittedLine> {
    fit_hough_lines_threshold(pixels, width, height, 0, 16)
}

fn fit_hough_lines_threshold(
    pixels: &[(f64, f64)],
    width: u32,
    height: u32,
    min_votes: u32,
    max_lines: usize,
) -> Vec<FittedLine> {
    let diag = (width as f64).hypot(height as f64);
    let n_theta = 180usize;
    let rho_step = 1.0;
    let rho_min = -diag;
    let n_rho = ((2.0 * diag) / rho_step).ceil() as usize + 3;
    let mut bins = vec![0u32; n_theta * n_rho];

    for &(x, y) in pixels {
        for t in 0..n_theta {
            let theta = t as f64 * std::f64::consts::PI / n_theta as f64;
            let rho = x * theta.cos() + y * theta.sin();
            let rho_idx = ((rho - rho_min) / rho_step).round() as isize;
            if rho_idx < 0 || rho_idx >= n_rho as isize {
                continue;
            }
            bins[t * n_rho + rho_idx as usize] += 1;
        }
    }

    let max_votes = bins.iter().copied().max().unwrap_or(0);
    let threshold = if min_votes > 0 {
        min_votes
    } else {
        (max_votes / 10).max(28)
    };
    if max_votes < threshold.max(18) {
        return Vec::new();
    }

    let mut peaks = Vec::new();
    for t in 0..n_theta {
        for r in 0..n_rho {
            let votes = bins[t * n_rho + r];
            if votes < threshold {
                continue;
            }
            let mut local_max = true;
            for dt in -3..=3 {
                for dr in -6..=6 {
                    if dt == 0 && dr == 0 {
                        continue;
                    }
                    let nt = t as isize + dt;
                    let nr = r as isize + dr;
                    if nt < 0 || nr < 0 || nt >= n_theta as isize || nr >= n_rho as isize {
                        continue;
                    }
                    if bins[nt as usize * n_rho + nr as usize] > votes {
                        local_max = false;
                        break;
                    }
                }
                if !local_max {
                    break;
                }
            }
            if local_max {
                let theta = t as f64 * std::f64::consts::PI / n_theta as f64;
                let rho = rho_min + r as f64 * rho_step;
                peaks.push((votes, theta, rho));
            }
        }
    }
    peaks.sort_by(|a, b| b.0.cmp(&a.0));

    let mut accepted: Vec<(f64, f64)> = Vec::new();
    let mut lines = Vec::new();
    for &(_, theta, rho) in &peaks {
        let duplicate = accepted.iter().any(|&(other_theta, other_rho)| {
            angle_diff(theta, other_theta) < 6.0_f64.to_radians() && (rho - other_rho).abs() < 12.0
        });
        if duplicate {
            continue;
        }
        let Some(mut line) = line_from_peak(theta, rho, pixels) else {
            continue;
        };
        if let Some(refined) = line_from_peak(line.theta, line.rho, pixels) {
            line = refined;
        }
        if line.inliers.len() < 18 || line.span < 24.0 {
            continue;
        }
        accepted.push((line.theta, line.rho));
        lines.push(line);
        if lines.len() == max_lines {
            break;
        }
    }
    lines
}

fn angle_diff(a: f64, b: f64) -> f64 {
    let mut d = (a - b).abs() % std::f64::consts::PI;
    if d > std::f64::consts::PI / 2.0 {
        d = std::f64::consts::PI - d;
    }
    d
}

fn line_from_peak(theta: f64, rho: f64, pixels: &[(f64, f64)]) -> Option<FittedLine> {
    let cos = theta.cos();
    let sin = theta.sin();
    let inliers: Vec<(f64, f64)> = pixels
        .iter()
        .copied()
        .filter(|&(x, y)| (x * cos + y * sin - rho).abs() <= 3.2)
        .collect();
    if inliers.len() < 20 {
        return None;
    }
    let (theta, rho) = refine_line(&inliers);
    let cos = theta.cos();
    let sin = theta.sin();
    let inliers: Vec<(f64, f64)> = pixels
        .iter()
        .copied()
        .filter(|&(x, y)| (x * cos + y * sin - rho).abs() <= 3.2)
        .collect();
    if inliers.len() < 20 {
        return None;
    }
    let dir_x = -sin;
    let dir_y = cos;
    let mut min_t = f64::MAX;
    let mut max_t = f64::MIN;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    for &(x, y) in &inliers {
        let t = x * dir_x + y * dir_y;
        min_t = min_t.min(t);
        max_t = max_t.max(t);
        sum_x += x;
        sum_y += y;
    }
    let n = inliers.len() as f64;
    Some(FittedLine {
        theta,
        rho,
        dir_x,
        dir_y,
        mean_x: sum_x / n,
        mean_y: sum_y / n,
        span: max_t - min_t,
        min_t,
        max_t,
        inliers,
    })
}

fn refine_line(pixels: &[(f64, f64)]) -> (f64, f64) {
    let n = pixels.len() as f64;
    let mean_x = pixels.iter().map(|p| p.0).sum::<f64>() / n;
    let mean_y = pixels.iter().map(|p| p.1).sum::<f64>() / n;
    let mut xx = 0.0;
    let mut xy = 0.0;
    let mut yy = 0.0;
    for &(x, y) in pixels {
        let dx = x - mean_x;
        let dy = y - mean_y;
        xx += dx * dx;
        xy += dx * dy;
        yy += dy * dy;
    }
    // Major-axis direction of the inlier cloud. The normal is perpendicular to it.
    let direction = 0.5 * (2.0 * xy).atan2(xx - yy);
    let theta = direction + std::f64::consts::FRAC_PI_2;
    let rho = mean_x * theta.cos() + mean_y * theta.sin();
    (theta, rho)
}

fn touchlines<'a>(
    lines: &'a [FittedLine],
    image: &RgbImage,
) -> Option<(&'a FittedLine, &'a FittedLine)> {
    let width = image.width();
    let height = image.height();
    let min_span = width as f64 * 0.22;
    let mut horizontal: Vec<&FittedLine> = lines
        .iter()
        .filter(|line| line.dir_x.abs() > line.dir_y.abs() && line.span >= min_span)
        .collect();
    if horizontal.len() < 2 {
        return None;
    }
    horizontal.sort_by(|a, b| a.mean_y.total_cmp(&b.mean_y));

    // A centre-circle chord is horizontal too, but much shorter than a
    // touchline. Keep the long lines, then drop board edges that sit off the grass.
    let longest = horizontal
        .iter()
        .map(|line| line.span)
        .fold(0.0_f64, f64::max);
    // A near touchline can be partly hidden by players or the dugout, so it
    // is often shorter than the far line. Dropping it sent the frame back to
    // the grass outline.
    horizontal.retain(|line| line.span >= longest * 0.40 && line.span >= min_span);
    if horizontal.len() < 2 {
        return None;
    }

    // Advertising boards sit outside the grass. The painted touchline is the
    // long line that still has the pitch on its inward side. Taking the
    // outermost line used the board edge and stretched the mapped width.
    let grass = grass_vertical_span(image);
    let on_pitch: Vec<&FittedLine> = horizontal
        .iter()
        .copied()
        .filter(|line| touchline_on_grass(line, image, grass))
        .collect();
    let pool = if on_pitch.len() >= 2 {
        on_pitch
    } else {
        horizontal
    };
    let clustered = cluster_parallel_lines(&pool);
    let (top, bottom) = painted_touchline_pair(&clustered, image)?;
    if bottom.mean_y - top.mean_y < height as f64 * 0.22 {
        return None;
    }
    Some((top, bottom))
}

/// Boards can sit just outside the painted line, with green runoff between
/// them. The pitch line is the inner one of that close pair.
fn painted_touchline_pair<'a>(
    clustered: &[&'a FittedLine],
    image: &RgbImage,
) -> Option<(&'a FittedLine, &'a FittedLine)> {
    if clustered.len() < 2 {
        return None;
    }
    let mut top_idx = 0usize;
    let mut bottom_idx = clustered.len() - 1;
    let grass = grass_vertical_span(image);
    // A board can sit just outside the painted line. A penalty-box side can
    // sit a similar number of pixels inside the far touchline, but that side
    // is shorter than the touchline. Only the long inner line replaces a board.
    if clustered[1].mean_y - clustered[0].mean_y < 36.0
        && clustered[1].span >= clustered[0].span * 0.88
        && grass
            .map(|(top, _)| (clustered[0].mean_y - top).abs() < 16.0)
            .unwrap_or(false)
    {
        top_idx = 1;
    }
    if clustered[bottom_idx].mean_y - clustered[bottom_idx - 1].mean_y < 36.0
        && clustered[bottom_idx - 1].span >= clustered[bottom_idx].span * 0.88
        && grass
            .map(|(_, bottom)| (clustered[bottom_idx].mean_y - bottom).abs() < 16.0)
            .unwrap_or(false)
    {
        bottom_idx -= 1;
    }
    if bottom_idx <= top_idx {
        return None;
    }
    Some((clustered[top_idx], clustered[bottom_idx]))
}

/// If one touchline is missing, fit a line along the grass edge where a faint
/// painted line still sits. Boards above the grass are ignored.
fn recover_missing_touchline(image: &RgbImage, lines: &mut Vec<FittedLine>) {
    let Some((grass_top, grass_bottom)) = grass_vertical_span(image) else {
        return;
    };
    let long_horizontal = |line: &FittedLine| {
        line.dir_x.abs() > line.dir_y.abs() && line.span >= image.width() as f64 * 0.35
    };
    let has_top = lines
        .iter()
        .any(|line| long_horizontal(line) && (line.mean_y - grass_top).abs() < 28.0);
    let has_bottom = lines
        .iter()
        .any(|line| long_horizontal(line) && (line.mean_y - grass_bottom).abs() < 36.0);
    if !has_top {
        if let Some(line) = fit_grass_edge_line(image, grass_top, true) {
            lines.push(line);
        }
    }
    if !has_bottom {
        if let Some(line) = fit_grass_edge_line(image, grass_bottom, false) {
            lines.push(line);
        }
    }
}

fn fit_grass_edge_line(image: &RgbImage, edge_y: f64, top: bool) -> Option<FittedLine> {
    let mut points = Vec::new();
    let y0 = if top {
        (edge_y as i32 - 6).max(3)
    } else {
        (edge_y as i32 - 16).max(3)
    };
    let y1 = if top {
        (edge_y as i32 + 18).min(image.height() as i32 - 4)
    } else {
        (edge_y as i32 + 8).min(image.height() as i32 - 4)
    };
    let mut x = 8u32;
    while x + 8 < image.width() {
        let mut best: Option<(f64, f64)> = None;
        for y in y0..y1 {
            let pixel = image.get_pixel(x, y as u32).0;
            if !looks_like_dim_paint(pixel) {
                continue;
            }
            let inward = if top { y + 6 } else { y - 6 };
            if inward < 0 || inward >= image.height() as i32 {
                continue;
            }
            if !super::is_pitch_green(image.get_pixel(x, inward as u32).0) {
                continue;
            }
            let score = luma(pixel);
            if best
                .map(|(_, best_score)| score > best_score)
                .unwrap_or(true)
            {
                best = Some((y as f64, score));
            }
        }
        if let Some((y, _)) = best {
            points.push((x as f64, y));
        }
        x += 6;
    }
    if points.len() < 24 {
        return None;
    }
    line_from_points(&points)
}

/// Find penalty-box and goal diagonals that the bright-paint Hough pass missed.
///
/// On a wide broadcast the box front is often a dim ridge, slightly green from
/// the grass. Those pixels never reach the main vote threshold, which is set by
/// the long touchlines.
fn recover_inset_box_fronts(
    image: &RgbImage,
    lines: &mut Vec<FittedLine>,
    top: &FittedLine,
    bottom: &FittedLine,
    halfway: &FittedLine,
) {
    // Shadowed box fronts sit around luma 125, beside a goal line that the
    // bright pass already found. Follow that paint row by row instead of
    // asking Hough to pick a short front out of the whole frame.
    let guides: Vec<FittedLine> = lines
        .iter()
        .filter(|line| {
            let angle = line.dir_y.abs().atan2(line.dir_x.abs());
            if angle <= 16.0_f64.to_radians() || angle >= 74.0_f64.to_radians() {
                return false;
            }
            let Some((a, b)) = segment_ends(line) else {
                return false;
            };
            top.distance(a.x, a.y) < 16.0
                || top.distance(b.x, b.y) < 16.0
                || bottom.distance(a.x, a.y) < 16.0
                || bottom.distance(b.x, b.y) < 16.0
        })
        .cloned()
        .collect();
    let mut added = Vec::new();
    for guide in &guides {
        let Some(line) = follow_box_front(image, guide, top, bottom, halfway) else {
            continue;
        };
        let duplicate = lines.iter().chain(added.iter()).any(|existing| {
            angle_diff(existing.theta, line.theta) < 6.0_f64.to_radians()
                && (existing.rho - line.rho).abs() < 5.0
        });
        if !duplicate {
            added.push(line);
        }
    }
    lines.extend(added);
}

fn follow_box_front(
    image: &RgbImage,
    guide: &FittedLine,
    top: &FittedLine,
    bottom: &FittedLine,
    halfway: &FittedLine,
) -> Option<FittedLine> {
    let (a, b) = segment_ends(guide)?;
    let y0 = a.y.min(b.y).max(top.mean_y + 8.0).max(4.0);
    let y1 =
        a.y.max(b.y)
            .min(bottom.mean_y - 8.0)
            .min(image.height() as f64 - 5.0);
    if y1 - y0 < 36.0 {
        return None;
    }
    let toward_right = halfway.mean_x > guide.mean_x;
    let mut chain: Vec<(f64, f64)> = Vec::new();
    let mut current: Vec<(f64, f64)> = Vec::new();
    let mut prev_x: Option<f64> = None;
    let mut y = y0;
    while y <= y1 {
        let Some(goal) = line_x_at_y(guide, y) else {
            y += 2.0;
            continue;
        };
        let mut best: Option<(f64, f64)> = None;
        for step in 10..=72 {
            let x = if toward_right {
                goal + step as f64
            } else {
                goal - step as f64
            };
            if x < 4.0 || x + 4.0 >= image.width() as f64 {
                continue;
            }
            if !is_faint_paint_ridge(image, x.round() as i32, y.round() as i32) {
                continue;
            }
            // Prefer the ridge that continues the current chain. A stray mark
            // nearer the goal line should not pull the front off its line.
            let score = prev_x.map(|prev| (x - prev).abs()).unwrap_or(step as f64);
            if best
                .map(|(best_score, _)| score < best_score)
                .unwrap_or(true)
            {
                best = Some((score, x));
            }
        }
        if let Some((_, x)) = best {
            if prev_x.map(|prev| (x - prev).abs() > 8.0).unwrap_or(false) {
                if current.len() > chain.len() {
                    chain = current.clone();
                }
                current.clear();
            }
            current.push((x, y));
            prev_x = Some(x);
        }
        y += 2.0;
    }
    if current.len() > chain.len() {
        chain = current;
    }
    if chain.len() < 16 {
        return None;
    }
    let line = line_from_points_span(&chain, 36.0)?;
    let (upper, lower) = segment_ends(&line)?;
    if !penalty_ends_are_inset(upper, lower, top, bottom) {
        return None;
    }
    if (line.mean_x - halfway.mean_x).abs() + 8.0 >= (guide.mean_x - halfway.mean_x).abs() {
        return None;
    }
    Some(line)
}

fn line_x_at_y(line: &FittedLine, y: f64) -> Option<f64> {
    let cos = line.theta.cos();
    if cos.abs() < 0.15 {
        return None;
    }
    Some((line.rho - y * line.theta.sin()) / cos)
}

fn is_faint_paint_ridge(image: &RgbImage, x: i32, y: i32) -> bool {
    if x < 3 || y < 3 || x + 3 >= image.width() as i32 || y + 3 >= image.height() as i32 {
        return false;
    }
    let pixel = image.get_pixel(x as u32, y as u32).0;
    let here = luma(pixel);
    if here < 120.0 {
        return false;
    }
    let horiz = here > luma(image.get_pixel((x - 3) as u32, y as u32).0) + 5.0
        && here > luma(image.get_pixel((x + 3) as u32, y as u32).0) + 5.0;
    let vert = here > luma(image.get_pixel(x as u32, (y - 3) as u32).0) + 5.0
        && here > luma(image.get_pixel(x as u32, (y + 3) as u32).0) + 5.0;
    if !(horiz || vert) {
        return false;
    }
    has_green_neighbor(image, x, y, 5)
}

fn recover_dim_diagonals(image: &RgbImage, lines: &mut Vec<FittedLine>) {
    let pixels = dim_line_pixels(image);
    if pixels.len() < 24 {
        return;
    }
    let found = fit_hough_lines_threshold(&pixels, image.width(), image.height(), 18, 12);
    for line in found {
        let angle = line.dir_y.abs().atan2(line.dir_x.abs());
        if angle < 16.0_f64.to_radians() || angle > 74.0_f64.to_radians() {
            continue;
        }
        if line.span < 36.0 || line.inliers.len() < 16 {
            continue;
        }
        if !diagonal_on_grass(&line, image) {
            continue;
        }
        // A box front sits parallel to the goal line, often only a dozen
        // pixels away on a wide shot. A 14 px rho gate treated that front as
        // the same line and dropped it.
        let duplicate = lines.iter().any(|existing| {
            angle_diff(existing.theta, line.theta) < 6.0_f64.to_radians()
                && (existing.rho - line.rho).abs() < 8.0
        });
        if !duplicate {
            lines.push(line);
        }
    }
}

fn dim_line_pixels(image: &RgbImage) -> Vec<(f64, f64)> {
    let mut pixels = Vec::new();
    let mut y = 5u32;
    while y + 5 < image.height() {
        let mut x = 5u32;
        while x + 5 < image.width() {
            if is_dim_paint_ridge(image, x as i32, y as i32) {
                pixels.push((x as f64, y as f64));
            }
            x += 1;
        }
        y += 1;
    }
    pixels
}

fn is_dim_paint_ridge(image: &RgbImage, x: i32, y: i32) -> bool {
    let pixel = image.get_pixel(x as u32, y as u32).0;
    if !looks_like_dim_paint(pixel) {
        return false;
    }
    let here = luma(pixel);
    let horiz = here > luma(image.get_pixel((x - 4) as u32, y as u32).0) + 8.0
        && here > luma(image.get_pixel((x + 4) as u32, y as u32).0) + 8.0;
    let vert = here > luma(image.get_pixel(x as u32, (y - 4) as u32).0) + 8.0
        && here > luma(image.get_pixel(x as u32, (y + 4) as u32).0) + 8.0;
    if !(horiz || vert) {
        return false;
    }
    has_green_neighbor(image, x, y, 5)
}

fn diagonal_on_grass(line: &FittedLine, image: &RgbImage) -> bool {
    let mut grass = 0usize;
    let mut samples = 0usize;
    for i in 0..8 {
        let t = line.min_t + (line.max_t - line.min_t) * (i as f64 + 0.5) / 8.0;
        let point = line.point_at(t);
        let x = point.x.round() as i32;
        let y = point.y.round() as i32;
        if x < 1 || y < 1 || x + 1 >= image.width() as i32 || y + 1 >= image.height() as i32 {
            continue;
        }
        samples += 1;
        if has_green_neighbor(image, x, y, 4) {
            grass += 1;
        }
    }
    samples >= 4 && grass * 2 >= samples
}

fn looks_like_dim_paint(pixel: [u8; 3]) -> bool {
    let r = pixel[0] as f64;
    let g = pixel[1] as f64;
    let b = pixel[2] as f64;
    let luma = (r + g + b) / 3.0;
    let chroma = (r - g).abs().max((g - b).abs()).max((r - b).abs());
    luma > 128.0 && chroma < 120.0 && b > 80.0 && g + 8.0 >= r
}

fn line_from_points(points: &[(f64, f64)]) -> Option<FittedLine> {
    if points.len() < 18 {
        return None;
    }
    line_from_points_span(points, 80.0)
}

fn line_from_points_span(points: &[(f64, f64)], min_span: f64) -> Option<FittedLine> {
    if points.len() < 16 {
        return None;
    }
    let (theta, rho) = refine_line(points);
    let dir_x = -theta.sin();
    let dir_y = theta.cos();
    let mut min_t = f64::MAX;
    let mut max_t = f64::MIN;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    for &(x, y) in points {
        let t = x * dir_x + y * dir_y;
        min_t = min_t.min(t);
        max_t = max_t.max(t);
        sum_x += x;
        sum_y += y;
    }
    let n = points.len() as f64;
    let span = max_t - min_t;
    if span < min_span {
        return None;
    }
    Some(FittedLine {
        theta,
        rho,
        dir_x,
        dir_y,
        mean_x: sum_x / n,
        mean_y: sum_y / n,
        span,
        min_t,
        max_t,
        inliers: points.to_vec(),
    })
}

/// Nearby parallel fits of the same painted line. Keep the one with more inliers.
fn cluster_parallel_lines<'a>(lines: &[&'a FittedLine]) -> Vec<&'a FittedLine> {
    let mut ordered = lines.to_vec();
    ordered.sort_by(|a, b| a.mean_y.total_cmp(&b.mean_y));
    let mut kept: Vec<&FittedLine> = Vec::new();
    for line in ordered {
        if let Some(last) = kept.last_mut() {
            if (line.mean_y - last.mean_y).abs() < 8.0 {
                if line.inliers.len() > last.inliers.len() {
                    *last = line;
                }
                continue;
            }
        }
        kept.push(line);
    }
    kept
}

fn grass_vertical_span(image: &RgbImage) -> Option<(f64, f64)> {
    let width = image.width() as usize;
    let height = image.height() as usize;
    let min_green = (width as f32 * 0.18) as usize;
    let mut top = None;
    let mut bottom = None;
    for y in 0..height {
        let green = (0..width)
            .filter(|&x| super::is_pitch_green(image.get_pixel(x as u32, y as u32).0))
            .count();
        if green >= min_green {
            top.get_or_insert(y as f64);
            bottom = Some(y as f64);
        }
    }
    match (top, bottom) {
        (Some(top), Some(bottom)) if bottom > top + 8.0 => Some((top, bottom)),
        _ => None,
    }
}

fn touchline_on_grass(line: &FittedLine, image: &RgbImage, grass: Option<(f64, f64)>) -> bool {
    if let Some((top, bottom)) = grass {
        let slack = (image.height() as f64 * 0.03).max(6.0);
        if line.mean_y < top - slack || line.mean_y > bottom + slack {
            return false;
        }
    }
    let mut inward = 0usize;
    let mut samples = 0usize;
    let steps = 16;
    for i in 0..steps {
        // The ends of a touchline can leave the grass in a perspective view.
        // Score the middle of the line, where the pitch is actually under it.
        let frac = 0.2 + 0.6 * (i as f64 + 0.5) / steps as f64;
        let t = line.min_t + (line.max_t - line.min_t) * frac;
        let point = line.point_at(t);
        // Step toward the middle of the picture. The pitch is on that side of
        // a touchline.
        let iy = (point.y
            + if point.y < image.height() as f64 * 0.5 {
                7.0
            } else {
                -7.0
            })
        .round() as i32;
        let ix = point.x.round() as i32;
        if ix < 0 || iy < 0 || ix >= image.width() as i32 || iy >= image.height() as i32 {
            continue;
        }
        samples += 1;
        if super::is_pitch_green(image.get_pixel(ix as u32, iy as u32).0) {
            inward += 1;
        }
    }
    samples >= 6 && inward * 2 >= samples
}

fn angle_between(a: &FittedLine, b: &FittedLine) -> f64 {
    let dot = (a.dir_x * b.dir_x + a.dir_y * b.dir_y)
        .abs()
        .clamp(0.0, 1.0);
    dot.acos()
}

fn intersect(a: &FittedLine, b: &FittedLine) -> Option<Point2D> {
    let c1 = a.theta.cos();
    let s1 = a.theta.sin();
    let c2 = b.theta.cos();
    let s2 = b.theta.sin();
    let det = c1 * s2 - s1 * c2;
    if det.abs() < 1e-6 {
        return None;
    }
    let x = (a.rho * s2 - b.rho * s1) / det;
    let y = (c1 * b.rho - c2 * a.rho) / det;
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    Some(Point2D { x, y })
}

/// Pick four named landmarks for the editable slots, preferring a spread across the pitch.
pub(crate) fn display_slots(
    pairs: &[CalibrationCorrespondence],
) -> (
    [Option<Point2D>; 4],
    [PitchReferencePoint; 4],
    Option<[Point2D; 4]>,
) {
    let priority = [
        PitchReferencePoint::CenterLineTop,
        PitchReferencePoint::CenterLineBottom,
        PitchReferencePoint::LeftPenaltyAreaTopRight,
        PitchReferencePoint::LeftPenaltyAreaBottomRight,
        PitchReferencePoint::RightPenaltyAreaTopLeft,
        PitchReferencePoint::RightPenaltyAreaBottomLeft,
        PitchReferencePoint::TopLeftCorner,
        PitchReferencePoint::TopRightCorner,
        PitchReferencePoint::BottomRightCorner,
        PitchReferencePoint::BottomLeftCorner,
        PitchReferencePoint::CenterCircleLeft,
        PitchReferencePoint::CenterCircleRight,
        PitchReferencePoint::CenterCircleTop,
        PitchReferencePoint::CenterCircleBottom,
        PitchReferencePoint::CenterSpot,
        PitchReferencePoint::LeftPenaltySpot,
        PitchReferencePoint::RightPenaltySpot,
    ];

    let mut chosen = Vec::new();
    for landmark in priority {
        if chosen.len() == 4 {
            break;
        }
        let pitch = landmark.pitch_point();
        if let Some(pair) = pairs.iter().find(|pair| {
            (pair.pitch.x - pitch.x).abs() < 0.35 && (pair.pitch.y - pitch.y).abs() < 0.35
        }) {
            chosen.push((pair.image, landmark, pair.pitch));
        }
    }

    if chosen.len() < 4 {
        for pair in pairs {
            if chosen.len() == 4 {
                break;
            }
            let already = chosen.iter().any(|(_, _, pitch)| {
                (pitch.x - pair.pitch.x).abs() < 0.2 && (pitch.y - pair.pitch.y).abs() < 0.2
            });
            if already {
                continue;
            }
            let landmark = priority
                .into_iter()
                .min_by(|a, b| {
                    let da = {
                        let p = a.pitch_point();
                        (p.x - pair.pitch.x).hypot(p.y - pair.pitch.y)
                    };
                    let db = {
                        let p = b.pitch_point();
                        (p.x - pair.pitch.x).hypot(p.y - pair.pitch.y)
                    };
                    da.total_cmp(&db)
                })
                .unwrap_or(PitchReferencePoint::CenterSpot);
            chosen.push((pair.image, landmark, pair.pitch));
        }
    }

    let mut image_points = [None; 4];
    let mut reference_points = [
        PitchReferencePoint::TopLeftCorner,
        PitchReferencePoint::TopRightCorner,
        PitchReferencePoint::BottomRightCorner,
        PitchReferencePoint::BottomLeftCorner,
    ];
    let mut explicit = [Point2D { x: 0.0, y: 0.0 }; 4];
    let mut needs_explicit = false;
    for (i, (image, landmark, pitch)) in chosen.into_iter().take(4).enumerate() {
        image_points[i] = Some(image);
        reference_points[i] = landmark;
        explicit[i] = pitch;
        let named = landmark.pitch_point();
        if (named.x - pitch.x).abs() > 0.35 || (named.y - pitch.y).abs() > 0.35 {
            needs_explicit = true;
        }
    }
    let explicit_pitch_points =
        if image_points.iter().all(|point| point.is_some()) && needs_explicit {
            Some(explicit)
        } else {
            None
        };
    (image_points, reference_points, explicit_pitch_points)
}

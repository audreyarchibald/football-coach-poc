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

    let lines = fit_hough_lines(&pixels, image.width(), image.height());
    if lines.len() < 3 {
        return empty;
    }

    let Some((top, bottom)) = touchlines(&lines, image.width(), image.height()) else {
        return empty;
    };

    let transverse: Vec<&FittedLine> = lines
        .iter()
        .filter(|line| angle_between(line, top) > 35.0_f64.to_radians())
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
    add_penalty_corners(
        &partial,
        &lines,
        top,
        bottom,
        halfway_x,
        penalty_top,
        penalty_bottom,
        &mut pairs,
    );

    // A view of the halfway line and centre circle has only two intersections
    // until the circle's known 9.15 m radius supplies the off-axis points.
    // A fit that already has penalty or goal landmarks is left unchanged.
    let mut uses_center_circle = false;
    if pairs.len() < 4 {
        if let Some(extra) = center_circle_landmarks(image, halfway, top, bottom) {
            pairs.extend(extra);
            uses_center_circle = true;
        }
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

    let rmse = reprojection_rmse(&homography, &pairs);
    let mut confidence = score_correspondences(&dst, pairs.len(), rmse);
    if !circle_agrees(image, &lines, &homography) {
        confidence *= 0.4;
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
    let mut hits: Vec<(f64, f64)> = Vec::new();
    let mut t = t_lo + span * 0.12;
    while t < t_hi - span * 0.12 {
        let origin = halfway.point_at(t);
        if let Some((_, _, chord)) = symmetric_chord(image, origin, dir_x, dir_y, 8.0, max_step) {
            hits.push((t, chord));
        }
        t += 3.0;
    }
    // Players make isolated long chords. The circle is the run of them nearest
    // the middle of the two touchlines.
    let t_mid = (t_lo + t_hi) * 0.5;
    let mut runs: Vec<Vec<(f64, f64)>> = Vec::new();
    for hit in hits {
        if runs
            .last()
            .and_then(|run| run.last())
            .map(|(prev, _)| hit.0 - prev <= 18.0)
            .unwrap_or(false)
        {
            runs.last_mut().unwrap().push(hit);
        } else {
            runs.push(vec![hit]);
        }
    }
    let best_peak = runs
        .iter()
        .map(|run| run.iter().map(|(_, chord)| *chord).fold(0.0, f64::max))
        .fold(0.0, f64::max);
    let chosen = runs
        .into_iter()
        .filter(|run| run.len() >= 3)
        .filter(|run| {
            let peak = run.iter().map(|(_, chord)| *chord).fold(0.0, f64::max);
            let median = run[run.len() / 2].0;
            peak >= best_peak * 0.7 && peak >= 40.0 && (median - t_mid).abs() <= span * 0.22
        })
        .min_by(|a, b| {
            let da = (a[a.len() / 2].0 - t_mid).abs();
            let db = (b[b.len() / 2].0 - t_mid).abs();
            da.total_cmp(&db)
        });
    let Some(run) = chosen else {
        log::debug!("centre circle: no central chord run, span {span:.0}");
        return None;
    };
    let (t_peak, best_score) = run
        .iter()
        .copied()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();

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
    let (left, right, _) = symmetric_chord(image, center, dir_x, dir_y, 8.0, max_step)?;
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
    let one = farthest_thin_crossing(image, origin, dir_x, dir_y, min_step, max_step)?;
    let other = farthest_thin_crossing(image, origin, -dir_x, -dir_y, min_step, max_step)?;
    let d_one = (one.x - origin.x).hypot(one.y - origin.y);
    let d_other = (other.x - origin.x).hypot(other.y - origin.y);
    let ratio = d_one.min(d_other) / d_one.max(d_other);
    if ratio < 0.55 || d_one.max(d_other) < 12.0 {
        return None;
    }
    let (left, right) = if one.x <= other.x {
        (one, other)
    } else {
        (other, one)
    };
    Some((left, right, d_one.min(d_other)))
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
        match symmetric_chord(image, origin, dir_x, dir_y, 4.0, max_step) {
            Some((_, _, chord)) if chord >= 6.0 && chord <= peak * 1.25 => last = t,
            _ => break,
        }
    }
    last
}

fn farthest_thin_crossing(
    image: &RgbImage,
    origin: Point2D,
    dx: f64,
    dy: f64,
    min_step: f64,
    max_step: f64,
) -> Option<Point2D> {
    let norm = (dx * dx + dy * dy).sqrt().max(1e-6);
    let dx = dx / norm;
    let dy = dy / norm;
    let width = image.width() as i32;
    let height = image.height() as i32;
    let mut best: Option<(f64, Point2D)> = None;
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
                best = Some((
                    mid,
                    Point2D {
                        x: origin.x + dx * mid,
                        y: origin.y + dy * mid,
                    },
                ));
            }
            step += run.max(1.0);
            continue;
        }
        step += 1.0;
    }
    best.map(|(_, point)| point)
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

fn add_penalty_corners(
    partial: &[&FittedLine],
    all_lines: &[FittedLine],
    top: &FittedLine,
    bottom: &FittedLine,
    halfway_x: f64,
    penalty_top: f64,
    penalty_bottom: f64,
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
    left.sort_by(|a, b| b.span.total_cmp(&a.span));
    right.sort_by(|a, b| b.span.total_cmp(&a.span));

    if let Some(line) = left.first() {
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
    if let Some(line) = right.first() {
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
    // Reject segments that run into a touchline: those are goal lines, not boxes.
    let touch_gap = 8.0;
    if top_end.y <= top.mean_y + touch_gap || bottom_end.y >= bottom.mean_y - touch_gap {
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

#[derive(Clone, Copy, PartialEq, Eq)]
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
    if best_score >= 0.18 || (full.len() == 1 && best_score >= 0.05) {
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
        // The first bright pixel is often a player. The circle is the far thin ridge.
        let left =
            farthest_thin_crossing(image, origin, -line.dir_y, line.dir_x, 8.0, max_step as f64);
        let right =
            farthest_thin_crossing(image, origin, line.dir_y, -line.dir_x, 8.0, max_step as f64);
        if let (Some(left), Some(right)) = (left, right) {
            let d_left = (left.x - x).hypot(left.y - y);
            let d_right = (right.x - x).hypot(right.y - y);
            let ratio = d_left.min(d_right) / d_left.max(d_right);
            if ratio > 0.55 && d_left > 8.0 && d_left < max_step as f64 {
                both_sides += 1;
            }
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
    if max_votes < 25 {
        return Vec::new();
    }
    let threshold = (max_votes / 10).max(28);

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
        if lines.len() == 16 {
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
    width: u32,
    height: u32,
) -> Option<(&'a FittedLine, &'a FittedLine)> {
    let min_span = width as f64 * 0.22;
    let mut horizontal: Vec<&FittedLine> = lines
        .iter()
        .filter(|line| line.dir_x.abs() > line.dir_y.abs() && line.span >= min_span)
        .collect();
    if horizontal.len() < 2 {
        return None;
    }
    horizontal.sort_by(|a, b| a.mean_y.total_cmp(&b.mean_y));
    let top = horizontal[0];
    let bottom = horizontal[horizontal.len() - 1];
    if bottom.mean_y - top.mean_y < height as f64 * 0.22 {
        return None;
    }
    Some((top, bottom))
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

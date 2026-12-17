//! Jersey-colour team classification.
//!
//! Outfield players are clustered in CIE Lab (a perceptual colour space).
//! Grass-green pixels are dropped before that. Each track keeps one label for
//! the whole clip, chosen by a majority vote of its frame samples. A colour
//! that matches neither kit is a goalkeeper when the player stays in a
//! penalty area, and a referee otherwise.

use crate::pitch_mapping::{PENALTY_AREA_DEPTH, PITCH_LENGTH};
use image::RgbImage;
use std::collections::HashMap;

/// Which group a track belongs to after jersey-colour clustering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum JerseyClass {
    /// Cooler / less-red of the two kit clusters. Mapped to Team A by the caller.
    TeamA,
    /// Warmer / redder of the two kit clusters. Mapped to Team B by the caller.
    TeamB,
    /// Different kit, and the player spends the clip in a penalty area.
    Goalkeeper,
    /// Different kit, and the player is not camped in a goal.
    Referee,
}

/// One torso-colour observation for a track. Several of these per track are
/// voted together; classification is not decided frame by frame.
#[derive(Debug, Clone, Copy)]
pub struct JerseySample {
    pub track_id: u32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    /// Pitch x in metres along the length, if known.
    /// Used only to tell a goalkeeper from a referee.
    pub pitch_x: Option<f64>,
}

#[derive(Clone, Copy)]
struct Lab {
    l: f32,
    a: f32,
    b: f32,
}

impl Lab {
    fn dist(self, other: Self) -> f32 {
        let dl = self.l - other.l;
        let da = self.a - other.a;
        let db = self.b - other.b;
        (dl * dl + da * da + db * db).sqrt()
    }

    fn add(self, other: Self) -> Self {
        Self {
            l: self.l + other.l,
            a: self.a + other.a,
            b: self.b + other.b,
        }
    }

    fn scale(self, factor: f32) -> Self {
        Self {
            l: self.l * factor,
            a: self.a * factor,
            b: self.b * factor,
        }
    }
}

/// Same-kit shades (sun, shadow, compression) sit inside this radius.
/// A second kit is chosen from points outside it, so one referee cannot
/// become a cluster centre just by being far away.
const NEIGHBOR_RADIUS: f32 = 26.0;
/// Two centroids closer than this are one kit, not two teams.
const MIN_TEAM_SEPARATION: f32 = 18.0;
/// A colour needs at least this many tracks before it counts as a team.
/// A lone goalkeeper or referee therefore cannot become "the other team".
const MIN_TEAM_TRACKS: usize = 2;

/// True for saturated green pixels typical of the pitch.
pub fn is_grass_pixel(r: f32, g: f32, b: f32) -> bool {
    let r = r.clamp(0.0, 1.0);
    let g = g.clamp(0.0, 1.0);
    let b = b.clamp(0.0, 1.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    if max < 0.12 || delta < 0.08 {
        return false;
    }
    let sat = delta / max;
    if sat < 0.15 {
        return false;
    }
    let hue = if max == r {
        let mut h = 60.0 * (((g - b) / delta) % 6.0);
        if h < 0.0 {
            h += 360.0;
        }
        h
    } else if max == g {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };
    // Pitch green sits well below a floodlit shirt. A neon or lime kit is the
    // jersey, and dropping it leaves that side with no colour of its own.
    let lightness = (max + min) * 0.5;
    (70.0..=165.0).contains(&hue) && g >= r && g >= b && lightness < 0.56
}

/// Average non-grass pixels in Lab and return sRGB plus HSV saturation.
/// `None` when fewer than 13 usable pixels remain.
pub fn average_jersey_rgb(pixels: &[(f32, f32, f32)]) -> Option<(f32, f32, f32, f32)> {
    let mut sum = Lab {
        l: 0.0,
        a: 0.0,
        b: 0.0,
    };
    let mut count = 0u32;
    for &(r, g, b) in pixels {
        if !r.is_finite() || !g.is_finite() || !b.is_finite() {
            continue;
        }
        if is_grass_pixel(r, g, b) {
            continue;
        }
        sum = sum.add(rgb_to_lab(r, g, b));
        count += 1;
    }
    if count < 13 {
        return None;
    }
    let mean = sum.scale(1.0 / count as f32);
    let (r, g, b) = lab_to_rgb(mean);
    Some((r, g, b, saturation(r, g, b)))
}

/// Mean torso colour inside a person box, ignoring grass. `None` when too few pixels remain.
pub fn jersey_rgb_from_image(
    image: &RgbImage,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
) -> Option<(f32, f32, f32, f32)> {
    let width = image.width() as i32;
    let height = image.height() as i32;
    let left = x1.floor() as i32;
    let right = x2.ceil() as i32;
    let top = y1.floor() as i32;
    let bottom = y2.ceil() as i32;
    if right <= left || bottom <= top {
        return None;
    }

    let jersey_top = top + ((bottom - top) as f32 * 0.18) as i32;
    let jersey_bottom = top + ((bottom - top) as f32 * 0.52) as i32;
    let jersey_left = left + ((right - left) as f32 * 0.18) as i32;
    let jersey_right = right - ((right - left) as f32 * 0.18) as i32;

    let mut pixels = Vec::new();
    for y in jersey_top.max(0)..jersey_bottom.min(height) {
        for x in jersey_left.max(0)..jersey_right.min(width) {
            let pixel = image.get_pixel(x as u32, y as u32).0;
            pixels.push((
                pixel[0] as f32 / 255.0,
                pixel[1] as f32 / 255.0,
                pixel[2] as f32 / 255.0,
            ));
        }
    }
    average_jersey_rgb(&pixels)
}

/// Cluster tracks by jersey colour. One label per track id.
///
/// A track whose frames vote for both kits in similar numbers is left out of the map.
/// That is an identity mix-up, not a third shirt, and guessing the louder colour paints
/// the wrong team on the player.
pub fn classify_jersey_samples(samples: &[JerseySample]) -> HashMap<u32, JerseyClass> {
    let mut grouped: HashMap<u32, Vec<JerseySample>> = HashMap::new();
    for sample in samples {
        if !sample.r.is_finite() || !sample.g.is_finite() || !sample.b.is_finite() {
            continue;
        }
        if is_grass_pixel(sample.r, sample.g, sample.b) {
            continue;
        }
        grouped.entry(sample.track_id).or_default().push(*sample);
    }

    let mut prototypes = Vec::with_capacity(grouped.len());
    for (track_id, observations) in &grouped {
        if observations.is_empty() {
            continue;
        }
        prototypes.push(Prototype::from_observations(*track_id, observations));
    }
    prototypes.sort_by_key(|prototype| prototype.track_id);

    let Some((cent_a, cent_b, threshold)) = cluster_two_teams(&prototypes) else {
        return HashMap::new();
    };

    let mut roles = HashMap::with_capacity(prototypes.len());
    for prototype in &prototypes {
        let observations = &grouped[&prototype.track_id];
        if let Some(class) = vote_track(observations, cent_a, cent_b, threshold, prototype) {
            roles.insert(prototype.track_id, class);
        }
    }

    demote_singleton_teams(&mut roles, &prototypes);
    roles
}

struct Prototype {
    track_id: u32,
    lab: Lab,
    r: f32,
    g: f32,
    b: f32,
    sat: f32,
    pitch_x: Option<f64>,
}

impl Prototype {
    fn from_observations(track_id: u32, observations: &[JerseySample]) -> Self {
        let labs: Vec<Lab> = observations
            .iter()
            .map(|sample| rgb_to_lab(sample.r, sample.g, sample.b))
            .collect();
        let lab = median_lab(&labs);
        let (r, g, b) = lab_to_rgb(lab);
        let sat = observations
            .iter()
            .map(|sample| saturation(sample.r, sample.g, sample.b))
            .sum::<f32>()
            / observations.len() as f32;
        let pitch_xs: Vec<f64> = observations
            .iter()
            .filter_map(|sample| sample.pitch_x)
            .collect();
        let pitch_x = if pitch_xs.is_empty() {
            None
        } else {
            Some(pitch_xs.iter().sum::<f64>() / pitch_xs.len() as f64)
        };
        Self {
            track_id,
            lab,
            r,
            g,
            b,
            sat,
            pitch_x,
        }
    }
}

fn vote_track(
    observations: &[JerseySample],
    cent_a: Lab,
    cent_b: Lab,
    threshold: f32,
    prototype: &Prototype,
) -> Option<JerseyClass> {
    let mut votes_a = 0usize;
    let mut votes_b = 0usize;
    let mut votes_out = 0usize;
    for sample in observations {
        let lab = rgb_to_lab(sample.r, sample.g, sample.b);
        match nearest_team(lab, cent_a, cent_b, threshold) {
            Some(JerseyClass::TeamA) => votes_a += 1,
            Some(JerseyClass::TeamB) => votes_b += 1,
            _ => votes_out += 1,
        }
    }

    // Both kits on one track, in similar amounts: the id followed two players.
    // Leaving it unassigned is safer than painting the louder shirt on both.
    let team_votes = votes_a + votes_b;
    let minority = votes_a.min(votes_b);
    if minority >= 2 && minority * 5 >= team_votes * 2 {
        return None;
    }

    if votes_a > votes_b && votes_a >= votes_out {
        Some(JerseyClass::TeamA)
    } else if votes_b > votes_a && votes_b >= votes_out {
        Some(JerseyClass::TeamB)
    } else if votes_a == votes_b && votes_a > votes_out {
        Some(
            nearest_team(prototype.lab, cent_a, cent_b, threshold)
                .unwrap_or_else(|| outlier_role(prototype)),
        )
    } else if votes_out > votes_a && votes_out > votes_b {
        Some(outlier_role(prototype))
    } else {
        Some(
            nearest_team(prototype.lab, cent_a, cent_b, threshold)
                .unwrap_or_else(|| outlier_role(prototype)),
        )
    }
}

fn nearest_team(lab: Lab, cent_a: Lab, cent_b: Lab, threshold: f32) -> Option<JerseyClass> {
    let dist_a = lab.dist(cent_a);
    let dist_b = lab.dist(cent_b);
    let (dist, class) = if dist_a <= dist_b {
        (dist_a, JerseyClass::TeamA)
    } else {
        (dist_b, JerseyClass::TeamB)
    };
    (dist <= threshold).then_some(class)
}

fn outlier_role(prototype: &Prototype) -> JerseyClass {
    if let Some(x) = prototype.pitch_x {
        let in_goal = x <= PENALTY_AREA_DEPTH || x >= PITCH_LENGTH - PENALTY_AREA_DEPTH;
        if in_goal {
            return JerseyClass::Goalkeeper;
        }
        return JerseyClass::Referee;
    }
    if prototype.sat < 0.22 {
        JerseyClass::Referee
    } else {
        JerseyClass::Goalkeeper
    }
}

fn demote_singleton_teams(roles: &mut HashMap<u32, JerseyClass>, prototypes: &[Prototype]) {
    for class in [JerseyClass::TeamA, JerseyClass::TeamB] {
        let members: Vec<u32> = roles
            .iter()
            .filter_map(|(id, role)| (*role == class).then_some(*id))
            .collect();
        if members.len() >= MIN_TEAM_TRACKS {
            continue;
        }
        for id in members {
            let prototype = prototypes.iter().find(|prototype| prototype.track_id == id);
            let replacement = prototype.map(outlier_role).unwrap_or(JerseyClass::Referee);
            roles.insert(id, replacement);
        }
    }
}

fn cluster_two_teams(prototypes: &[Prototype]) -> Option<(Lab, Lab, f32)> {
    if prototypes.len() < 2 {
        return None;
    }
    let points: Vec<Lab> = prototypes.iter().map(|prototype| prototype.lab).collect();
    let densities: Vec<usize> = points
        .iter()
        .map(|point| {
            points
                .iter()
                .filter(|other| point.dist(**other) <= NEIGHBOR_RADIUS)
                .count()
        })
        .collect();

    let seed1 =
        (0..points.len()).max_by(|&i, &j| densities[i].cmp(&densities[j]).then(j.cmp(&i)))?;

    let in_first: Vec<bool> = points
        .iter()
        .map(|point| points[seed1].dist(*point) <= NEIGHBOR_RADIUS)
        .collect();

    let seed2 = (0..points.len())
        .filter(|&index| !in_first[index])
        .max_by(|&i, &j| {
            densities[i]
                .cmp(&densities[j])
                .then_with(|| {
                    points[seed1]
                        .dist(points[i])
                        .total_cmp(&points[seed1].dist(points[j]))
                })
                .then(j.cmp(&i))
        })
        .or_else(|| {
            (0..points.len())
                .filter(|&index| index != seed1)
                .max_by(|&i, &j| {
                    points[seed1]
                        .dist(points[i])
                        .total_cmp(&points[seed1].dist(points[j]))
                })
        })?;

    let mut cent1 = points[seed1];
    let mut cent2 = points[seed2];
    for _ in 0..20 {
        let (count1, count2, sum1, sum2) = accum_means(&points, cent1, cent2, f32::MAX);
        if count1 == 0.0 || count2 == 0.0 {
            break;
        }
        let next1 = sum1.scale(1.0 / count1);
        let next2 = sum2.scale(1.0 / count2);
        let settled = next1.dist(cent1) < 0.05 && next2.dist(cent2) < 0.05;
        cent1 = next1;
        cent2 = next2;
        if settled {
            break;
        }
    }

    for _ in 0..6 {
        let separation = cent1.dist(cent2);
        if separation < MIN_TEAM_SEPARATION {
            return None;
        }
        let threshold = outlier_threshold(separation);
        let (count1, count2, sum1, sum2) = accum_means(&points, cent1, cent2, threshold);
        if count1 < 1.0 || count2 < 1.0 {
            break;
        }
        cent1 = sum1.scale(1.0 / count1);
        cent2 = sum2.scale(1.0 / count2);
    }

    let separation = cent1.dist(cent2);
    if separation < MIN_TEAM_SEPARATION {
        return None;
    }
    let threshold = outlier_threshold(separation);

    let (team_a, team_b) = label_centroids(prototypes, cent1, cent2, threshold)?;
    Some((team_a, team_b, threshold))
}

fn accum_means(points: &[Lab], cent1: Lab, cent2: Lab, threshold: f32) -> (f32, f32, Lab, Lab) {
    let mut count1 = 0.0f32;
    let mut count2 = 0.0f32;
    let mut sum1 = Lab {
        l: 0.0,
        a: 0.0,
        b: 0.0,
    };
    let mut sum2 = Lab {
        l: 0.0,
        a: 0.0,
        b: 0.0,
    };
    for point in points {
        let dist1 = point.dist(cent1);
        let dist2 = point.dist(cent2);
        let (dist, nearer_first) = if dist1 <= dist2 {
            (dist1, true)
        } else {
            (dist2, false)
        };
        if dist > threshold {
            continue;
        }
        if nearer_first {
            sum1 = sum1.add(*point);
            count1 += 1.0;
        } else {
            sum2 = sum2.add(*point);
            count2 += 1.0;
        }
    }
    (count1, count2, sum1, sum2)
}

fn outlier_threshold(separation: f32) -> f32 {
    (separation * 0.40).clamp(22.0, 36.0)
}

/// Team A is the less-red cluster, Team B the redder one, so the labels
/// stay put when the same kits are seen again.
fn label_centroids(
    prototypes: &[Prototype],
    cent1: Lab,
    cent2: Lab,
    threshold: f32,
) -> Option<(Lab, Lab)> {
    let mut score1 = 0.0f32;
    let mut n1 = 0.0f32;
    let mut score2 = 0.0f32;
    let mut n2 = 0.0f32;
    for prototype in prototypes {
        let dist1 = prototype.lab.dist(cent1);
        let dist2 = prototype.lab.dist(cent2);
        let (dist, nearer_first) = if dist1 <= dist2 {
            (dist1, true)
        } else {
            (dist2, false)
        };
        if dist > threshold {
            continue;
        }
        let score = prototype.r - prototype.b;
        if nearer_first {
            score1 += score;
            n1 += 1.0;
        } else {
            score2 += score;
            n2 += 1.0;
        }
    }
    // A colour seen on only one track can still be a centroid (the referee
    // grabbed the second seed). Singleton teams are demoted afterwards.
    if n1 < 1.0 || n2 < 1.0 {
        return None;
    }
    let mean1 = score1 / n1;
    let mean2 = score2 / n2;
    if mean1 <= mean2 {
        Some((cent1, cent2))
    } else {
        Some((cent2, cent1))
    }
}

fn median_lab(labs: &[Lab]) -> Lab {
    Lab {
        l: median(labs.iter().map(|lab| lab.l).collect()),
        a: median(labs.iter().map(|lab| lab.a).collect()),
        b: median(labs.iter().map(|lab| lab.b).collect()),
    }
}

fn median(mut values: Vec<f32>) -> f32 {
    values.sort_by(|left, right| left.total_cmp(right));
    let n = values.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    }
}

fn saturation(r: f32, g: f32, b: f32) -> f32 {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    if max > 0.0 {
        (max - min) / max
    } else {
        0.0
    }
}

fn srgb_to_linear(channel: f32) -> f32 {
    let channel = channel.clamp(0.0, 1.0);
    if channel <= 0.04045 {
        channel / 12.92
    } else {
        ((channel + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(channel: f32) -> f32 {
    let channel = channel.clamp(0.0, 1.0);
    if channel <= 0.0031308 {
        12.92 * channel
    } else {
        1.055 * channel.powf(1.0 / 2.4) - 0.055
    }
}

fn rgb_to_lab(r: f32, g: f32, b: f32) -> Lab {
    let r = srgb_to_linear(r);
    let g = srgb_to_linear(g);
    let b = srgb_to_linear(b);
    let x = (r * 0.4124564 + g * 0.3575761 + b * 0.1804375) / 0.95047;
    let y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750;
    let z = (r * 0.0193339 + g * 0.119_192 + b * 0.9503041) / 1.08883;
    let fx = lab_pivot(x);
    let fy = lab_pivot(y);
    let fz = lab_pivot(z);
    Lab {
        l: 116.0 * fy - 16.0,
        a: 500.0 * (fx - fy),
        b: 200.0 * (fy - fz),
    }
}

fn lab_to_rgb(lab: Lab) -> (f32, f32, f32) {
    let fy = (lab.l + 16.0) / 116.0;
    let fx = lab.a / 500.0 + fy;
    let fz = fy - lab.b / 200.0;
    let x = lab_pivot_inv(fx) * 0.95047;
    let y = lab_pivot_inv(fy);
    let z = lab_pivot_inv(fz) * 1.08883;
    let r = x * 3.2404542 + y * -1.5371385 + z * -0.4985314;
    let g = x * -0.969_266 + y * 1.8760108 + z * 0.0415560;
    let b = x * 0.0556434 + y * -0.2040259 + z * 1.0572252;
    (linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b))
}

fn lab_pivot(t: f32) -> f32 {
    let delta = 6.0 / 29.0;
    if t > delta * delta * delta {
        t.powf(1.0 / 3.0)
    } else {
        t / (3.0 * delta * delta) + 4.0 / 29.0
    }
}

fn lab_pivot_inv(t: f32) -> f32 {
    let delta = 6.0 / 29.0;
    if t > delta {
        t * t * t
    } else {
        3.0 * delta * delta * (t - 4.0 / 29.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(id: u32, rgb: (f32, f32, f32), x: f64) -> JerseySample {
        JerseySample {
            track_id: id,
            r: rgb.0,
            g: rgb.1,
            b: rgb.2,
            pitch_x: Some(x),
        }
    }

    fn team_of(roles: &HashMap<u32, JerseyClass>, id: u32) -> JerseyClass {
        let class = roles.get(&id).copied().unwrap_or_else(|| {
            panic!("track {id} was not classified");
        });
        assert!(
            matches!(class, JerseyClass::TeamA | JerseyClass::TeamB),
            "track {id} should be an outfield team, got {class:?}"
        );
        class
    }

    #[test]
    fn uneven_teams_keep_their_sizes_and_referee_is_separate() {
        // 8 red shirts (including one at 90m, past 82% of a 105m pitch),
        // 3 blue shirts, 1 black referee at midfield.
        // The old half-cut would force 6 and 6 and could flip the advanced
        // red shirt onto the other team.
        let reds = [
            (0.80, 0.05, 0.08),
            (0.84, 0.07, 0.10),
            (0.88, 0.09, 0.11),
            (0.90, 0.06, 0.09),
            (0.82, 0.10, 0.12),
            (0.86, 0.04, 0.07),
            (0.87, 0.08, 0.10),
            (0.83, 0.07, 0.08),
        ];
        let blues = [(0.06, 0.14, 0.78), (0.08, 0.18, 0.84), (0.05, 0.12, 0.75)];
        let mut samples = Vec::new();
        for (i, rgb) in reds.iter().enumerate() {
            let x = 20.0 + i as f64 * 10.0; // id 8 sits at 90m
            samples.push(sample(i as u32 + 1, *rgb, x));
        }
        for (i, rgb) in blues.iter().enumerate() {
            samples.push(sample(100 + i as u32, *rgb, 25.0 + i as f64 * 12.0));
        }
        samples.push(sample(200, (0.05, 0.05, 0.05), 52.0));

        let roles = classify_jersey_samples(&samples);
        let red_team = team_of(&roles, 1);
        for id in 1..=8 {
            assert_eq!(roles.get(&id).copied(), Some(red_team), "red track {id}");
        }
        let blue_team = team_of(&roles, 100);
        assert_ne!(red_team, blue_team);
        for id in 100..103 {
            assert_eq!(roles.get(&id).copied(), Some(blue_team), "blue track {id}");
        }
        assert_eq!(roles.get(&200).copied(), Some(JerseyClass::Referee));
        assert_eq!(roles.len(), 12);
    }

    #[test]
    fn majority_frame_vote_beats_a_few_wrong_colours() {
        let mut samples = Vec::new();
        for id in 1..=6 {
            samples.push(sample(id, (0.86, 0.07, 0.09), 40.0));
        }
        for id in 7..=10 {
            samples.push(sample(id, (0.07, 0.16, 0.82), 60.0));
        }
        // Five red frames and two blue frames on the same track.
        for _ in 0..5 {
            samples.push(sample(11, (0.86, 0.07, 0.09), 45.0));
        }
        for _ in 0..2 {
            samples.push(sample(11, (0.07, 0.16, 0.82), 45.0));
        }

        let roles = classify_jersey_samples(&samples);
        let red_team = team_of(&roles, 1);
        assert_eq!(roles.get(&11).copied(), Some(red_team));
        let blue_team = team_of(&roles, 7);
        assert_ne!(red_team, blue_team);
    }

    #[test]
    fn goalkeeper_in_the_goal_is_not_forced_onto_a_team() {
        let mut samples = Vec::new();
        for id in 1..=6 {
            samples.push(sample(id, (0.86, 0.07, 0.09), 40.0));
        }
        for id in 7..=11 {
            samples.push(sample(id, (0.07, 0.16, 0.82), 70.0));
        }
        samples.push(sample(50, (0.95, 0.82, 0.08), 3.0));
        samples.push(sample(51, (0.04, 0.04, 0.04), 52.5));

        let roles = classify_jersey_samples(&samples);
        assert_eq!(roles.get(&50).copied(), Some(JerseyClass::Goalkeeper));
        assert_eq!(roles.get(&51).copied(), Some(JerseyClass::Referee));
        let outfield = roles
            .values()
            .filter(|role| matches!(role, JerseyClass::TeamA | JerseyClass::TeamB))
            .count();
        assert_eq!(outfield, 11);
    }

    #[test]
    fn lone_referee_does_not_erase_the_only_kit() {
        let mut samples = Vec::new();
        for id in 1..=6 {
            samples.push(sample(id, (0.86, 0.07, 0.09), 40.0));
        }
        samples.push(sample(7, (0.04, 0.04, 0.04), 52.0));

        let roles = classify_jersey_samples(&samples);
        let red_team = team_of(&roles, 1);
        for id in 1..=6 {
            assert_eq!(roles.get(&id).copied(), Some(red_team));
        }
        assert_eq!(roles.get(&7).copied(), Some(JerseyClass::Referee));
        let second_team = match red_team {
            JerseyClass::TeamA => JerseyClass::TeamB,
            JerseyClass::TeamB => JerseyClass::TeamA,
            other => other,
        };
        assert!(!roles.values().any(|role| *role == second_team));
    }

    #[test]
    fn grass_frames_do_not_vote() {
        let mut samples = Vec::new();
        for id in 1..=5 {
            samples.push(sample(id, (0.86, 0.07, 0.09), 40.0));
        }
        for id in 6..=9 {
            samples.push(sample(id, (0.07, 0.16, 0.82), 60.0));
        }
        for _ in 0..4 {
            samples.push(sample(10, (0.20, 0.55, 0.15), 42.0));
        }
        for _ in 0..3 {
            samples.push(sample(10, (0.86, 0.07, 0.09), 42.0));
        }

        let roles = classify_jersey_samples(&samples);
        assert_eq!(roles.get(&10).copied(), Some(team_of(&roles, 1)));
    }

    #[test]
    fn grass_green_pixels_are_ignored() {
        assert!(is_grass_pixel(0.22, 0.55, 0.16));
        assert!(!is_grass_pixel(0.86, 0.07, 0.09));
        assert!(!is_grass_pixel(0.95, 0.82, 0.08));
        assert!(!is_grass_pixel(0.93, 0.93, 0.93));
        // A lime shirt is brighter than the pitch and has to stay a jersey.
        assert!(!is_grass_pixel(0.55, 0.90, 0.48));
    }

    #[test]
    fn a_lime_shirt_is_its_own_team() {
        let pixels = vec![(0.55, 0.90, 0.48); 40];
        let (r, g, b, _) = average_jersey_rgb(&pixels).expect("lime shirt should keep its colour");
        assert!(
            g > r + 0.2 && g > b,
            "lime crop became {r:.2},{g:.2},{b:.2}"
        );

        let mut samples = Vec::new();
        for id in 1..=6 {
            samples.push(sample(id, (0.86, 0.86, 0.84), 40.0));
        }
        for id in 7..=11 {
            samples.push(sample(id, (0.55, 0.90, 0.48), 55.0));
        }
        let roles = classify_jersey_samples(&samples);
        let white = team_of(&roles, 1);
        let lime = team_of(&roles, 7);
        assert_ne!(white, lime);
        for id in 7..=11 {
            assert_eq!(roles.get(&id).copied(), Some(lime));
        }
    }

    #[test]
    fn torso_average_skips_grass() {
        let mut pixels = vec![(0.20, 0.55, 0.15); 40];
        pixels.extend(std::iter::repeat_n((0.86, 0.07, 0.09), 20));
        let (r, g, b, _) = average_jersey_rgb(&pixels).expect("red jersey pixels should remain");
        assert!(r > 0.7, "red channel {r} was pulled toward the grass");
        assert!(r > g && r > b);
    }

    #[test]
    fn all_grass_crop_has_no_jersey_colour() {
        let pixels = vec![(0.20, 0.55, 0.15); 30];
        assert!(average_jersey_rgb(&pixels).is_none());
    }

    #[test]
    fn a_light_shirt_is_not_given_the_red_team() {
        let mut samples = Vec::new();
        for id in 1..=6 {
            samples.push(sample(id, (0.86, 0.07, 0.09), 40.0));
        }
        for id in 7..=10 {
            samples.push(sample(id, (0.07, 0.16, 0.82), 60.0));
        }
        samples.push(sample(30, (0.92, 0.91, 0.88), 48.0));

        let roles = classify_jersey_samples(&samples);
        let red = team_of(&roles, 1);
        assert_ne!(roles.get(&30).copied(), Some(red));
        assert!(
            matches!(
                roles.get(&30).copied(),
                Some(JerseyClass::Referee) | Some(JerseyClass::Goalkeeper) | None
            ),
            "light shirt landed on a team: {:?}",
            roles.get(&30)
        );
    }

    #[test]
    fn mixed_kit_votes_stay_unassigned() {
        let mut samples = Vec::new();
        for id in 1..=6 {
            samples.push(sample(id, (0.86, 0.07, 0.09), 40.0));
        }
        for id in 7..=10 {
            samples.push(sample(id, (0.07, 0.16, 0.82), 60.0));
        }
        for _ in 0..3 {
            samples.push(sample(50, (0.86, 0.07, 0.09), 45.0));
            samples.push(sample(50, (0.07, 0.16, 0.82), 45.0));
        }

        let roles = classify_jersey_samples(&samples);
        assert!(
            roles.get(&50).is_none(),
            "a track voting for both kits should stay unassigned, got {:?}",
            roles.get(&50)
        );
        assert_eq!(team_of(&roles, 1), team_of(&roles, 6));
        assert_ne!(team_of(&roles, 1), team_of(&roles, 7));
    }
}

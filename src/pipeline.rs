// pipeline.rs — The analysis path behind Run Analysis, without a window.
//
// Loading a clip, trimming to tactical wide shots, detecting, tracking, and
// computing coach metrics all live here so a headless run uses the same steps
// as the button.

use crate::detection::config::DetectorConfig;
use crate::detection::yolo::YoloDetector;
use crate::detection::{is_person_class, FrameDetections};
use crate::metrics::team_color::jersey_rgb_from_image;
use crate::metrics::ClipMetrics;
use crate::pitch_awareness::{
    detection_sample_indices, expand_sampled_frame_indices, filter_pitch_indices,
    infer_scene_awareness, is_tactical_wide_shot, prefer_manual_calibration, PitchTrimSuggestion,
    SceneAwareness,
};
use crate::pitch_mapping::{CalibrationMode, HomographyCalibration, PitchMapper};
use crate::tactical_insights::TacticalInsight;
use crate::tracker::JerseyColour;
use crate::tracker::TrackingResult;
use crate::video_processor::{FrameAccess, VideoFrame};
use std::path::Path;

/// What the analysis thread used to send to the window, in the same order.
pub enum PipelineEvent {
    DetectionProgress(f32),
    DetectorReady {
        input_size: u32,
        conf_threshold: f32,
        ball_conf_threshold: f32,
        summary: String,
    },
    Scene(SceneAwareness),
    Detections(Vec<FrameDetections>),
    Tracker,
    Tracking(TrackingResult),
    Mapper(PitchMapper),
    ComputingMetrics,
    Metrics(ClipMetrics),
    GeneratingInsights,
    Insights(Vec<TacticalInsight>),
}

/// Coach-facing result of one clip. The same values are also emitted as events
/// so the window can update while the run is still going.
pub struct LoadedClipAnalysis {
    pub detections: Vec<FrameDetections>,
    pub tracking: TrackingResult,
    pub metrics: ClipMetrics,
    pub insights: Vec<TacticalInsight>,
    pub mapper: PitchMapper,
    pub calibration: HomographyCalibration,
    pub pretrim_frames: usize,
    pub analysed_frames: usize,
    pub detector_summary: String,
}

/// Run detection, tracking, and metrics on frames that are already decoded.
///
/// `frames` is the selected range, as Run Analysis receives it. Auto-trim is
/// the default in the window (`use_trimmed_segments`). Calibration is the one
/// computed when the clip was loaded; a missing fit is tried again here.
pub fn analyse_loaded_frames<F>(
    frames: &[VideoFrame],
    fps: f64,
    model_path: &Path,
    detector_config: DetectorConfig,
    calibration: HomographyCalibration,
    use_trimmed_segments: bool,
    trim_suggestion: Option<PitchTrimSuggestion>,
    on_event: F,
) -> Result<LoadedClipAnalysis, String>
where
    F: FnMut(PipelineEvent),
{
    analyse_frames(
        frames,
        fps,
        model_path,
        detector_config,
        calibration,
        use_trimmed_segments,
        trim_suggestion,
        on_event,
    )
}

/// Same analysis as [`analyse_loaded_frames`], reading frames from any store.
pub fn analyse_frames<Frames, F>(
    frames: &Frames,
    fps: f64,
    model_path: &Path,
    mut detector_config: DetectorConfig,
    calibration: HomographyCalibration,
    use_trimmed_segments: bool,
    trim_suggestion: Option<PitchTrimSuggestion>,
    mut on_event: F,
) -> Result<LoadedClipAnalysis, String>
where
    Frames: FrameAccess + ?Sized,
    F: FnMut(PipelineEvent),
{
    if frames.is_empty() {
        return Err("No analysis range selected. Load a video first.".into());
    }

    on_event(PipelineEvent::DetectionProgress(0.0));

    let mut detector = YoloDetector::new(model_path, &detector_config)
        .map_err(|error| format!("Model load failed: {error}"))?;
    detector_config = detector.config().clone();
    on_event(PipelineEvent::DetectorReady {
        input_size: detector_config.input_size,
        conf_threshold: detector_config.conf_threshold,
        ball_conf_threshold: detector_config.ball_conf_threshold,
        summary: format!(
            "{} {}",
            crate::detection::config::describe_detector(&detector_config, Some(model_path)),
            detector.note()
        ),
    });
    let detector_summary = format!(
        "{} {}",
        crate::detection::config::describe_detector(detector.config(), Some(model_path)),
        detector.note()
    );

    let scene = frames.with_frame(0, infer_scene_awareness);
    let pretrim_indices = if use_trimmed_segments {
        if let Some(trim) = trim_suggestion {
            let enabled_segments: Vec<_> = trim
                .segments
                .into_iter()
                .filter(|segment| segment.enabled)
                .collect();
            if !enabled_segments.is_empty() {
                let mut kept = Vec::new();
                for segment in enabled_segments {
                    kept.extend(segment.start_idx..=segment.end_idx);
                }
                kept
            } else if let Some(scene) = scene.as_ref() {
                on_event(PipelineEvent::Scene(scene.clone()));
                filter_pitch_indices(frames, scene, 0.42)
            } else {
                (0..frames.len()).collect()
            }
        } else if let Some(scene) = scene.as_ref() {
            on_event(PipelineEvent::Scene(scene.clone()));
            filter_pitch_indices(frames, scene, 0.42)
        } else {
            (0..frames.len()).collect()
        }
    } else {
        (0..frames.len()).collect()
    };

    if pretrim_indices.is_empty() {
        return Err("No pitch-visible frames detected in the selected range.".into());
    }

    let sampled_local = detection_sample_indices(pretrim_indices.len(), 6);
    let mut sampled_detections = Vec::with_capacity(sampled_local.len());
    for (sample_i, &local_idx) in sampled_local.iter().enumerate() {
        let source_idx = pretrim_indices[local_idx];
        let dets = frames
            .with_frame(source_idx, |frame| detector.detect_frame(frame))
            .map_err(|error| format!("Detection failed: {error}"))?;
        sampled_detections.push(dets);
        on_event(PipelineEvent::DetectionProgress(
            (sample_i + 1) as f32 / sampled_local.len().max(1) as f32 * 0.35,
        ));
    }

    let sampled_keep_indices: Vec<usize> = sampled_local
        .iter()
        .enumerate()
        .filter_map(|(i, &local_idx)| {
            let source_idx = pretrim_indices[local_idx];
            let keep = frames.with_frame(source_idx, |frame| {
                let scene = infer_scene_awareness(frame);
                is_tactical_wide_shot(frame, scene.as_ref(), sampled_detections.get(i), 0.52)
            });
            keep.then_some(i * 6)
        })
        .collect();

    let expanded_indices =
        expand_sampled_frame_indices(&sampled_keep_indices, pretrim_indices.len(), 3);
    let analysis_indices: Vec<usize> = if expanded_indices.is_empty() {
        pretrim_indices
            .iter()
            .copied()
            .filter(|&source_idx| {
                frames.with_frame(source_idx, |frame| {
                    let scene = infer_scene_awareness(frame);
                    scene.as_ref().map(|scene| scene.confidence).unwrap_or(0.0) >= 0.55
                })
            })
            .collect()
    } else {
        expanded_indices
            .into_iter()
            .filter_map(|idx| pretrim_indices.get(idx).copied())
            .collect()
    };

    if analysis_indices.is_empty() {
        return Err(
            "Trim kept no tactical wide shots. Widen the trim or disable auto-trim.".into(),
        );
    }

    let analysis_frames = IndexFrames {
        inner: frames,
        indices: &analysis_indices,
    };

    let mut detections = Vec::with_capacity(analysis_indices.len());
    for (i, &source_idx) in analysis_indices.iter().enumerate() {
        let dets = frames
            .with_frame(source_idx, |frame| detector.detect_frame(frame))
            .map_err(|error| format!("Detection failed: {error}"))?;
        detections.push(dets);
        on_event(PipelineEvent::DetectionProgress(
            0.35 + (i + 1) as f32 / analysis_indices.len().max(1) as f32 * 0.65,
        ));
    }
    on_event(PipelineEvent::Detections(detections.clone()));

    on_event(PipelineEvent::Tracker);
    let mut tracker = crate::tracker::bytetrack::ByteTracker::with_params(18, 3, 0.25);
    tracker.set_score_thresholds(
        detector.config().conf_threshold,
        detector.config().ball_conf_threshold,
    );
    let colours = person_jersey_colours(&analysis_frames, &detections);
    let tracking_result = tracker.track_all_coloured(&detections, &colours);
    on_event(PipelineEvent::Tracking(tracking_result.clone()));

    let effective_calibration =
        if calibration.mode == CalibrationMode::Manual && calibration.is_ready() {
            calibration
        } else if calibration.is_ready() {
            calibration
        } else {
            let automatic = crate::pitch_awareness::auto_calibrate_frames(frames)
                .map(|auto| auto.calibration)
                .unwrap_or_default();
            prefer_manual_calibration(&calibration, automatic)
        };

    on_event(PipelineEvent::ComputingMetrics);
    let mut mapper =
        PitchMapper::from_calibration(effective_calibration.clone()).map_err(|error| {
            format!("Pitch calibration failed: {error}. Adjust the selected landmarks.")
        })?;
    if effective_calibration.mode != CalibrationMode::Manual {
        let fitted =
            crate::pitch_awareness::frame_calibrations(&analysis_frames, &effective_calibration);
        log::info!(
            "Per-frame pitch maps: {} own fits, {} mapped of {} analysed frames",
            fitted.own_fits,
            fitted.maps.len(),
            analysis_frames.len()
        );
        mapper.set_own_frame_fits(fitted.own_fits);
        mapper.attach_frame_calibrations(fitted.maps);
    }
    on_event(PipelineEvent::Mapper(mapper.clone()));

    let metrics =
        crate::metrics::compute_all_metrics(&tracking_result, &mapper, fps, &analysis_frames);
    on_event(PipelineEvent::Metrics(metrics.clone()));

    on_event(PipelineEvent::GeneratingInsights);
    let insights = crate::tactical_insights::generate_insights(&metrics);
    on_event(PipelineEvent::Insights(insights.clone()));

    let pretrim_len = pretrim_indices.len();
    let analysed_frames = analysis_indices.len();
    Ok(LoadedClipAnalysis {
        detections,
        tracking: tracking_result,
        metrics,
        insights,
        mapper,
        calibration: effective_calibration,
        pretrim_frames: pretrim_len,
        analysed_frames,
        detector_summary,
    })
}

/// Frames gathered by index from a parent store. Used for the analysed subset
/// after trim, so jersey colour and per-frame pitch fits see the same order as
/// the old cloned `analysis_frames` vector.
struct IndexFrames<'a, F: FrameAccess + ?Sized> {
    inner: &'a F,
    indices: &'a [usize],
}

impl<F: FrameAccess + ?Sized> FrameAccess for IndexFrames<'_, F> {
    fn len(&self) -> usize {
        self.indices.len()
    }

    fn timestamp_secs(&self, index: usize) -> f64 {
        self.inner.timestamp_secs(self.indices[index])
    }

    fn source_index(&self, index: usize) -> u64 {
        self.inner.source_index(self.indices[index])
    }

    fn with_frame<R>(&self, index: usize, visit: impl FnOnce(&VideoFrame) -> R) -> R {
        self.inner.with_frame(self.indices[index], visit)
    }
}

fn person_jersey_colours(
    frames: &(impl FrameAccess + ?Sized),
    detections: &[FrameDetections],
) -> Vec<Vec<Option<JerseyColour>>> {
    detections
        .iter()
        .enumerate()
        .map(|(index, frame_detections)| {
            frames.with_frame(index, |frame| {
                frame_detections
                    .detections
                    .iter()
                    .map(|detection| {
                        if !is_person_class(detection.class_id) {
                            return None;
                        }
                        jersey_rgb_from_image(
                            &frame.image,
                            detection.bbox.x1,
                            detection.bbox.y1,
                            detection.bbox.x2,
                            detection.bbox.y2,
                        )
                        .map(|(r, g, b, _)| JerseyColour { r, g, b })
                    })
                    .collect()
            })
        })
        .collect()
}

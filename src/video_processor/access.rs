// video_processor/access.rs — Indexed access to decoded frames.
//
// Analysis and playback used to require every RGB frame in one slice. The
// same algorithms now ask for one frame at a time, so a long clip can live
// on disk with only a small cache in memory.

use super::VideoFrame;

/// A clip, or a selected range of one, that can return any frame by index.
pub trait FrameAccess {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn timestamp_secs(&self, index: usize) -> f64;

    fn source_index(&self, index: usize) -> u64;

    /// Visit one frame. Disk-backed stores load it into a bounded cache first.
    fn with_frame<R>(&self, index: usize, visit: impl FnOnce(&VideoFrame) -> R) -> R;

    fn cloned_frame(&self, index: usize) -> VideoFrame {
        self.with_frame(index, Clone::clone)
    }
}

impl FrameAccess for [VideoFrame] {
    fn len(&self) -> usize {
        <[VideoFrame]>::len(self)
    }

    fn timestamp_secs(&self, index: usize) -> f64 {
        self[index].timestamp_secs
    }

    fn source_index(&self, index: usize) -> u64 {
        self[index].index
    }

    fn with_frame<R>(&self, index: usize, visit: impl FnOnce(&VideoFrame) -> R) -> R {
        visit(&self[index])
    }
}

impl<T: FrameAccess + ?Sized> FrameAccess for std::sync::Arc<T> {
    fn len(&self) -> usize {
        (**self).len()
    }

    fn timestamp_secs(&self, index: usize) -> f64 {
        (**self).timestamp_secs(index)
    }

    fn source_index(&self, index: usize) -> u64 {
        (**self).source_index(index)
    }

    fn with_frame<R>(&self, index: usize, visit: impl FnOnce(&VideoFrame) -> R) -> R {
        (**self).with_frame(index, visit)
    }

    fn cloned_frame(&self, index: usize) -> VideoFrame {
        (**self).cloned_frame(index)
    }
}

impl FrameAccess for Vec<VideoFrame> {
    fn len(&self) -> usize {
        Vec::len(self)
    }

    fn timestamp_secs(&self, index: usize) -> f64 {
        self[index].timestamp_secs
    }

    fn source_index(&self, index: usize) -> u64 {
        self[index].index
    }

    fn with_frame<R>(&self, index: usize, visit: impl FnOnce(&VideoFrame) -> R) -> R {
        visit(&self[index])
    }
}

/// A contiguous index range that keeps the caller's frame numbering.
///
/// Run Analysis works on the marked start/end. Indices inside the range stay
/// 0-based relative to that selection, matching the old `frames[start..=end]`
/// copy, without duplicating the pixels.
pub struct FrameRange<'a, F: FrameAccess + ?Sized> {
    inner: &'a F,
    start: usize,
    end: usize,
}

impl<'a, F: FrameAccess + ?Sized> FrameRange<'a, F> {
    pub fn new(inner: &'a F, start: usize, end: usize) -> Self {
        assert!(start <= end, "frame range start must be <= end");
        assert!(end < inner.len(), "frame range end is past the clip");
        Self { inner, start, end }
    }
}

impl<F: FrameAccess + ?Sized> FrameAccess for FrameRange<'_, F> {
    fn len(&self) -> usize {
        self.end - self.start + 1
    }

    fn timestamp_secs(&self, index: usize) -> f64 {
        self.inner.timestamp_secs(self.start + index)
    }

    fn source_index(&self, index: usize) -> u64 {
        self.inner.source_index(self.start + index)
    }

    fn with_frame<R>(&self, index: usize, visit: impl FnOnce(&VideoFrame) -> R) -> R {
        self.inner.with_frame(self.start + index, visit)
    }
}

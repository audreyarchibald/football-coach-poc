// video_processor/store.rs — Lossless frame cache with a bounded RAM footprint.
//
// Loading a clip writes each RGB frame to a temporary packed file and keeps
// only timestamps plus a small LRU of decoded images. Playback, trim, and
// analysis read frames back by index, so a clip longer than the old 3,000
// frame cap no longer has to fit in memory.

use super::decoder;
use super::{FrameAccess, VideoFrame, VideoInfo};
use anyhow::{anyhow, Context, Result};
use image::RgbImage;
use log::info;
use parking_lot::Mutex;
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// How many decoded RGB frames stay in memory. Neighbour checks in the
/// per-frame pitch fit look at most 12 frames away, so this covers playback
/// and analysis without growing with clip length.
pub const DEFAULT_FRAME_CACHE: usize = 32;

static STORE_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
struct FrameMeta {
    index: u64,
    timestamp_secs: f64,
}

enum Backend {
    Empty,
    Memory(Vec<VideoFrame>),
    Disk {
        path: PathBuf,
        dir: PathBuf,
        width: u32,
        height: u32,
        frame_bytes: usize,
    },
}

struct Cache {
    capacity: usize,
    order: VecDeque<usize>,
    frames: HashMap<usize, Arc<VideoFrame>>,
}

impl Cache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            order: VecDeque::new(),
            frames: HashMap::new(),
        }
    }

    fn get(&mut self, index: usize) -> Option<Arc<VideoFrame>> {
        let frame = self.frames.get(&index).cloned()?;
        if let Some(pos) = self.order.iter().position(|cached| *cached == index) {
            self.order.remove(pos);
        }
        self.order.push_back(index);
        Some(frame)
    }

    fn insert(&mut self, index: usize, frame: Arc<VideoFrame>) {
        if self.frames.contains_key(&index) {
            if let Some(pos) = self.order.iter().position(|cached| *cached == index) {
                self.order.remove(pos);
            }
        } else if self.frames.len() >= self.capacity {
            if let Some(old) = self.order.pop_front() {
                self.frames.remove(&old);
            }
        }
        self.frames.insert(index, frame);
        self.order.push_back(index);
    }

    fn len(&self) -> usize {
        self.frames.len()
    }
}

/// Decoded clip whose pixels are either in a small in-memory list (live watch)
/// or in a temporary lossless file (loaded video).
pub struct FrameStore {
    info: VideoInfo,
    frames: Vec<FrameMeta>,
    backend: Backend,
    cache: Mutex<Cache>,
    file: Mutex<Option<File>>,
}

impl FrameStore {
    pub fn empty() -> Self {
        Self {
            info: VideoInfo {
                width: 0,
                height: 0,
                fps: 0.0,
                total_frames: 0,
                duration_secs: 0.0,
                path: String::new(),
            },
            frames: Vec::new(),
            backend: Backend::Empty,
            cache: Mutex::new(Cache::new(DEFAULT_FRAME_CACHE)),
            file: Mutex::new(None),
        }
    }

    /// Decode a video into a temporary RGB cache. `max_frames` is optional;
    /// the default is the whole file.
    pub fn open_video(path: &Path, max_frames: Option<u64>) -> Result<Self> {
        Self::open_video_with_cache(path, max_frames, DEFAULT_FRAME_CACHE)
    }

    pub fn open_video_with_cache(
        path: &Path,
        max_frames: Option<u64>,
        cache_capacity: usize,
    ) -> Result<Self> {
        cleanup_stale_caches();
        let info = decoder::probe(path)?;
        let frame_bytes = (info.width as usize)
            .checked_mul(info.height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| anyhow!("Frame size overflow"))?;
        if frame_bytes == 0 {
            return Err(anyhow!("Video has empty frames"));
        }

        let dir = temp_store_dir()?;
        match Self::write_video_cache(
            path,
            max_frames,
            cache_capacity,
            info,
            frame_bytes,
            dir.clone(),
        ) {
            Ok(store) => Ok(store),
            Err(error) => {
                let _ = fs::remove_dir_all(&dir);
                Err(error)
            }
        }
    }

    fn write_video_cache(
        path: &Path,
        max_frames: Option<u64>,
        cache_capacity: usize,
        info: VideoInfo,
        frame_bytes: usize,
        dir: PathBuf,
    ) -> Result<Self> {
        let packed = dir.join("frames.rgb");
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .read(true)
            .truncate(true)
            .open(&packed)
            .with_context(|| format!("Failed to create frame cache {}", packed.display()))?;
        let mut file = BufWriter::new(file);

        let mut frames = Vec::new();
        decoder::decode_each(path, max_frames, |frame| {
            if frame.image.width() != info.width || frame.image.height() != info.height {
                return Err(anyhow!(
                    "Frame size changed during decode: {}x{} vs {}x{}",
                    frame.image.width(),
                    frame.image.height(),
                    info.width,
                    info.height
                ));
            }
            file.write_all(frame.image.as_raw())
                .context("Failed to write a decoded frame to the cache")?;
            frames.push(FrameMeta {
                index: frame.index,
                timestamp_secs: frame.timestamp_secs,
            });
            Ok(())
        })?;
        file.flush()?;
        drop(file);

        info!(
            "Cached {} frames on disk at {} ({}x{}, cache {} frames)",
            frames.len(),
            packed.display(),
            info.width,
            info.height,
            cache_capacity.max(1)
        );

        let read_file = OpenOptions::new()
            .read(true)
            .open(&packed)
            .with_context(|| format!("Failed to reopen frame cache {}", packed.display()))?;

        Ok(Self {
            info: info.clone(),
            frames,
            backend: Backend::Disk {
                path: packed,
                dir,
                width: info.width,
                height: info.height,
                frame_bytes,
            },
            cache: Mutex::new(Cache::new(cache_capacity)),
            file: Mutex::new(Some(read_file)),
        })
    }

    /// Keep a short in-memory list, used by live watch and tests.
    pub fn from_memory(info: VideoInfo, frames: Vec<VideoFrame>) -> Self {
        let metas = frames
            .iter()
            .map(|frame| FrameMeta {
                index: frame.index,
                timestamp_secs: frame.timestamp_secs,
            })
            .collect();
        Self {
            info,
            frames: metas,
            backend: Backend::Memory(frames),
            cache: Mutex::new(Cache::new(DEFAULT_FRAME_CACHE)),
            file: Mutex::new(None),
        }
    }

    /// Write already-decoded frames to a temporary file. Used by tests that
    /// need a disk store without opening a video.
    pub fn from_frames_on_disk(
        info: VideoInfo,
        frames: Vec<VideoFrame>,
        cache_capacity: usize,
    ) -> Result<Self> {
        if frames.is_empty() {
            return Ok(Self::from_memory(info, frames));
        }
        let width = frames[0].image.width();
        let height = frames[0].image.height();
        let frame_bytes = (width as usize) * (height as usize) * 3;
        let dir = temp_store_dir()?;
        let packed = dir.join("frames.rgb");
        let mut file = File::create(&packed)?;
        let mut metas = Vec::with_capacity(frames.len());
        for frame in &frames {
            if frame.image.width() != width || frame.image.height() != height {
                let _ = fs::remove_dir_all(&dir);
                return Err(anyhow!("All cached frames must share one size"));
            }
            file.write_all(frame.image.as_raw())?;
            metas.push(FrameMeta {
                index: frame.index,
                timestamp_secs: frame.timestamp_secs,
            });
        }
        file.flush()?;
        drop(file);
        let read_file = File::open(&packed)?;
        Ok(Self {
            info,
            frames: metas,
            backend: Backend::Disk {
                path: packed,
                dir,
                width,
                height,
                frame_bytes,
            },
            cache: Mutex::new(Cache::new(cache_capacity)),
            file: Mutex::new(Some(read_file)),
        })
    }

    pub fn info(&self) -> &VideoInfo {
        &self.info
    }

    pub fn cached_frames(&self) -> usize {
        self.cache.lock().len()
    }

    pub fn cache_capacity(&self) -> usize {
        self.cache.lock().capacity
    }

    fn load_arc(&self, index: usize) -> Arc<VideoFrame> {
        assert!(
            index < self.frames.len(),
            "frame index {index} out of range"
        );
        if let Backend::Memory(frames) = &self.backend {
            return Arc::new(frames[index].clone());
        }
        {
            let mut cache = self.cache.lock();
            if let Some(frame) = cache.get(index) {
                return frame;
            }
        }
        let frame = Arc::new(self.read_disk_frame(index));
        self.cache.lock().insert(index, Arc::clone(&frame));
        frame
    }

    fn read_disk_frame(&self, index: usize) -> VideoFrame {
        let Backend::Disk {
            width,
            height,
            frame_bytes,
            ..
        } = &self.backend
        else {
            panic!("disk read on a non-disk frame store");
        };
        let mut file_guard = self.file.lock();
        let file = file_guard
            .as_mut()
            .expect("disk frame store is missing its cache file");
        let offset = (index as u64) * (*frame_bytes as u64);
        file.seek(SeekFrom::Start(offset))
            .unwrap_or_else(|error| panic!("Failed to seek frame {index}: {error}"));
        let mut pixels = vec![0u8; *frame_bytes];
        file.read_exact(&mut pixels)
            .unwrap_or_else(|error| panic!("Failed to read frame {index}: {error}"));
        let image = RgbImage::from_raw(*width, *height, pixels)
            .unwrap_or_else(|| panic!("Failed to rebuild frame {index} from the cache"));
        let meta = &self.frames[index];
        VideoFrame {
            index: meta.index,
            timestamp_secs: meta.timestamp_secs,
            image,
        }
    }
}

impl FrameAccess for FrameStore {
    fn len(&self) -> usize {
        self.frames.len()
    }

    fn timestamp_secs(&self, index: usize) -> f64 {
        self.frames[index].timestamp_secs
    }

    fn source_index(&self, index: usize) -> u64 {
        self.frames[index].index
    }

    fn with_frame<R>(&self, index: usize, visit: impl FnOnce(&VideoFrame) -> R) -> R {
        let frame = self.load_arc(index);
        visit(&frame)
    }

    fn cloned_frame(&self, index: usize) -> VideoFrame {
        (*self.load_arc(index)).clone()
    }
}

impl Drop for FrameStore {
    fn drop(&mut self) {
        if let Backend::Disk { dir, .. } = &self.backend {
            // Close the read handle first so Windows can delete the cache directory.
            *self.file.lock() = None;
            let _ = fs::remove_dir_all(dir);
        }
    }
}

/// A killed process cannot run `Drop`, so the next load removes cache
/// directories whose owner pid is gone.
fn cleanup_stale_caches() {
    let tmp = std::env::temp_dir();
    let Ok(entries) = fs::read_dir(&tmp) else {
        return;
    };
    let current = std::process::id();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(rest) = name.strip_prefix("football-coach-poc-frames-") else {
            continue;
        };
        let Some((pid_text, _)) = rest.split_once('-') else {
            continue;
        };
        let Ok(pid) = pid_text.parse::<u32>() else {
            continue;
        };
        if pid == current || process_is_alive(pid) {
            continue;
        }
        let _ = fs::remove_dir_all(entry.path());
    }
}

fn process_is_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map(|status| status.success())
            .unwrap_or(true)
    }
}

fn temp_store_dir() -> Result<PathBuf> {
    let id = STORE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "football-coach-poc-frames-{}-{}",
        std::process::id(),
        id
    ));
    fs::create_dir_all(&dir)
        .with_context(|| format!("Failed to create frame cache dir {}", dir.display()))?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    fn solid_frame(index: u64, value: u8) -> VideoFrame {
        VideoFrame {
            index,
            timestamp_secs: index as f64 / 25.0,
            image: RgbImage::from_pixel(8, 6, Rgb([value, 10, 20])),
        }
    }

    fn info_for(frames: usize) -> VideoInfo {
        VideoInfo {
            width: 8,
            height: 6,
            fps: 25.0,
            total_frames: frames as u64,
            duration_secs: frames as f64 / 25.0,
            path: "memory".into(),
        }
    }

    #[test]
    fn disk_store_returns_the_same_pixels_after_the_cache_evicts_them() {
        let frames: Vec<_> = (0..40)
            .map(|index| solid_frame(index, index as u8))
            .collect();
        let store = FrameStore::from_frames_on_disk(info_for(40), frames, 4).unwrap();
        assert_eq!(store.len(), 40);
        for index in 0..40 {
            store.with_frame(index, |frame| {
                assert_eq!(frame.image.get_pixel(0, 0).0, [index as u8, 10, 20]);
                assert_eq!(frame.index, index as u64);
            });
        }
        store.with_frame(0, |frame| {
            assert_eq!(frame.image.get_pixel(3, 2).0, [0, 10, 20]);
        });
        assert!(store.cached_frames() <= 4);
    }

    #[test]
    fn disk_store_can_hold_more_frames_than_the_old_in_memory_cap() {
        let frames: Vec<_> = (0..3001)
            .map(|index| solid_frame(index, (index % 251) as u8))
            .collect();
        let store = FrameStore::from_frames_on_disk(info_for(3001), frames, 8).unwrap();
        assert_eq!(store.len(), 3001);
        store.with_frame(3000, |frame| {
            assert_eq!(frame.index, 3000);
            assert_eq!(frame.image.get_pixel(1, 1).0, [(3000 % 251) as u8, 10, 20]);
        });
        assert!(store.cached_frames() <= 8);
    }

    #[test]
    fn open_video_matches_sequential_decode_when_ffmpeg_can_write_a_clip() {
        let dir = std::env::temp_dir().join(format!(
            "football-coach-poc-store-test-{}",
            std::process::id()
        ));
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("clip.mp4");
        let encoded = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=64x48:rate=10",
                "-t",
                "1.2",
                "-pix_fmt",
                "yuv420p",
                path.to_str().unwrap(),
            ])
            .output();
        let Ok(encoded) = encoded else {
            let _ = fs::remove_dir_all(&dir);
            return;
        };
        if !encoded.status.success() {
            let _ = fs::remove_dir_all(&dir);
            return;
        }

        let (_info, decoded) = decoder::decode_frames(&path, None).expect("decode test clip");
        let store = FrameStore::open_video_with_cache(&path, None, 3).expect("cache test clip");
        assert_eq!(store.len(), decoded.len());
        assert!(store.len() > 8);
        for (index, expected) in decoded.iter().enumerate() {
            store.with_frame(index, |frame| {
                assert_eq!(frame.index, expected.index);
                assert_eq!(frame.image.as_raw(), expected.image.as_raw());
            });
        }
        assert!(store.cached_frames() <= 3);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_cache_from_a_dead_process_is_removed_on_the_next_load() {
        let dead_pid = 4_000_000_000u32;
        let dir = std::env::temp_dir().join(format!("football-coach-poc-frames-{dead_pid}-1"));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("frames.rgb"), b"stale").unwrap();
        cleanup_stale_caches();
        assert!(!dir.exists());
    }

    #[test]
    fn frame_range_keeps_selection_relative_indices() {
        let frames: Vec<_> = (0..10)
            .map(|index| solid_frame(index, index as u8))
            .collect();
        let store = FrameStore::from_memory(info_for(10), frames);
        let range = crate::video_processor::FrameRange::new(&store, 3, 6);
        assert_eq!(range.len(), 4);
        assert_eq!(range.source_index(0), 3);
        assert_eq!(range.source_index(3), 6);
        range.with_frame(1, |frame| {
            assert_eq!(frame.image.get_pixel(0, 0).0, [4, 10, 20]);
        });
    }
}

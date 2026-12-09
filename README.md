# Football Coach PoC — Tactical Analysis Desktop App

[![CI](https://github.com/audreyarchibald/football-coach-poc/actions/workflows/ci.yml/badge.svg)](https://github.com/audreyarchibald/football-coach-poc/actions/workflows/ci.yml)

A Rust desktop application for football (soccer) tactical analysis. Load a short clip (or a YouTube URL), detect players and the ball, track them, map them onto a 2D pitch, and read coach-facing outputs: possession, passes and shots, heatmaps, pressing, movement, and a plain-text report.

The app is a proof of concept. The description below matches what the app does now.

## Features (PoC)

- **Video playback** — Load MP4, AVI, MKV, MOV, or WebM. Play, pause, and scrub. Mark a start and end frame for the range to analyse.
- **YouTube and other URLs** — Paste a URL and download it with `yt-dlp`, then load the file. See [Load a URL](#load-a-url).
- **Object detection** — YOLOv8-style ONNX model through ONNX Runtime. Keeps COCO person (shown as Player) and sports ball (shown as Ball).
- **Tracking** — ByteTrack-style tracker: greedy IoU matching and a constant-velocity model, with persistent IDs.
- **Pitch mapping** — On load, several frames are checked for white pitch lines (touchlines, halfway line, penalty box). A confident fit becomes the homography. A weak fit keeps the grass outline. Clicked landmarks replace either result.
- **Auto-trim** — Suggests play segments and, by default, drops frames that do not look like a tactical wide shot before detection.
- **Teams** — Groups outfield players by jersey colour and labels them by that colour, such as Red or Blue. A referee, or a goalkeeper in a different shirt, is left out of both teams.
- **Events** — Passes (completed or intercepted) and shots. Open the Events tab and click a row to jump the video to that moment.
- **Match Plan** — Possession time and location, crosses, running, and a weakest-player list. This tab is selected when the app opens.
- **4-View** — The same moment in four panes: full frame, ball zoom, weakest-player zoom, and a top-down pitch.
- **Coach** — Team shape, line spacing, ball context, and structural alerts.
- **Heatmaps, tracking, pitch view, insights, report** — Occupancy grids, per-player distance and speed, a top-down diagram, rule-based sentences, and a text report.
- **Export** — JSON of tracks, metrics, and insights after analysis finishes. Passes and shots are included with the metrics.
- **Local media library** — Copies an original into an app library, or renders the kept segments as a trimmed `.mp4`.
- **Live Watch** — On macOS, capture a display or window and run detection and tracking on it. Linux and Windows builds leave the control disabled.

## Team colours

Outfield players are grouped by torso colour, not by cutting the squad in half. Grass-green pixels are ignored and the remaining colour is averaged in a perceptual space (CIE Lab), then clustered. Each track keeps one label for the whole clip: a majority vote of its frames, so a few bad frames do not flip a player. The two teams do not have to be the same size. A shirt that matches neither kit stays out of both teams — a goalkeeper when that player spends the clip in a penalty area, otherwise a referee. Names and dot colours for the two teams still come from the jersey colour (Red, Blue, White, and so on).

## Prerequisites

### 1. Rust Toolchain
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### 2. FFmpeg Development Libraries

The video decoder links against the FFmpeg shared libraries (`libavcodec`, `libavformat`, `libavutil`, `libavfilter`, `libavdevice`, `libswscale`, and `libswresample`). The Rust bindings are generated from the headers you install. FFmpeg 6.1, 7.1, and 8.1 work. FFmpeg 9 does not: it removed codec ids and fields that these bindings still use, and the build stops inside the video crate.

You also need `g++` and `libclang` so those bindings can be generated and the ONNX runtime (a C++ library) can be linked, plus OpenSSL headers used while downloading that runtime, and the usual Linux GUI libraries.

**macOS:**
```bash
brew install ffmpeg@8 pkg-config
export FFMPEG_DIR="$(brew --prefix ffmpeg@8)"
export PKG_CONFIG_PATH="$FFMPEG_DIR/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export PATH="$FFMPEG_DIR/bin:$PATH"
```
Do not install the plain `ffmpeg` formula. Homebrew currently ships that as FFmpeg 9, and `ffmpeg@8` is not linked into the default search path. Xcode Command Line Tools supply `clang`. Live Watch uses this machine's screen-capture APIs and is available here.

**Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install -y \
  pkg-config g++ libclang-dev libssl-dev \
  libgtk-3-dev libxkbcommon-dev libwayland-dev \
  libavcodec-dev libavdevice-dev libavfilter-dev libavformat-dev \
  libavutil-dev libswresample-dev libswscale-dev
```
Live Watch is not available on Linux. Loading a clip, detection, tracking, and the coach views are unchanged. Ubuntu 24.04's FFmpeg 6.1 packages are a known-good match for these bindings.

**Windows:**
Download FFmpeg 7.1 or 8.1 shared libraries (not FFmpeg 9) from https://github.com/BtbN/FFmpeg-Builds/releases
and set `FFMPEG_DIR` environment variable to the extracted path.
Live Watch is not available on Windows.

### 3. ONNX Runtime

The app uses `ort` with bundled prebuilt binaries, so you do not need to install ONNX Runtime yourself or set `ORT_DYLIB_PATH` for a normal build.

The first build may download an ONNX Runtime package during `cargo build`. Inference runs on CPU.

### 4. YOLO ONNX Model

`models/yolov8n.onnx` is included (about 12.8 MB). On startup the app looks for that file next to the executable (`models/yolov8n.onnx` or `yolov8n.onnx` beside the binary), then in this project folder. Use **Load ONNX Model** to point at a different file for this session.

To swap in YOLOv11 or a football model without committing the weights, set `FOOTBALL_COACH_MODEL` to the `.onnx` file, or `FOOTBALL_COACH_CONFIG` to a JSON file. A relative `model_path` is resolved from the config file's directory:

```json
{
  "model_path": "models/football.onnx",
  "conf_threshold": 0.35,
  "ball_conf_threshold": 0.15,
  "classes": { "player": [0], "goalkeeper": [1], "referee": [2], "ball": [3] }
}
```

Goalkeepers are tracked as players, so possession and pressing still include them. Referees are tracked on their own and left out of those stats. With no config, the loader keeps COCO class 0 (person, shown as Player) and class 32 (sports ball, shown as Ball).

The loader expects a YOLOv8-style output tensor shaped `[1, 4 + classes, N]` (box plus class scores, no separate objectness). Frames are letterboxed into the square input, so 16:9 footage is not stretched. A player at the confidence threshold (default 0.35) can start a track. The ball uses the lower threshold (default 0.15) and keeps the same id across a gap of a few frames. Export another nano or small model with the same layout if you want to swap it:

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx imgsz=640
```

See [Model license](#model-license) before you redistribute that file.

### 5. yt-dlp (only for URL import)

URL import shells out to `yt-dlp` on `PATH`. File loading does not need it.

```bash
# macOS
brew install yt-dlp

# Ubuntu/Debian
sudo apt install yt-dlp
```

## Build & Run

```bash
cd football-coach-poc

# Debug build (faster compile)
cargo run

# Release build (much faster inference)
cargo run --release
```

CI on GitHub Actions runs `cargo fmt --check`, `cargo check`, and `cargo test` on Ubuntu and macOS. Clippy runs there as well and is allowed to fail.

## Usage

1. **Load a clip** — **Load Video** accepts mp4, avi, mkv, mov, and webm. Or paste a URL and click **Load URL** ([details](#load-a-url)). The bundled model is already selected when you built from this repo.
2. **Check the pitch** — Loading a clip samples a few frames and fits a homography to white pitch lines when that fit is at least 60% confident. Below that, it keeps the rough grass outline and says so in Settings. Before analysis, Settings shows `Pitch awareness: auto-detected from the current clip` when a mapping exists, or `no automatic mapping yet, manual landmarks still available` when it does not. If the guess looks wrong, check **Edit pitch landmarks**, pick four visible landmarks, and click them on the video. The first click switches the mapping to manual. **Re-run auto calibration** restores the automatic fit. **Clear Calibration** drops the points. After a successful run, Settings shows `Pitch mapping: Automatic` or `Pitch mapping: Manual`. Analysis uses the calibration when all four points are set, and otherwise tries the selected range again.
3. **Optional trim** — **Auto-trim non-play shots** is on by default. The bottom bar shows the suggested segments; drag the edges, or turn segments off. **Mark Start** / **Mark End** limit the range that is considered.
4. **Run Analysis** — Bottom bar. The button stays disabled until a video and a model are loaded, a pitch calibration or a trim segment exists, and no other background job is running. The confidence slider in Settings defaults to 0.35.
5. **Read the tabs** — Right-hand panel, left to right: **Match Plan** (default), **4-View**, **Coach**, **Insights**, **Tracking**, **Heatmaps**, **Pitch View**, **Report**. How to read the main numbers is in [Reading the outputs](#reading-the-outputs).
6. **Library** — **Store Original** copies the source file into the local library. After analysis, **Save Trim To Library** renders the enabled segments to a trimmed `.mp4`. Loading a file also registers that path (it does not copy it). The library lives under the OS local data directory in `football-coach-poc/` (`library.json`, `originals/`, `trimmed/`). Recent items are listed under Settings, with a **Load** button.
7. **Export JSON** — Shown after analysis completes. Default name `analysis_report.json`. It contains the video path, tracks, metrics, and insight sentences.

### Load a URL

The top bar has a **URL** field, **Load URL**, a **Cookies** checkbox, and a browser menu (Chrome, Safari, or Firefox). Chrome is the default browser; cookies start off.

**Load URL** runs `yt-dlp` in the background (`--no-playlist`, preferring an mp4 at 720p or below) into a `football-coach-poc` folder in the system temp directory, then loads that file the same way as **Load Video**. If the download fails with a sign-in or bot-check message and cookies were off, it retries once with `--cookies-from-browser` for the browser you selected. Turn **Cookies** on to use browser cookies on the first attempt. If `yt-dlp` is not installed, the status line reports that.

### Live Watch

**Start Live Watch** is in the top bar. It is enabled only on macOS. On Linux and Windows the button is disabled and the hover text is `Live Watch is only available on macOS.`

On macOS, pick a display or window under Settings → Live Watch, and set **Detect every N frames** (1–10, default 2). A model must already be selected. The capture is scaled to a maximum width of 1280, detection and the tracker run on that stream, and the video pane shows the latest frame with boxes. This path does not compute possession, heatmaps, pressing, or the report. **Stop Live Watch** ends it.

## Reading the outputs

Pitch coordinates are metres on a 105 × 68 pitch. `x` runs left to right (0 to 105). `y` runs top to bottom of the diagram (0 to 68). Thirds are slices of `x`: under 35 m is the defensive third, 35–70 m the middle third, 70 m and above the attacking third. Lanes are slices of `y`: left, central, right. Those names follow the mapped pitch. They are not flipped so that each team’s own goal is “defensive”.

Numbers below are a reading guide. They are not a saved match.

### Heatmap

Open **Heatmaps** after analysis. **Team Heatmap (all players)** is a 21 × 14 grid (about 5 m per cell) drawn on the pitch. A cell’s colour is how many tracked player positions fell in it, scaled to the busiest cell on that diagram. Cells under 1% of that peak are left empty.

Hover a cell. The tooltip is `Zone [row, col]: N samples`. `row` 0 is the top touchline (`y` near 0) and `col` 0 is the left goal line (`x` near 0).

Example: `Zone [3, 2]: 40 samples`, and that cell is the brightest on the diagram. Players were recorded in that patch more than anywhere else — here, the left side of the pitch, a few metres in from the top touchline. A bright band across small `col` values means the action that was tracked sat in the left (low-`x`) half, not that a particular team was “at home”.

On **Tracking**, click a player id, then return to **Heatmaps**. The second diagram is only that track’s cells, with the same tooltip. The empty-state line is `Select a player in the Tracking tab to see individual heatmap.`

### Possession

**Match Plan** opens with **Possession — time, location & switches**. The share is sampled time while that team is the ball carrier, not a stopwatch on real possession. The header `Total sampled: 29.6s` is the sum of those samples. The bar is the two shares, labelled with the jersey names, for example `Red 62%` on the left and `38% Blue` on the right.

Under a team:

```text
Red — 18.4s (62.2%)
Thirds: Defensive Third 2.1s  Middle Third 11.0s  Attacking Third 5.3s
Lanes: Left 3.0s  Central 12.4s  Right 3.0s
Switches: 2  |  Avg switch time: 6.5s  |  Longest same-side stretch: 9.0s
```

Read that as: of the sampled carrier time, Red had about 18 seconds, most of it in the middle third and the central lane, and the ball changed flank (left ↔ right, central ignored) twice while Red had it. `Avg switch time` is the average gap between those flank changes.

If the ball track is missing, this section says `No possession samples recorded.` **Insights** may also say `Ball not consistently tracked`.

**Tracking** has a separate touch count. A touch is the nearest player within 3 m of the ball. The same player is not counted again until 0.45 s has passed, so one dribble does not become a touch on every frame. Those rows are distance (m), average and max speed (km/h), and touches.

### Pressing

A pressing sample is stored only when three things are true: a ball is visible, the nearest player is within 4 m of it (the carrier), and at least two opponents are within 8 m of the ball. Intensity is that opponent count divided by 6, capped at 1. The zone is the ball’s `x` third, using the same cuts as possession.

**Insights** turns those samples into sentences. A typical high-importance line:

```text
[HIGH] [Pressing]
Pressing concentration: Middle Third
Most pressing activity in the Middle Third (70% of 20 events, avg intensity 40%).
```

Read that as: 20 frames qualified as pressing, 14 of them had the ball in the middle third, and the average intensity was 0.40, which is about 2.4 opponents inside 8 m (`0.40 × 6`). A second line, `High pressing detected`, counts only the samples whose ball `x` is in the attacking third (70–105 m). That is the right-hand end of the mapping, not automatically the goal that team is attacking.

The same events are in the JSON export under `metrics.pressing_events` (`zone`, `pressing_players`, `intensity`, `ball_position`). The **Report** tab is the plain-text dump: insight sentences, player distance and speed, coach shape, and the match-plan sections. Pressing appears there as those insight sentences. It does not get its own table.

## Project structure

```
football-coach-poc/
  build.rs                  # Linux link path for libstdc++
  Cargo.toml
  models/
    yolov8n.onnx            # Ultralytics YOLOv8n weights (AGPL-3.0)
  src/
    main.rs                 # Entry point
    video_processor/        # FFmpeg decode; frames kept in memory
      mod.rs
      decoder.rs
    detection/              # YOLOv8-style ONNX inference
      mod.rs
      config.rs             # Model path, thresholds, class ids
      letterbox.rs          # Square input without stretching 16:9
      yolo.rs
    tracker/                # Multi-object tracking
      mod.rs
      bytetrack.rs
    pitch_awareness/        # Grass and line cues, auto calibration, trim
      mod.rs
    pitch_mapping/          # Homography and pitch geometry
      mod.rs
    metrics/                # Analytics
      mod.rs
      coach.rs              # Jersey colour, shape, phases
      heatmap.rs
      match_analysis.rs     # Possession, crosses, running, weakest players
      movement.rs
      possession.rs         # Proximity touches
      events.rs             # Passes and shots
      pressing.rs
    tactical_insights/      # Rule-based sentences
      mod.rs
    library/                # Local originals and trimmed clips
      mod.rs
    live_capture/           # macOS screen capture; stub elsewhere
      mod.rs
    gui/                    # egui / eframe
      mod.rs
      app.rs
      video_panel.rs
      analysis_panel.rs
      heatmap_view.rs
      pitch_overlay.rs
    export/                 # JSON and the text report
      mod.rs
  .github/workflows/ci.yml
```

There is no `assets/` directory.

## Architecture

```
Video file or yt-dlp download          macOS screen capture (Live Watch)
        |                                        |
        v                                        v
ffmpeg-next decoder                    latest frame only
up to 3,000 RGB frames in memory       detection + tracker, no metrics
        |
        v
sampled frames -> pitch lines, or the grass outline if that fit is weak -> homography
        |
        v
auto-trim, then YOLOv8 ONNX (ort) -> boxes (player, ball)
        |
        v
ByteTrack -> track ids
        |
        v
homography -> metres on a 105 x 68 pitch
        |
        v
metrics -> heatmap, movement, possession, pressing, passes and shots,
           coach structure, match plan
        |
        v
tactical insights -> sentences
        |
        v
egui -> video, overlays, tabs, JSON export
```

Live Watch stops after tracking. It does not run pitch metrics.

## Known limitations

- **Frame cap and memory.** Loading a video decodes at most 3,000 frames and keeps every one as a full RGB image in memory. At 30 fps that is about 100 seconds. A longer file is cut off; the video line in Settings can still show the file’s full duration and frame rate, because those come from the container probe. A 1280×720 frame is about 2.7 MB, so 3,000 of them are on the order of 8 GB before detection starts. Analysis then copies the selected range again.
- **Teams from shirt colour.** Outfield players are clustered by torso colour in a perceptual space (CIE Lab) after grass-green pixels are dropped. Each track keeps one label for the clip, by a majority vote of its frames, so the two sides do not have to be the same size and a player far up the pitch is not flipped for position. A shirt that matches neither kit is a goalkeeper when that player stays in a penalty area, and a referee otherwise. The detector’s own Referee class is also left out of possession and pressing. A fully green shirt can be mistaken for the pitch. Two kits that resolve to the same name fall back to Team A / Team B, or Light/Dark plus the colour. This is not roster or number recognition.
- **One camera.** A single broadcast-style angle. Line calibration uses the visible white markings on that view. When those lines are not confident, the homography falls back to the visible grass.
- **Calibration can be wrong.** A confident line fit uses known pitch marks (halfway line, penalty box, touchlines) and is the one to trust for metres. A low-confidence result is only the grass outline, so distances stay approximate. Tight shots and crowds can leave it unset or skewed. Landmark editing is the override. Third and lane labels then follow that mapping, including a bad one.
- **Tracking.** Greedy IoU matching and a simple velocity model. A detection at the confidence threshold can start a track, and a low-confidence box is given to only one track. There is no re-identification, so ids swap or break through occlusion.
- **Ball.** The nano model often misses the ball. A lower ball threshold and a straight-line fill cover a gap of a few frames under the same id. Longer gaps still drop possession, pressing, and crosses, which need a ball box.
- **What a “touch” and a “press” are.** A touch is proximity under 3 m, with repeats inside 0.45 s collapsed. A ball above a nearby outfield player's hips is treated as airborne: the pitch view puts it at that player's feet, and that frame is not a ground touch. Referees and colour-classified goalkeepers are not carriers. A press is “two or more opponents within 8 m of the carrier”, not a coach’s press trigger.
- **Passes and shots.** A pass is the next grounded control after an outfield player releases the ball. A teammate completes it; an opponent intercepts it. A shot is a fast ball that finishes in the goal mouth. The Events tab lists them. A detector referee, or a goalkeeper or referee chosen from shirt colour, is not a passer or receiver. An airborne ball is not that player taking control. A goalkeeper the detector still labels as a player, and whose shirt is not split out as a goalkeeper, can pass like any other player.
- **Auto-trim.** With **Auto-trim non-play shots** left on, detection runs on the kept wide-shot spans, not on every decoded frame. Metrics cover those analysed frames.
- **Live Watch is macOS-only** and does not produce the match metrics. Other platforms still build and run clip analysis.
- **No audio.**
- **CPU inference.**

## Future improvements

Detection, team assignment, event detection, and pitch calibration are the parts most likely to change. The sections above describe what the app does now; they are not a contract for the next change.

Beyond that, the PoC still has no audio, no multi-camera view, and no full-clip metrics on the live capture path. Those stay open. There is no fixed checklist of algorithms here, so this file does not claim a feature is unfinished when the code has already grown it.

## License

The Rust application is [MIT](https://opensource.org/license/mit), as set in `Cargo.toml`.

### Model license

`models/yolov8n.onnx` is not covered by that MIT license. Its ONNX metadata names it as an Ultralytics YOLOv8n model trained on COCO, author Ultralytics, license **AGPL-3.0** (`AGPL-3.0 License (https://ultralytics.com/license)`), with a docs link to `https://docs.ultralytics.com`.

AGPL-3.0 is a copyleft license. It applies to that weights file. The MIT license on the application code does not relicense the model and does not remove AGPL duties for the model. In practical terms:

- Using the model inside this desktop app on your own machine is the use this repository is set up for.
- If you redistribute the model, or a modified model, you have to comply with AGPL-3.0 for that file: keep the license notice, and make the corresponding source available under AGPL-3.0. Shipping the `.onnx` under the app’s MIT license is not enough.
- If you do not want AGPL terms on the model, use **Load ONNX Model** with a file you have rights to, and do not ship `models/yolov8n.onnx`.

Ultralytics also publishes the terms at https://ultralytics.com/license. This note is not a legal opinion.

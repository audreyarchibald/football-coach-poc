# Football Coach PoC — Tactical Analysis Desktop App

[![CI](https://github.com/audreyarchibald/football-coach-poc/actions/workflows/ci.yml/badge.svg)](https://github.com/audreyarchibald/football-coach-poc/actions/workflows/ci.yml)
[![Release builds](https://github.com/audreyarchibald/football-coach-poc/actions/workflows/release.yml/badge.svg)](https://github.com/audreyarchibald/football-coach-poc/actions/workflows/release.yml)

A Rust desktop application for football (soccer) tactical analysis. Load a clip (or a YouTube URL), detect players and the ball, track them, map them onto a 2D pitch, and read coach-facing outputs: possession, passes and shots, heatmaps, pressing, movement, and a plain-text report.

The app is a proof of concept. Detection runs on CPU and is slow, especially with the 1280 football model. Pass detection only reports a pass when the ball is seen at a player's feet. The description below matches what the app does now.

## Screenshots

These pictures are from the running app after analysis of the public test clip `0bfacc_0.mp4`, using the football detector at 1280. They are not mockups. The black bar over the scoreboard is in the source clip.

![Video pane with player, goalkeeper, and referee boxes after analysis](docs/screenshots/video-detections.png)

The video pane after **Run Analysis**. Boxes follow tracked players. Shirt colour labels the two teams. The goalkeeper and referee are drawn separately.

![Top-down pitch view with mapped player positions](docs/screenshots/pitch-view.png)

**Pitch View** maps the same frame onto a top-down 105×68 m pitch.

![Team heatmap of tracked player occupancy](docs/screenshots/heatmap.png)

**Heatmaps** shows where tracked players spent time, as a 21×14 occupancy grid on the pitch.

![Events tab listing a completed pass](docs/screenshots/events.png)

**Events** lists passes and shots. This clip produced one completed pass. A pass is reported only when the ball is seen at a player's feet.

## Features (PoC)

- **Video playback** — Load MP4, AVI, MKV, MOV, or WebM. Play, pause, and scrub. Mark a start and end frame for the range to analyse. Frames are read from a temporary lossless cache, so a clip longer than a couple of minutes can stay loaded without keeping every RGB image in memory.
- **YouTube and other URLs** — Paste a URL and download it with `yt-dlp`, then load the file. See [Load a URL](#load-a-url).
- **Object detection** — YOLOv8-style ONNX model through ONNX Runtime. The preferred file is a football model (ball, goalkeeper, player, referee). The bundled COCO model remains the fallback. A person box that sits mostly on the advertising boards is dropped, because those boards carry printed figures. A person box that is the ball is dropped as well, so the ball does not become a player id.
- **Tracking** — ByteTrack-style tracker. Players are matched by overlap, and when the boxes no longer overlap, by where the player should be and by shirt colour. After two different shirts cross, each id is put back on the shirt it had before the overlap. A lost player stays available for about two seconds, and a later fragment of the same player can be joined on. During analysis a box has to be seen three times before it becomes a player id, so a one-frame false detection does not. The ball is separate: the detector keeps one ball box, it is drawn only on a real detection, and a gap of a few frames is filled in a straight line between sightings.
- **Pitch mapping** — On load, several frames are checked for white pitch lines (touchlines, halfway line, penalty box, centre circle). A confident fit becomes the homography onto a 105×68 m pitch. Advertising boards beside the grass are not used as touchlines. A penalty-box front is used only when both ends land near the box corners; a short fragment stays unused. A view that shows the halfway line, both touchlines, and the centre circle uses the circle's 9.15 m radius for scale when the penalty areas are off screen. Analysis then refits each analysed frame, because a panning camera moves the lines. A frame that cannot be fitted, whose centre-circle fit disagrees with a nearby pitch-line fit, or whose fit jumps while the picture holds still, uses the nearest reliable frame. After that fill, a held picture keeps the previous map when the new fit jumps. A slow pan can take a same-basis refit once the camera has left the frame that owns the current map. A borrowed map is replaced when the painted touchlines on that frame no longer measure near 68 m, unless that replacement jumps while the picture holds still. A weak fit keeps the grass outline and marks distances, thirds, and speeds as approximate. Clicked landmarks replace either result and are treated as measured.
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

Outfield players are grouped by torso colour, not by cutting the squad in half. Dark pitch-green pixels are ignored and the remaining colour is averaged in a perceptual space (CIE Lab), then clustered. A bright green shirt is kept, so it can form a team of its own instead of disappearing into the grass. Each track is sampled on its own frames, including a short track that would have fallen between a clip-wide sample. It keeps one label for the whole clip: a majority vote of those frames, so a few bad frames do not flip a player. A track whose frames vote for both kits in similar numbers is left unassigned rather than painted with the louder colour. The two teams do not have to be the same size. A shirt that matches neither kit stays out of both teams — a goalkeeper when that player spends the clip in a penalty area, otherwise a referee. A football model that already labels goalkeepers and referees skips that guess for those tracks and leaves them out of possession and pressing directly. Names and dot colours for the two teams still come from the jersey colour (Red, Blue, White, and so on).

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

Two files are recognised on startup, next to the executable and then in this project folder:

1. `models/football.onnx` or `football.onnx` — preferred. Ball, goalkeeper, player, referee.
2. `models/yolov8n.onnx` or `yolov8n.onnx` — bundled COCO fallback (about 12.8 MB).

`models/football.onnx` is not in git. Fetch it with:

```bash
python3 -m pip install ultralytics
python3 scripts/fetch_football_model.py
```

The script downloads a public YOLOv8 fine-tune (classes `ball`, `goalkeeper`, `player`, `referee`, trained at 800) and exports ONNX at 1280. Those weights are AGPL-3.0. The dataset they were trained on is CC BY 4.0. Details, the `--imgsz 800` option, and `--train` are in [docs/football-model.md](docs/football-model.md).

Settings has a profile combo:

- **Auto** uses the football file when it exists, otherwise COCO.
- **Football** looks for the football file, then COCO if it is missing.
- **COCO** uses only `yolov8n.onnx`.

The same switch from the shell is `FOOTBALL_COACH_PROFILE=coco` (or `football`, or `auto`). `FOOTBALL_COACH_MODEL` still pins one file. **Load ONNX Model** picks a file for this session and reads its class names from ONNX metadata when the file has them.

`FOOTBALL_COACH_CONFIG` points at a JSON file. A relative `model_path` is resolved from that file's directory. `models/football.example.json` is a template. Omit `classes` so metadata supplies the ids. Include `classes` only when you need to pin them:

```json
{
  "profile": "football",
  "model_path": "football.onnx",
  "input_size": 1280,
  "conf_threshold": 0.25,
  "ball_conf_threshold": 0.10
}
```

A detector goalkeeper is not an outfield player, so possession and pressing leave them out. A detector referee is left out too. The COCO model has neither class: person stays Player, sports ball stays Ball, and jersey colour still separates a keeper or a referee in a different shirt.

The loader expects a YOLOv8-style output tensor shaped `[1, 4 + classes, N]` (box plus class scores, no separate objectness). A swapped `[1, N, 4 + classes]` tensor is accepted. Frames are letterboxed into the square input, so 16:9 footage is not stretched. A fixed graph runs at the size baked into the file (the COCO file is 640; the recommended football export is 1280 unless you pass `--imgsz`). `input_size` is used when the export is dynamic. Football defaults are a player threshold of 0.25 and a ball threshold of 0.10. COCO stays at 0.35 and 0.15. A ball box that is only flat grass is dropped, and so are a runoff mark between the far boards and the touchline and a thin line streak. When more than one ball box survives, the detector keeps one. A person box that overlaps that ball and is about the same size is dropped. The ball keeps the same id across a gap of a few frames.

```bash
pip install ultralytics
yolo export model=yolov8n.pt format=onnx imgsz=640
```

See [Model license](#model-license) and [docs/football-model.md](docs/football-model.md) before you redistribute either file.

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

## Download a build

The **Release builds** workflow compiles a release binary on GitHub-hosted Ubuntu and macOS and packs it with `scripts/package_release.sh`.

On a pull request, or on a push to `main`, open the [Release builds](https://github.com/audreyarchibald/football-coach-poc/actions/workflows/release.yml) run and download the workflow artifacts:

- Ubuntu: `football-coach-poc-linux-<arch>.tar.gz` from `ubuntu-latest` (x86_64 on the current runner)
- macOS: `football-coach-poc-darwin-<arch>.tar.gz` from `macos-latest` (Apple Silicon on the current runner)

When a tag named `v*` is pushed, the same archives are attached to that GitHub release. A tag is the only trigger that publishes a release.

The workflow does not build Windows. It does not build an Intel Mac binary. Those platforms can still be built from source with the steps above. If a future runner cannot compile one of the two CI platforms, that job fails rather than uploading a substitute archive.

Each archive contains:

- the `football-coach-poc` binary
- `LICENSE`
- `models/yolov8n.onnx` (AGPL-3.0)
- a short `README.txt` with runtime library notes

It does not contain `models/football.onnx`, FFmpeg, or ONNX Runtime as a separate install. Unpack the archive and run `./football-coach-poc` from that directory so the COCO model is found next to the binary. Fetch the football model afterwards if you want Auto to prefer it.

The binary links against FFmpeg shared libraries. It does not bundle FFmpeg.

**Ubuntu runtime** (packages for Ubuntu 24.04, matching current `ubuntu-latest`):

```bash
sudo apt install -y libavcodec60 libavdevice60 libavfilter9 libavformat60 \
  libavutil58 libswresample4 libswscale7 libgtk-3-0t64 libxkbcommon0 \
  libxkbcommon-x11-0
```

If those names are missing, install the FFmpeg runtime libraries for the Ubuntu release that built the binary. A binary built against FFmpeg 6 will not start against a different soname.

**macOS runtime:**

```bash
brew install ffmpeg@8
export DYLD_LIBRARY_PATH="$(brew --prefix ffmpeg@8)/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
```

`yt-dlp` is only needed to load a URL.

To pack a local release build:

```bash
cargo build --release --locked
bash scripts/package_release.sh
```

The archive is written under `dist/`.

## Usage

1. **Load a clip** — **Load Video** accepts mp4, avi, mkv, mov, and webm. Or paste a URL and click **Load URL** ([details](#load-a-url)). The bundled model is already selected when you built from this repo. Loading decodes the whole file into a temporary RGB cache and keeps only a small set of frames in memory. Play, pause, and scrub still work; a jump to a distant frame reads that image back from the cache.
2. **Check the pitch** — Loading a clip samples a few frames and fits a homography to white pitch lines when that fit is at least 60% confident. A wide view that includes a penalty box or goal line is preferred when the painted touchlines still measure near 68 m. If those are off screen but the halfway line, both touchlines, and the centre circle are visible, the fit uses the circle (9.15 m radius) and the 68 m width, and Settings says so. A centre-circle result also notes that positions toward a goal that is off screen are extrapolated. Below 60%, it keeps the rough grass outline. That outline is not the full pitch: distances, thirds, and speeds are marked approximate in the tabs, the Events list, and the JSON (`measurements_are_approximate`). Before analysis, Settings shows `Pitch awareness: auto-detected from the current clip` when a mapping exists, or `no automatic mapping yet, manual landmarks still available` when it does not. If the guess looks wrong, check **Edit pitch landmarks**, pick four visible landmarks, and click them on the video. The first click switches the mapping to manual and clears the approximate flag. **Re-run auto calibration** restores the automatic fit. **Clear Calibration** drops the points. After a successful run, Settings shows `Pitch mapping: Automatic` or `Pitch mapping: Manual`. Analysis uses the calibration when all four points are set, and otherwise tries the selected range again.
3. **Optional trim** — **Auto-trim non-play shots** is on by default. The bottom bar shows the suggested segments; drag the edges, or turn segments off. **Mark Start** / **Mark End** limit the range that is considered.
4. **Run Analysis** — Bottom bar. The button stays disabled until a video and a model are loaded, a pitch calibration or a trim segment exists, and no other background job is running. Settings has a player confidence slider and a lower ball slider. COCO defaults are 0.35 and 0.15. A football model defaults to 0.25 and 0.10.
5. **Read the tabs** — Right-hand panel, left to right: **Match Plan** (default), **Events**, **4-View**, **Coach**, **Insights**, **Tracking**, **Heatmaps**, **Pitch View**, **Report**. How to read the main numbers is in [Reading the outputs](#reading-the-outputs).
6. **Library** — **Store Original** copies the source file into the local library. After analysis, **Save Trim To Library** renders the enabled segments to a trimmed `.mp4`. Loading a file also registers that path (it does not copy it). The library lives under the OS local data directory in `football-coach-poc/` (`library.json`, `originals/`, `trimmed/`). Recent items are listed under Settings, with a **Load** button.
7. **Export JSON** — Shown after analysis completes. Default name `analysis_report.json`. It contains the video path, tracks, metrics, and insight sentences. The same file can be written without the window: `football-coach-poc --analyze --video clip.mp4 --output report.json --profile football`. That command runs the same analysis as the button, including auto-trim, and prints the Events tab text. `--annotate DIR` saves a few frames. `--max-frames N` stops decoding after N frames; the default is the whole clip. See [docs/football-model.md](docs/football-model.md).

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
  scripts/
    fetch_football_model.py # Download or train the football ONNX file
  docs/
    football-model.md       # Weights, input size, licences
    screenshots/            # README pictures from the running app
  models/
    yolov8n.onnx            # Ultralytics YOLOv8n weights (AGPL-3.0)
    football.example.json   # Template. football.onnx itself is not committed
  src/
    main.rs                 # Entry point. `--count` and `--analyze` skip the window
    video_processor/        # FFmpeg decode and the bounded frame cache
      mod.rs
      decoder.rs
      access.rs             # Frame lookup used by playback and analysis
      store.rs              # Disk cache with a small in-memory LRU
    detection/              # YOLOv8-style ONNX inference
      mod.rs
      config.rs             # Profile, thresholds, class-to-role mapping
      letterbox.rs          # Square input without stretching 16:9
      yolo.rs
      sample_count.rs       # `cargo run -- --count` headless counts
    pipeline.rs             # Run Analysis steps, shared with `--analyze`
    analysis_cli.rs         # `--analyze` writes the JSON export without a window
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
  .github/workflows/
    ci.yml
    release.yml             # Ubuntu and macOS release binaries
  scripts/package_release.sh
```

## Architecture

```
Video file or yt-dlp download          macOS screen capture (Live Watch)
        |                                        |
        v                                        v
ffmpeg-next decoder                    latest frame only
lossless RGB cache on disk,            detection + tracker, no metrics
32 frames kept in memory
        |
        v
sampled frames -> penalty-box lines, or the centre circle when that is what is on screen, or the grass outline (marked approximate) -> homography
        |
        v
auto-trim, then YOLOv8 ONNX (ort) -> boxes (player, goalkeeper, referee, ball)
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

- **Frame cache and disk.** Loading a video decodes every frame and writes the RGB pixels to a temporary file under the system temp directory (`football-coach-poc-frames-*`). Memory holds timestamps, the frame currently on screen, and at most 32 decoded frames, so clip length is limited by free disk space. A 1920×1080 frame is about 6.2 MB, so a 30-second 25 fps clip needs about 4.7 GB of cache, and a few minutes needs tens of gigabytes. The cache is deleted when the clip is closed or the process exits. If the process is killed, the next load removes a cache whose owner is gone. Play, pause, and scrub still work. The first view of a frame that is not already in the 32-frame cache reads it back from disk, so a long jump can take a moment. Analysis reads the same cache one frame at a time.
- **Teams from shirt colour.** Outfield players are clustered by torso colour in a perceptual space (CIE Lab) after grass-green pixels are dropped. Each track keeps one label for the clip, by a majority vote of its frames, so the two sides do not have to be the same size and a player far up the pitch is not flipped for position. A shirt that matches neither kit is a goalkeeper when that player stays in a penalty area, and a referee otherwise. The detector’s own Goalkeeper and Referee classes are left out of possession and pressing, and they override the colour label. The COCO model has no goalkeeper class, so that case still uses shirt colour. A fully green shirt can be mistaken for the pitch. Two kits that resolve to the same name fall back to Team A / Team B, or Light/Dark plus the colour. This is not roster or number recognition.
- **One camera.** A single broadcast-style angle. Line calibration uses the visible white markings on that view. When those lines are not confident, the homography falls back to the visible grass and the numbers are marked approximate.
- **Calibration can be wrong.** A confident line fit uses known pitch marks. A penalty box or goal line is preferred when the painted touchlines still measure near 68 m. When those marks are off screen, the halfway line, both touchlines, and the centre circle (9.15 m radius) still produce metres. A penalty arc or box, when one is visible, sets which goal is left or right. The circle alone does not, so an attacking third can be mirrored, while distances and a midfield third stay put. A centre-circle fit says so in the measurement note. Positions toward a goal that is off screen are extrapolated and less reliable. Analysis refits each frame so a pan does not keep the opening homography. A frame with no reliable line fit borrows the nearest reliable frame. When the clip was fitted to pitch lines, a centre-circle frame that disagrees with a nearby pitch-line fit is dropped. A fit that jumps several metres while the picture holds still is dropped as well. After the fill, a held picture keeps the previous map when the new fit jumps. A slow pan can take a same-basis refit once the camera has left the frame that owns the current map. A borrowed map is replaced when the painted touchlines on that frame no longer measure near 68 m, unless that replacement jumps while the picture holds still. A low-confidence result is only the grass outline. Those distances, thirds, and speeds are labelled approximate instead of being presented as measured. Tight shots and crowds can leave the fit unset or skewed. Landmark editing is the override.
- **Tracking.** Greedy IoU matching, a velocity model, and shirt colour. A settled track drops a detection whose shirt has disagreed for two frames. After two different shirts cross, the ids are put back on the shirts they had before the overlap. Two players in the same kit are separated by overlap, predicted position, and the direction each one was moving. There is no jersey-number or appearance re-identification beyond that, so same-kit players can still swap ids when they cross.
- **Ball.** The COCO nano model often misses the ball. The football model is trained on broadcast players and the ball and uses a lower ball threshold, but a ball a few pixels wide is still missed, especially when it sits against a player's feet or socks. A straight-line fill covers a gap of a few frames under the same id, and only between two real detections. A velocity prediction is not left in the output after the last detection, so it cannot sit on a player and count as a touch or the start of a pass. Longer gaps still drop possession, pressing, and crosses, which need a ball box. A fixed football graph runs at its export size (1280 for the script’s default, or whatever `--imgsz` you passed). 1280 sees smaller objects and is slower on CPU than the same weights at 800. A box that is only flat grass is not kept as the ball, and neither is a mark on the runoff above the far touchline or a thin line streak. When two ball boxes appear, only one is kept.
- **What a “touch” and a “press” are.** A touch is proximity under 3 m, with repeats inside 0.45 s collapsed. A ball above a nearby outfield player's hips is treated as airborne: the pitch view puts it at that player's feet, and that frame is not a ground touch. Referees and colour-classified goalkeepers are not carriers. A press is “two or more opponents within 8 m of the carrier”, not a coach’s press trigger.
- **Passes and shots.** A pass is the next grounded touch after an outfield player releases the ball. The ball has to be seen at that player's feet: in the lower part of their box, or just under it, not merely the nearest person within 3 m. If the detector misses the ball at the feet, that pass is not reported. A teammate completes it; an opponent intercepts it. A shot is a fast ball that finishes in the goal mouth, released the same way. The Events tab lists them. A box about the size of the ball is not a player, so a grass patch on the ball is not a passer. A pass or a shot is not counted across a stretch with no ball detection. The longest hole is the same short dropout already allowed inside one touch, half a second. A straight-line fill between sightings is not a touch. A detector referee or goalkeeper, or a goalkeeper or referee chosen from shirt colour, is not a passer or receiver. An airborne ball is not that player taking control. A goalkeeper the detector still labels as a player, and whose shirt is not split out as a goalkeeper, can pass like any other player.
- **Auto-trim.** With **Auto-trim non-play shots** left on, detection runs on the kept wide-shot spans, not on every decoded frame. Metrics cover those analysed frames.
- **Live Watch is macOS-only** and does not produce the match metrics. Other platforms still build and run clip analysis.
- **No audio.**
- **CPU inference.** Detection runs on CPU. The 1280 football model is slower than the same weights at 800, and much slower than the COCO nano model at 640. A 30-second 1080p clip can take several minutes. There is no GPU path in this PoC.

## Future improvements

Detection, team assignment, event detection, and pitch calibration are the parts most likely to change. The sections above describe what the app does now; they are not a contract for the next change.

Beyond that, the PoC still has no audio, no multi-camera view, and no full-clip metrics on the live capture path. Those stay open. There is no fixed checklist of algorithms here, so this file does not claim a feature is unfinished when the code has already grown it.

## License

The Rust application is MIT, as set in `Cargo.toml`. The full text is in [LICENSE](LICENSE).

### Model license

`models/yolov8n.onnx` is not covered by that MIT license. Its ONNX metadata names it as an Ultralytics YOLOv8n model trained on COCO, author Ultralytics, license **AGPL-3.0** (`AGPL-3.0 License (https://ultralytics.com/license)`), with a docs link to `https://docs.ultralytics.com`.

AGPL-3.0 is a copyleft license. It applies to that weights file. The MIT license on the application code does not relicense the model and does not remove AGPL duties for the model. In practical terms:

- Using the model inside this desktop app on your own machine is the use this repository is set up for.
- If you redistribute the model, or a modified model, you have to comply with AGPL-3.0 for that file: keep the license notice, and make the corresponding source available under AGPL-3.0. Shipping the `.onnx` under the app’s MIT license is not enough.
- If you do not want AGPL terms on the model, use **Load ONNX Model** with a file you have rights to, and do not ship `models/yolov8n.onnx`.

`models/football.onnx`, when you create it with `scripts/fetch_football_model.py`, is also outside the MIT licence. It is a fine-tune of Ultralytics YOLOv8 (AGPL-3.0). The Hugging Face checkpoint it exports does not grant a more permissive licence. The images that checkpoint was trained on are Roboflow’s football-players-detection dataset (CC BY 4.0). [docs/football-model.md](docs/football-model.md) records the exact source, the class map, and what AGPL requires if you redistribute the file.

Ultralytics also publishes the terms at https://ultralytics.com/license. This note is not a legal opinion.

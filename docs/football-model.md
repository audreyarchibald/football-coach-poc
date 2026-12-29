# Football detection model

The app detects players and the ball with a YOLOv8-style ONNX file. The generic COCO file `models/yolov8n.onnx` only knows "person" and "sports ball", so on a wide broadcast shot it misses the ball and distant players, and it cannot tell a goalkeeper or a referee from an outfield player.

The recommended file is `models/football.onnx`. It is not in git. Auto mode loads it when it is present and otherwise keeps the COCO file.

## What the app does with the classes

Football checkpoints trained on the Roboflow football-players-detection set use four labels: `ball`, `goalkeeper`, `player`, `referee`. The recommended checkpoint's order is:

| id | label | stored as | counts for possession, pressing, passes |
| --- | --- | --- | --- |
| 0 | ball | Ball | the ball |
| 1 | goalkeeper | Goalkeeper | no |
| 2 | player | Player | yes, unless jersey colour later marks them as a keeper or referee |
| 3 | referee | Referee | no |

ONNX files exported by Ultralytics store those names in model metadata. The loader reads `names` and `imgsz`, and the fixed input height and width on the graph, and builds the mapping from that. The table above is only the fallback when a file named like a football model has no metadata.

A COCO file still maps class 0 to Player and class 32 to Ball. With no goalkeeper label, a different shirt is still split out by jersey colour, the same way as before.

Goalkeepers and referees stay on their own tracks. They are drawn (purple and yellow) and left out of team shape, possession, pressing, and passes. Outfield players are still grouped by jersey colour.

## Thresholds and input size

Players, goalkeepers, and referees use the player confidence (0.25 for a football file, 0.35 for COCO). The ball uses a lower score (0.10 football, 0.15 COCO) because it is only a few pixels in a wide shot. Settings has both sliders.

A static ONNX graph runs at the size it was exported with. The loader reads that size and ignores a different number in config, and says so. `input_size` matters when the export used `dynamic=True`. The download path exports at 1280:

```bash
python3 scripts/fetch_football_model.py --force
```

The published checkpoint was trained at 800. Exporting it at 1280 does not retrain it. It only runs the same weights on a larger canvas, which finds the ball in more frames and costs more CPU time. Pass `--imgsz 800` to keep the older, faster export. `--train --imgsz 1280` is the path that actually learns at 1280.

When a frame has more than one ball box, the detector keeps one: the box nearest the previous sighting if that sighting is less than about half a second old, otherwise the higher score. A grass streak or a spare ball on the sideline does not stay as a second ball. A ball box whose pixels are flat grass, with little contrast against the pitch around it, is dropped before that choice. A small white ball on the grass is kept. A bright mark on the runoff between the far boards and the touchline is dropped, and so is a thin horizontal line streak. A ball on the pitch below that touchline is kept. After one ball is kept, a person box that overlaps it and is about the same size is dropped, so the ball is not kept as a player.

## Get the weights

```bash
python3 -m pip install ultralytics
python3 scripts/fetch_football_model.py
```

That writes a 1280 graph. An existing `models/football.onnx` exported at 800 still loads; re-export with `--force` to pick up the larger canvas.

That downloads `best.pt` from [uisikdag/yolo-v8-football-players-detection](https://huggingface.co/uisikdag/yolo-v8-football-players-detection) and writes `models/football.onnx`. Restart the app. The profile combo on Auto picks that file up. `FOOTBALL_COACH_PROFILE=coco` or the COCO entry in the combo switches back to `models/yolov8n.onnx` without deleting the football file.

`FOOTBALL_COACH_MODEL` still points at one file for this session. `FOOTBALL_COACH_CONFIG` can point at a JSON file. `models/football.example.json` is a starting point. Copy it to `detector.json` beside the executable or the repo if you want those thresholds at launch. Leave `classes` out of the JSON unless you need to pin ids: when `classes` is present, metadata does not replace it.

Count boxes on the first frames of a clip without opening the window:

```bash
cargo run --release -- --count --video clip.mp4 --frames 40 --profile football
cargo run --release -- --count --video clip.mp4 --frames 40 --profile coco
```

Run the full coach analysis (tracking, pitch fit, possession, pressing, passes and shots) without opening the window. The JSON file is the same payload as **Export JSON**. Auto-trim stays on, matching the button. `--no-trim` keeps every decoded frame. The loader writes frames to a temporary cache and by default reads the whole clip. `--max-frames N` stops after N frames.

```bash
cargo run --release -- --analyze --video clip.mp4 --output report.json --profile football
cargo run --release -- --analyze --video clip.mp4 --output report.json --profile coco --annotate frames/
```

`--annotate` writes a few frames with detection boxes, plus pass and shot moments with a top-down pitch. A yellow outline on that pitch is the camera frame mapped into metres, so a midfield view is not drawn as the whole 105×68 pitch. The Events tab text is printed. The window is not opened, and nothing is clicked.

The pitch fit is the same one the window uses. A penalty box or goal line is preferred when the painted touchlines still measure near 68 m. A short box fragment is not stretched onto both corners. If the sampled frames show the halfway line, both touchlines, and the centre circle but not a usable penalty area, the scale is the 9.15 m radius (`calibration_basis: center_circle`). That fit prints a measurement note: positions toward a goal that is off screen are extrapolated, and the circle alone does not say which goal is left or right. Analysis then refits each analysed frame, because a panning camera moves the lines. When the clip fit is pitch lines, a centre-circle frame that disagrees with a nearby pitch-line fit is dropped. A fit that jumps several metres while the picture holds still is dropped. After the fill, a held picture keeps the previous map when the new fit jumps. A slow pan can take a same-basis refit once the camera has left the frame that owns the current map. A borrowed map is replaced when the painted touchlines on that frame no longer measure near 68 m, unless that replacement jumps while the picture holds still. A person box that sits mostly on the advertising boards is not kept, and neither is a person box that is the ball. `frame_maps` is how many analysed frames received a line fit, and how many of those fitted their own lines rather than borrowing the nearest reliable neighbour. If the fit stays under 60% confidence, the grass outline is used and `measurements_are_approximate` is true: pass distances, shot speeds, thirds, and team depths are marked approximate in the printed Events text and in the JSON. Headless `--analyze` also prints the estimated painted width, each team's mean pitch x in the first and second half, and whether that attacking direction stayed the same. Clicked landmarks are not available in this mode; they remain the override in the window.

## Train instead of downloading

```bash
export ROBOFLOW_API_KEY=...   # free Roboflow key, required by their download API
python3 -m pip install ultralytics roboflow
python3 scripts/fetch_football_model.py --train --epochs 30 --imgsz 1280
```

This downloads Roboflow workspace `roboflow-jvuqo`, project `football-players-detection-3zvbc`, version 1, in YOLOv8 layout, fine-tunes `yolov8n.pt`, and exports ONNX. Version 1 is the split the published checkpoint describes (about 612 train images). Pass `--dataset-version` to use another version of that project.

## Licences

The Rust code is MIT. Neither ONNX file is.

`models/yolov8n.onnx` is an Ultralytics YOLOv8n model, AGPL-3.0. See the Model license section in the README.

`models/football.onnx` produced by the script is a fine-tune of Ultralytics YOLOv8. Ultralytics weights are AGPL-3.0 ([ultralytics.com/license](https://ultralytics.com/license)). The Hugging Face card for the downloaded checkpoint does not add a more permissive grant, so the exported file stays AGPL-3.0. Using it inside this desktop app on your own machine is what this repo is set up for. If you redistribute the file, or a modified file, AGPL-3.0 applies to that file: keep the licence notice and offer the corresponding source under AGPL-3.0. Putting the `.onnx` next to MIT source does not relicense the weights.

The images behind the checkpoint and behind `--train` are the Roboflow football-players-detection dataset, CC BY 4.0. Attribute Roboflow if you share the images: [football-players-detection](https://universe.roboflow.com/roboflow-jvuqo/football-players-detection-3zvbc).

Ultralytics itself, used only by the script to export or train, is AGPL-3.0. The running app does not link it. It only loads the ONNX file through ONNX Runtime.

This note is not a legal opinion.

## A short sample

On the first 40 frames (1.6 s) of a 1920×1080, 25 fps broadcast wide shot, the default profiles produced:

| profile | input | player / ball threshold | ball boxes | player boxes | goalkeeper | referee | frames with a ball | frames with a player |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| COCO (`yolov8n.onnx`) | 640 | 0.35 / 0.15 | 2 | 11 | 0 | 0 | 2 of 40 | 11 of 40 |
| Football (`football.onnx`) | 800 | 0.25 / 0.10 | 23 | 799 | 70 | 106 | 23 of 40 | 40 of 40 |

That table is the older 800 export. The script now writes 1280 by default. The counts are the app's settings for each profile, not a same-threshold ablation. The clip is the public file the [roboflow/sports](https://github.com/roboflow/sports) setup script downloads as `08fd33_0.mp4` (DFL Bundesliga Data Shootout). It is the same kind of broadcast the checkpoint was trained on, and some frames may already be in that set, so these counts show the detector working on this footage. They are not a held-out accuracy score. The video is not in this repo.

## Limits

The football model is still a single-camera detector. It misses some balls, especially when the ball is against a player's feet or socks, and it sometimes calls a goalkeeper a player. Those players fall back to jersey colour. Running the same weights at 1280 finds the ball more often than 800, and it also labels more goalkeepers as players; jersey colour still leaves a keeper who stays in the penalty area out of possession. A lower ball threshold also lets in a few false balls; flat grass patches, runoff marks above the far touchline, thin line streaks, person boxes that sit mostly on the advertising boards, and a person box that is the ball are dropped, the detector keeps one remaining ball box, and the tracker keeps that id across a short gap and does not leave a predicted ball in the output after that fill. Player ids used to break whenever two frames of the same person stopped overlapping. A lost player now stays matchable for about two seconds, by predicted position and shirt colour, and a short false box does not become a player. A settled track will not keep an id after the shirt has disagreed for two frames. After two different shirts cross, each id is put back on the shirt it had before the overlap. Two teammates in the same shirt can still swap if they cross, because colour cannot separate them. 1280 on CPU is slower than the same football weights at 800, and much slower than the COCO nano model at 640. The output tensor has to be the raw YOLOv8 layout `[1, 4 + classes, N]` (or the swapped `[1, N, 4 + classes]`). Export with the default NMS left off.

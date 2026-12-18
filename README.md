# ISP-Project
# https://isp-project-tennis.streamlit.app/
# CourtVision AI

Free ($0 budget), web-based tennis analytics for high school players and coaches. Upload a smartphone `.mp4` of a rally and get a player heatmap, bounce landing map, in/out/close line calls, estimated ball speeds, pose skeletons, stroke labels, and an annotated overlay video.

Status: independent study project (ISP), actively developed. Everything below was developed and measured on a small number of clips. See [Known limitations](#known-limitations) before trusting any number.

- Repository: github.com/allen-tannnnn/ISP-Project
- Live app: Streamlit Community Cloud (a dashboard only, see [Hosting](#hosting-and-what-runs-where))
- Stack: Python, Ultralytics YOLOv8, OpenCV (headless), NumPy, Pandas, Streamlit, pytest, ruff

## Goals and levels

| Level | Scope | Status |
|---|---|---|
| 1 | Player heatmap and bounce landing map | Done |
| 2 | Real-world calibration, ball speed (mph), in/out line calls | In/out/close done. Speed is a rough estimate (see limitations). |
| Extra | Pose, hit detection, stroke labels, overlay video | Working on `main` |
| Next | Phone-video ingest, one-pass fast pipeline, serve speed and serve in/out, in-app processing | Planned |

## How it works

1. **Calibrate.** The user clicks 4 known ground points on a frame. A homography maps image pixels to court feet. It is valid only for points on the ground (player feet, bounce points), not for a ball in the air.
2. **Players.** YOLOv8n detects people. The foot point (bottom-center of the box) is mapped to feet, filtered to the court plus margins, and one player per side of the net is kept.
3. **Ball.** A YOLOv8n model fine-tuned on labeled frames (`models/best.pt`) detects the ball. The track is cleaned (jump rejection, stationary rejection, short-gap interpolation).
4. **Bounces.** A bounce is a local maximum of image y (lowest point on screen) with a drop before and a rise after. Bounce pixels are mapped to feet and classified `in`, `out` or `close`.
5. **Speed.** Estimated from the distance between consecutive bounces on opposite sides of the net, divided by the time between them.
6. **Pose.** `yolov8n-pose.pt` gives 17 keypoints per person. Only the near player is reliable.
7. **Hits.** A hit is a ball direction change close to a player's wrist.
8. **Strokes.** A separate YOLO detector (`models/strokedetection.pt`) labels forehand, backhand and serve events over a video.
9. **Overlay.** One renderer draws the ball trail, bounce dots, player rings, pose skeletons and stroke labels onto a video.

### Coordinate system (feet)

Origin at the near-left doubles corner. x runs across the 36 ft width, y along the 78 ft length. The net is at y = 39. Singles sidelines are at x = 4.5 and 31.5. Service lines are at y = 18 and 60. "Near" means y < 39 and "far" means y >= 39.

### Calibration presets (click order: near-left, near-right, far-right, far-left, as seen on screen)

| Preset | Points (x, y) feet |
|---|---|
| `singles_corners` (default) | (4.5, 0), (31.5, 0), (31.5, 78), (4.5, 78) |
| `doubles_corners` | (0, 0), (36, 0), (36, 78), (0, 78) |
| `service_box_corners` | (4.5, 18), (31.5, 18), (31.5, 60), (4.5, 60) |

Four points give an exact fit, so click errors are not averaged out. Calibration JSON keys: `version` (1), `preset`, `pixel_points`, `court_points`, `homography`, `frame_width`, `frame_height`, `video_name`, `created`. A saved calibration is only valid if the camera has not moved and the resolution is the same.

## Repository layout

```
app.py                      Streamlit entry point (glue only): tabs Setup, Calibrate, Players, Ball, Developer tools
courtvision/
  video_io.py               video reading, metadata, get_frame
  calibration.py            court model, presets, homography math, overlay and top-down drawing, JSON save/load
  detection.py              PlayerDetector, BallDetector, PoseDetector, classify_detections, select_players,
                            select_pose_players, process_video
  analysis.py               clean_positions, build_heatmap, render_heatmap
  ball_tracking.py          clean_ball_track, summarize_track, detect_bounces, bounces_to_court,
                            estimate_speeds, detect_hits
  overlay.py                render_overlay (the single video renderer)
  ui/                       one render_* function per section:
                            upload_ui, calibration_ui, click_test, detection_ui, analysis_ui,
                            heatmap_ui, ball_ui, bounce_ui, overlay_ui, pose_ui, stroke_ui
scripts/
  extract_frames.py         every Nth frame, for ball labeling
  extract_impact_frames.py  frames at listed frame numbers, for stroke labeling
  process_ball.py           ball detection over a video -> pixel CSV
  process_pose.py           filtered pose extraction -> wide CSV
  extract_strokes.py        stroke detector over a video -> JSON events
  measure_ball_hits.py      hit-rate evaluation on frames not used for training
  render_overlay.py         command-line overlay renderer
  check_duplicates.py       duplicate widget keys, subheaders and render_* calls
tests/                      pytest suite (run with the .venv interpreter)
models/                     weights (git-ignored)
data/                       videos, CSVs, JSON, frames (git-ignored)
docs/dev_log.md             session-by-session log
```

## Setup (Windows, PowerShell)

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-dev.txt     # pytest (kept off the cloud build)
streamlit run app.py
```

- Always run tests with the venv interpreter: `python -m pytest -q tests`. The system Python lacks ultralytics and fails at collection.
- A new terminal does not have the venv active. If `python` says "not found" (the Microsoft Store shortcut), run `.venv\Scripts\Activate.ps1` first. Never replace `$env:Path` wholesale, only append with `+=`.
- **ffmpeg** (optional locally, needed for browser-playable overlays): `winget install ffmpeg`, then restart VS Code so new terminals see it. Without it the overlay is written as `mp4v`, which most browsers will not play. The renderer finds it with `shutil.which("ffmpeg")`.
- Python: the live app is pinned to 3.11. The project targets 3.10+. (Local interpreter reported 3.15.1 during development, which worked, but if a library will not install, check the version first.)
- `requirements.txt` must use `opencv-python-headless` (never `opencv-python`). `packages.txt` contains `libgl1` and `libglib2.0-0`, which fixed the OpenCV import crash on Streamlit Cloud.

## Models

| File | What it is | How it was made |
|---|---|---|
| `yolov8n.pt` | Players | Stock weights, downloaded automatically |
| `yolov8n-pose.pt` | Pose | Stock weights, downloaded automatically |
| `models/best.pt` | Ball | YOLOv8n fine-tuned in Colab (T4) on 172 hand-reviewed frames labeled in Roboflow, `imgsz=1280`, single class `tennis ball` |
| `models/strokedetection.pt` | Strokes | YOLOv8n object detector trained in Colab on frames at the moment of contact, near player only, no horizontal flip. Classes: forehand, backhand, serve (check `data.yaml` of the shipped weights for whether volley is still present) |

All `.pt` files and the `models/` folder are git-ignored, so they are absent on the live app and in a fresh clone. Back them up outside the repo.

Training notes: do not resize the ball dataset below 1280 (the ball is a few pixels wide), disable flip augmentation for strokes (`fliplr=0.0`), and keep frames from the same hit in the same split. For left-handed clips, mirror the whole video with ffmpeg (`-vf hflip`) before running every step, and do not mix mirrored and unmirrored frames in one dataset.

## Pipeline and file formats

Heavy inference runs locally. The app loads the resulting files.

```
python scripts/process_ball.py   --video data/sample_clips/sample.mp4 --step 2 --out data/ball_detections.csv
python scripts/process_pose.py   --video data/sample_clips/sample.mp4 --calibration data/calibration.json --step 4 --out data/pose.csv
python scripts/extract_strokes.py --model models/strokedetection.pt --video data/sample_clips/sample.mp4 --output data/sample_strokes.json
python scripts/render_overlay.py --video data/sample_clips/sample.mp4 --ball-csv data/ball_detections.csv --pose-csv data/pose.csv --calibration data/calibration.json --start 30 --end 50 --out data/overlay.mp4 --force
```

| File | Columns / shape |
|---|---|
| Ball CSV | `frame_index, time_sec, detected, confidence, center_x_px, center_y_px, bbox_x1, bbox_y1, bbox_x2, bbox_y2` (pixels only; misses have `detected = 0`) |
| Player CSV (from "Analyze clip") | `frame_index, time_sec, side, confidence, foot_x_px, foot_y_px, court_x_ft, court_y_ft` |
| Pose CSV | `frame_index, time_sec, side, court_x_ft, court_y_ft, foot_source`, then `<keypoint>_x, _y, _c` for the 17 COCO keypoints (empty, not 0, when missing) |
| Bounce table | `frame_index, time_sec, x_px, y_px, drop_px, rise_px`, plus `court_x_ft, court_y_ft, on_court, call, distance_to_line_ft` after mapping |
| Speed table | `start_frame, end_frame, dt_s, distance_ft, speed_mph, kind` |
| Hits | `frame_index, time_sec, side, hitting_wrist, ball_x_px, ball_y_px, angle_deg, wrist_dist_torso` |
| Strokes JSON | list of `{stroke, start_frame, peak_frame, end_frame, timestamp_sec, conf}` |

`frame_index` is always the ORIGINAL frame number in the source video, and `time_sec = frame_index / fps`. Every layer is synchronized by time, never by row order. All inputs for one render must come from the same video file (a mirrored copy counts as a different file).

Track statuses from `clean_ball_track`: `detected`, `rejected_jump`, `rejected_stationary`, `interpolated`, `missing`.

### Default parameters

| Area | Defaults |
|---|---|
| Player filter (`classify_detections`) | margin 4 ft beyond sidelines, 25 ft behind baselines, singles keeps one per side |
| Heatmap | margins 6 ft sides, 20 ft behind baselines; blur 1 to 6 ft |
| Ball cleaning | `max_speed_px_s=6000`, `stationary_radius_px=6`, `stationary_min_s=1.0`, `max_gap_s=0.2` |
| Bounces | `min_drop_px=25`, `min_rise_px=25`, `window_s=0.15`, `min_gap_s=0.3`; windows use `time_sec`, and no bounce is detected across a gap over 0.1 s |
| Line calls | `in` / `out` / `close`, close band 1.0 ft, singles or doubles lines, signed distance to the line |
| Speed | opposite sides of the net, distance at least 20 ft, dt at most 2.0 s; `mph = ft / s * 0.681818` |
| Hits | `angle_deg=30`, `window_s=0.1`, `max_wrist_dist_torso=1.5`, `min_gap_s=0.4` |
| Overlay | ball gaps interpolated up to 0.2 s, players 0.6 s, pose 0.3 s; trail 0.3 s; bounce dot held 1.0 s; renders capped at 60 s per range; downscaled to 720 high |

## App tabs

- **Setup:** upload (`.mp4`, 50 MB cap), metadata, frame scrubber with jump-to-frame box, time box and +/-1 and +/-10 buttons.
- **Calibrate:** corner clicks (preset dropdown), reprojection error, court overlay check, save/load JSON.
- **Players:** "Analyze clip" (per-frame player detection to CSV) and the heatmap (also works from an uploaded CSV with no video).
- **Ball:** ball test, bounce map (upload a ball CSV), in/out/close with band slider, speed table, annotated overlay renderer, stroke dashboard.
- **Developer tools:** click test, single-frame player detection, pose test.

Sections that need a calibration show "Calibrate first". Widget keys and session-state keys are stable on purpose (changing a key resets state). `scripts/check_duplicates.py` guards against duplicates.

## Measured results

All on one clip (see [Data](#data-and-ethics)). Counts are small, so these are not accuracy claims for other footage.

| Measurement | Result |
|---|---|
| Calibration sensitivity | A couple of inches depending on click placement, worse on the far side (one pixel is about 1.5 to 2 ft there) |
| Ball model, test split | mAP50 0.838, precision 0.783, recall 0.882 (about 17 balls, optimistic) |
| Ball detector, 50 frames not used for training | Hit rate 93.2% (41 of 44 visible), precision 95.3% (41 of 43). Failures: ball against the net tape, ball held by a coach |
| Ball processing speed | 13.3 fps on laptop CPU at `imgsz=1280` (4501 frames, step 2, 339 s) |
| Detection rate over the whole clip | 81.8% of sampled frames (includes dead time between points) |
| Track cleaning (video 1) | 3631 detected, 326 interpolated, 53 rejected as jumps, 491 missing |
| Bounces (video 1) | 51 candidates: 39 in, 9 out, 3 close. 5 of 5 checked by eye were real. Of the 12 out/close calls checked by eye, 12 were real bounces and 11 calls were correct (the miss was a ball occluded by players). The 39 "in" calls were not verified |
| Cloud inference | About 5 s per player frame on Streamlit Cloud CPU, so heavy processing stays local |
| Player pose | Near player: skeleton and ankle keypoints reliable (confidence above 0.8 on checked frames). Far player: usually not detected |
| Strokes | Qualitatively very good on the test clip; the known error is follow-throughs finishing over the shoulder being read as backhand. Not yet measured as "X of N correct" |

## Known limitations

- **One development clip.** Video 1 is an imported YouTube clip (60 fps, about 150 s). Other clips (including a 30 fps sample4) have only been run partially. Nothing is verified on fence-mounted phone footage.
- **Far-side depth is over-estimated.** The far player appears at y of about 95 to 103 ft where a pro would stand around 10 ft behind the baseline. Causes: homography extrapolation, tiny pixel size, box-bottom foot point. Not fixed. Multi-point calibration with held-out points and ankle keypoints are the planned fixes.
- **Bystander selection.** `select_players` picks by confidence, so a person at the edge of the court can be picked as the far player.
- **Near player clipped** at the bottom frame edge, so real positions are further back than the data shows.
- **Ball track.** On sunny or glary clips the ball can jump to bright spots in the stands, and far-side bounces are often missed. Bounce thresholds were tuned on one clip at 60 fps and are unverified at 30 fps, other angles, or sideline views.
- **Serves.** The ball is fast and often missed, so serve landings and serve speed are unreliable. Server bounces before the serve add false bounces.
- **Speed estimates** use horizontal bounce-to-bounce distance, ignore height, and include the slowdown at each bounce, so they are underestimates. The first unfiltered run gave a median of 14.3 mph (30 pairs), which is not believable for pros. Pairs spanning a missed bounce or a racket hit are the main cause. The cross-net filter has not been re-evaluated on real data.
- **Line calls** are a few inches at best. "On court" in the bounce table uses margins and is not the same as an in call.
- **Camera angle.** Calibration works at any angle in principle (the homography is projective), but click-order wording, error that varies with viewing direction, and the bounce rule assume a behind-the-baseline view. A "close band that widens with pixel uncertainty" and landmark-based calibration were drafted but not built.
- **Hosting.** The live app has no GPU, no `best.pt`, no `strokedetection.pt` and no ffmpeg, so ball, pose, stroke and overlay features run locally.
- Code health: `_interpolate_pose_keypoint` exists in both `ball_tracking.py` and `overlay.py` (same behavior, different parameter name and tolerance spelling, to be merged into a shared module). `courtvision/ball_tracking.py` is over 1,100 lines and should be split before more is added.

## Hosting and what runs where

| Step | Where |
|---|---|
| Ball, pose, stroke, player-analysis inference | Local (laptop CPU) or Colab GPU |
| Cleaning, bounces, calls, speed, heatmap | Anywhere (pandas and NumPy, fast) |
| Overlay rendering | Local (needs ffmpeg for browser playback) |

Design: process offline, view online. A faster host (GPU) is future work; options considered are Hugging Face Spaces, a tunnel to the laptop for demos, or a rented GPU. Check current pricing before choosing.

## Data and ethics

- Development footage is imported from YouTube and belongs to its owners. Keep videos, extracted frames, labeled datasets and weights trained from them out of git (they are under `data/` and `models/`, both ignored). Credit the source in the write-up and describe it as development data used for education.
- Labeling projects on Roboflow free tier may be public. Check for a private option before uploading footage you do not own, or label locally (CVAT, labelImg).
- Never put an API key in the repo. Roboflow snippets go in Colab only.

## Git workflow

- Commit after every working step, with `-m`. Convention: `feat:`, `fix:`, `refactor:`, `test:`, `chore:`, `docs:`.
- `git restore .` deletes uncommitted work permanently. Use `git stash` when unsure.
- Check `git status` before `git add`. `data/`, `models/`, `*.pt` and `.venv` must never be staged.
- If the live app shows an error that does not match the code and the push is confirmed, reboot it (Manage app, Reboot).

Branches:

| Branch | Contents |
|---|---|
| `main` | Current good state, including hit detection, pose, strokes and the overlay with stroke labels |
| `tracker-redesign`, `tracker-redesign-backup` | A rewritten ball tracker (velocity-extrapolation gate, stationary-reflection rejection, JSONL diagnostics, `scripts/track_report.py`). Not merged. On video 1 it matched 50 of the 51 reference bounces; on a 30 fps clip it fragmented the track and found only 3 bounces. Its re-run was too slow and silent to finish |
| `backup-before-undo` | Shot classification (serve, overhead, volley, forehand, backhand from pose geometry), `export_hits.py` and serve-position tuning, removed from `main` on purpose |

## Testing

```
python -m pytest -q tests
ruff check --select F401,F811 app.py courtvision scripts
python scripts/check_duplicates.py
```

Expected checker output: `__init__` repeated (one per detector class), `update_progress` repeated (two UI files), and the `_interpolate_pose_keypoint` pair above. Everything else is a real finding. Tests use synthetic homographies, DataFrames and tiny videos, and mocked models (no weights needed). Tests must pass in full with none skipped.

## Roadmap

1. Ball track fixes in small steps, each checked against the 51 reference bounces on video 1: gap-aware jump limit, a court-region filter built from the calibration, a parabola smoothness check split at bounces and hits.
2. Drop pre-serve bounces (using stroke events and the server's foot position).
3. Phone-video ingest script: normalize iPhone `.MOV` (HEVC) to constant-fps H.264 `.mp4`, apply rotation, cap size. (HEIC is a photo format and is not needed for video.)
4. One-pass pipeline: decode each frame once and run ball, pose and strokes together, cropped to the court, with progress output and incremental writes. Measure fps before and after. Consider ONNX or OpenVINO export and a Colab or GPU worker.
5. In-app run buttons for ball, pose and strokes.
6. Serve speed and serve in/out: dense processing around serves, time from contact to landing, deuce or ad from the server's foot position, a target box on the opposite side of the center line.
7. Far-side depth fix via multi-point calibration, and measure stroke accuracy as "X of N correct".
8. Design pass (theme, hidden developer tools, results-first layout), ISP write-up, phone-clip test set.

Parked: spin estimation, far-player strokes (crop and upscale), multi-angle calibration, a custom front end.

## Notes for AI assistants working on this repo

- The owner is a high school student who edits code through GitHub Copilot in VS Code, and needs to be able to explain every part. Explain reasoning, keep answers concise, and write Copilot prompts, not code, unless asked.
- Prompt format that works: state exact files to touch, ask for a 3-bullet plan first and wait for approval, then approve with a list of added requirements. Always require the FULL suite to pass with nothing skipped, only named files modified, and no changes to `requirements.txt` or `packages.txt`.
- Refactors are pure moves with unchanged widget and session-state keys, one section per prompt.
- Copilot tends to over-edit, drop tests from the run, and report narrow validation. Check `git diff --stat` and ask for the full-suite result.
- State what is measured versus assumed. Report counts as "X of N", not percentages, for small samples. Do not claim accuracy on footage that has not been tested.
- Commands are PowerShell. Give them one at a time.
# Bounce regression investigation

**Scope:** Read-only investigation. No application code, thresholds, or existing data were changed. The previous implementation was run from a detached temporary worktree at `HEAD` (`0684995615660ef4e2553884fb1d0969332abc01`).

## Finding

This is a confirmed tracking-to-bounce regression for `sample4.mp4`, not a bounce-map rendering or CSV-schema failure. On the same 1,800-row raw CSV, the previous cleaner supplies 1,777 observations to the bounce detector and produces 14 candidates. The current validated tracker supplies 422 observations and produces zero. The same zero results without calibration filtering, so the court filter is not the cause.

The bounce detector's implementation and parameters are unchanged from `HEAD` (AST comparison is identical). The regression was introduced in the new tracking/consumer path: the old cleaner's lightly filtered trajectory was replaced by the stricter validated track, and the live bounce UI now supplies the saved homography to that tracker. This removes many observations and breaks local time windows around otherwise still-accepted bounce-frame observations.

## Pipeline and data flow

```text
Video -> YOLO candidate inference (only when processing a video)
      -> scripts/process_ball.py
         CSV: original raw detection columns + tracking_* columns
         JSONL: per-frame tracker diagnostics

Live Bounce map:
uploaded ball_detections4.csv (raw, legacy schema; no tracking_* columns)
      -> infer FPS from frame_index / time_sec; pass session calibration
      -> validated_ball_track()
      -> clean_ball_track() [because uploaded CSV has no validated columns]
      -> detect_bounces()
      -> session_state["bounce_candidates"]
      -> bounces_to_court()
      -> session_state["bounce_result"]
      -> on-court filter (unless "Show off-court candidates") -> map/table
```

The bounce UI does not run YOLO and does not read a saved bounce-events file. Its event data is stored in Streamlit session state, not persisted to disk. The overlay UI reuses the same uploaded CSV and validated-track helper; it reads `bounce_result` when present, otherwise detects and maps candidates itself.

Relevant code:

- Raw inference and backward-compatible single-candidate API: [`BallDetector.detect_ball_candidates()`](../../courtvision/detection.py#L189), [`BallDetector.detect_ball()`](../../courtvision/detection.py#L175). The uploaded `ball_detections4.csv` has only one raw candidate per sampled frame.
- Processing output schema and writes: [`RESULT_COLUMNS`](../../scripts/process_ball.py#L18), [`_run()`](../../scripts/process_ball.py#L62), tracker invocation at [line 202](../../scripts/process_ball.py#L202), tracking columns at [lines 232–235](../../scripts/process_ball.py#L232), diagnostics JSONL at [line 256](../../scripts/process_ball.py#L256). No processed/validated CSV for sample4 was present in `data/`; the app validates the raw upload in memory.
- Live upload, FPS, validation, and candidate calculation: [`render_bounce_map()`](../../courtvision/ui/bounce_ui.py#L38), FPS inference at [lines 108–111](../../courtvision/ui/bounce_ui.py#L108), tracker/detector call at [lines 114–119](../../courtvision/ui/bounce_ui.py#L114).
- Candidate/result session storage and court mapping: [`bounce_candidates`](../../courtvision/ui/bounce_ui.py#L124), [`bounces_to_court()`](../../courtvision/ui/bounce_ui.py#L134), [`bounce_result`](../../courtvision/ui/bounce_ui.py#L143), default on-court display filter at [line 164](../../courtvision/ui/bounce_ui.py#L164).
- Overlay consumer: [`render_overlay_section()`](../../courtvision/ui/overlay_ui.py#L133), validated track at [line 215](../../courtvision/ui/overlay_ui.py#L215), fallback bounce detection at [line 231](../../courtvision/ui/overlay_ui.py#L231). Offline renderer follows the same path in [`scripts/render_overlay.py`](../../scripts/render_overlay.py#L122).
- Tracker and detector: [`clean_ball_track()`](../../courtvision/ball_tracking.py#L49), [`validated_ball_track()`](../../courtvision/ball_tracking.py#L854), [`detect_bounces()`](../../courtvision/ball_tracking.py#L1022), eligible statuses at [line 1050](../../courtvision/ball_tracking.py#L1050), minimum drop/rise check at [line 1147](../../courtvision/ball_tracking.py#L1147), and court mapping in [`bounces_to_court()`](../../courtvision/ball_tracking.py#L1546).

## Same-video comparison

Verified inputs: `data/sample_clips/sample4.mp4` is 30 FPS, 3,600 frames, 640×360. `data/ball_detections4.csv` contains 1,800 rows, frame indices 0–3598 sampled every 2 video frames, and timestamps equal to `frame_index / 30`. `data/calibration4.json` names `sample4.mp4` and matches 640×360. The UI's inferred FPS is 30.

| Stage | Previous implementation (HEAD) | Current validated path (calibration4) |
|---|---:|---:|
| Raw CSV observations / `detected=1` | 1,800 / 1,800 | 1,800 / 1,800 |
| Track observations eligible to bounce detector (`detected` or `interpolated`, finite x/y) | 1,777 | 422 |
| Tracker rejections | 23 jumps | 1,257 stationary; 109 jumps; 12 outside court |
| Continuous detector segments (split at time gap > 0.1 s) | 24 | 154 |
| Smoothed local maxima examined | 214 | 9 |
| Maxima lacking a complete ±0.15 s window | 7 | 6 |
| Maxima with a usable window | 207 | 3 |
| Usable-window maxima failing minimum drop | 173 | 3 |
| Usable-window maxima failing minimum rise | 178 | 1 |
| Qualified before grouping | 14 | 0 |
| Final grouped bounce candidates | **14** | **0** |
| Previous events surviving current court mapping (on-court) | 11 of 14 | — |

Drop- and rise-failure counts overlap. Of the three current usable windows, two fail only the 25-pixel drop requirement and one fails both drop and rise. No current candidate reaches grouping or court mapping.

The app's default on-court filter is downstream of candidate detection. Since the current candidate set is already empty, UI filtering cannot explain the zero. Replaying current tracking without a homography also yields zero candidates (428 eligible observations), ruling out calibration as the primary cause.

Additional same-input results show the impact is not limited to sample4: prior/current-no-calibration bounce counts are 51/27 for `ball_detections.csv`, 21/1 for `ball_detections2.csv`, 67/10 for `ball_detections3.csv`, and 14/0 for `ball_detections4.csv`. Calibration was only applied in this comparison where its recorded video name matched the corresponding sample clip.

## Where the events are lost

The count first falls sharply in `clean_ball_track()`: current sample4 tracking marks 1,257 rows `rejected_stationary`, 109 `rejected_jump`, and 12 `rejected_outside_court`, leaving 422 eligible observations instead of the previous track's 1,777. The bounce detector then splits those survivors into 154 short segments because it will not evaluate across gaps greater than 0.1 seconds. Only 3 of 9 local maxima have the required before/after time window, and all 3 fail the minimum vertical excursion. The result is an empty candidate DataFrame, which the UI stores and maps as empty.

Representative previous candidates:

| Frame / time | Prior candidate | Current status at that frame | Context |
|---|---|---|---|
| 500 / 16.667 s | 261.7 px y; drop 90.6, rise 28.8 | `detected` | Still no current before-window: preceding static-looking observation at frame 494 is rejected, so the surrounding arc is split. |
| 576 / 19.200 s | 267.8 px y; drop 85.4, rise 29.8 | `detected` | Nearby observations at frames 570–572 and 580 are rejected stationary, leaving no ±0.15 s window. |
| 618 / 20.600 s | 284.0 px y; drop/rise ≈114.9 | `detected` | Frames 612–616 and 624 are rejected stationary; the event point remains, but its context is gone. |
| 1232 / 41.067 s | 273.8 px y; drop 105.4, rise 40.6 | `rejected_jump` | This prior event observation and adjacent trajectory samples are rejected as inconsistent jumps. |
| 1396 / 46.533 s | 277.1 px y; drop 27.6, rise 93.0 | `detected` | Nearby frames 1390–1392 and 1400–1402 are rejected as jumps; local window continuity is lost. |

Thus, both outright rejection of bounce observations and rejection of their temporal neighbors contribute. Of the 14 prior event-frame observations, 11 remain `detected`; 3 are rejected (frames 352 and 1522 stationary, frame 1232 jump). Even the retained event points no longer have enough accepted context for the unchanged detector.

## Existing output and UI/cache checks

- `data/bounce_check.csv` contains 51 rows and matches the previous HEAD track/detector output exactly for `data/ball_detections.csv` (all six detector columns and frame sequence). That CSV covers the 60 FPS, 150-second `sample.mp4` dataset; it is **not** a sample4 bounce file and is not read by the live UI.
- No sample4 validated tracking CSV or sample4 bounce-output file existed before this investigation. The 14 sample4 prior events were reproduced in the isolated worktree; the comparison CSVs here are diagnostic outputs.
- `detect_bounces()` is AST-identical to HEAD, including status eligibility (`detected`, `interpolated`), 0.1-second segmentation, ±0.15-second windows, 25-pixel drop/rise thresholds, and 0.3-second grouping. This is not a changed-column incompatibility.
- Bounce candidates are cached in session state keyed by uploaded CSV content and calibration. This could preserve an old result during a live session, but cannot account for the zero in the fresh deterministic replay; the candidate count is zero before mapping/storage.

## Confirmed findings vs. hypotheses

**Confirmed**

- Previous HEAD code produces 14 sample4 candidates from the exact raw CSV; current tracking produces zero using the exact matching calibration.
- `detect_bounces()` did not change; the `clean_ball_track()` replacement and its use by `bounce_ui.py` are the causal path.
- The raw CSV sampling and inferred FPS are consistent. The saved calibration identifies the correct sample4 video and dimensions.
- The zero occurs before `bounces_to_court()`, rendering, and the UI on-court filter.

**Not confirmed**

- The 14 old candidates are not all verified physical contacts. Two lie at repeated stationary coordinates and map far off court; the calibration maps 11 of 14 on court, but an on-court projection alone does not prove a bounce. Spot-checks show candidate locations during active play, but individual low-resolution frames are not sufficient to certify every contact.
- The tracker rejections are not all false negatives: stationary background detections are a target false-positive class. The evidence confirms the filtering is too destructive for downstream bounce windows, but does not establish which rejected points should be restored.

## Smallest recommended fix (not implemented)

Keep the bounce detector and calibration unchanged initially. Adjust the authoritative tracker/consumer contract so locally supported bounce arcs retain enough genuine observations to satisfy the detector's time window, while stationary reflections and predicted-only positions remain ineligible. Add a same-input regression test for sample4 that checks nonzero candidates at visually reviewed contacts and verifies the rejected background examples remain excluded. Do not simply restore all 14 previous events or count predicted coordinates as genuine detections.

## Diagnostic artifacts

- [`sample4_frame_comparison.csv`](./sample4_frame_comparison.csv): all raw rows with previous/current tracking status, coordinates, rejection reason, and prior/current bounce-frame flags.
- [`sample4_previous_bounce_events.csv`](./sample4_previous_bounce_events.csv): all 14 prior candidates and current disposition of each event-frame observation.
- [`sample4_bounce_stage_comparison.csv`](./sample4_bounce_stage_comparison.csv): old/current counts at the detector's internal stages.
- [`sample4_bounce_stage_audit.csv`](./sample4_bounce_stage_audit.csv): current local-maximum candidates and why each fails.
- [`sample4_previous_bounce_stage_audit.csv`](./sample4_previous_bounce_stage_audit.csv): corresponding prior-track audit.
- [`dataset_bounce_counts.csv`](./dataset_bounce_counts.csv): prior/current counts across all four saved raw detection CSVs.
- [`diagnostic_manifest.json`](./diagnostic_manifest.json): input hashes, video/calibration identity, and worktree provenance.

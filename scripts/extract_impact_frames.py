"""Extract full-resolution video frames around labeled impact moments."""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np


def _parse_offsets(value: str) -> list[int]:
    try:
        offsets = [int(part.strip()) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "offsets must be comma-separated integers"
        ) from error
    if not offsets:
        raise argparse.ArgumentTypeError("at least one offset is required")
    if len(set(offsets)) != len(offsets):
        raise argparse.ArgumentTypeError("offsets must not contain duplicates")
    return offsets


def _read_frame_numbers(path: Path) -> tuple[list[int], int]:
    try:
        if path.suffix.lower() == ".csv":
            with path.open(newline="", encoding="utf-8-sig") as frame_file:
                reader = csv.reader(frame_file)
                try:
                    header = next(reader)
                except StopIteration as error:
                    raise ValueError(
                        f"frames file '{path}' has no usable frame numbers."
                    ) from error
                header = [column.strip() for column in header]
                if "frame_index" not in header:
                    raise ValueError(
                        f"frames CSV '{path}' is missing the frame_index column."
                    )
                frame_column = header.index("frame_index")
                numbers, skipped = _parse_frame_rows(
                    row[frame_column] if frame_column < len(row) else ""
                    for row in reader
                )
        else:
            with path.open(encoding="utf-8-sig") as frame_file:
                numbers, skipped = _parse_frame_rows(frame_file)
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise ValueError(f"could not read frames file '{path}': {error}") from error

    if not numbers:
        raise ValueError(
            f"frames file '{path}' has no usable frame numbers "
            f"({skipped} blank, negative, or non-numeric entries skipped)."
        )
    return sorted(set(numbers)), skipped


def _parse_frame_rows(rows) -> tuple[list[int], int]:
    numbers = []
    skipped = 0
    for row in rows:
        value = row.strip()
        try:
            frame_number = int(value)
        except (TypeError, ValueError, OverflowError):
            skipped += 1
            continue
        if frame_number < 0:
            skipped += 1
            continue
        numbers.append(frame_number)
    return numbers, skipped


def _run(args: argparse.Namespace) -> int:
    video_path = Path(args.video)
    frames_path = Path(args.frames)
    for label, path in (("video", video_path), ("frames file", frames_path)):
        if not path.is_file():
            print(f"Error: {label} not found: {path}", file=sys.stderr)
            return 1

    try:
        frame_numbers, invalid_entries = _read_frame_numbers(frames_path)
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        print(f"Error: could not open video: {video_path}", file=sys.stderr)
        return 1

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not np.isfinite(fps) or fps <= 0 or frame_count <= 0:
            print(
                f"Error: video has no valid frame rate or readable frame count: "
                f"{video_path}",
                file=sys.stderr,
            )
            return 1

        output_dir = Path(args.out)
        image_targets = []
        out_of_range = 0
        for hit_frame in frame_numbers:
            for offset in args.offsets:
                frame_index = hit_frame + offset
                if frame_index < 0 or frame_index >= frame_count:
                    out_of_range += 1
                    continue
                image_targets.append(
                    (hit_frame, offset, frame_index, output_dir / (
                        f"impact_{hit_frame:06d}_{offset}.jpg"
                    ))
                )

        index_path = output_dir / "index.csv"
        targets = [target[3] for target in image_targets] + [index_path]
        existing_count = sum(path.exists() for path in targets)
        if existing_count and not args.force:
            print(
                f"Error: refusing to overwrite {existing_count} existing file(s) "
                f"in '{output_dir}'. Pass --force to replace them.",
                file=sys.stderr,
            )
            return 1

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            print(
                f"Error: could not create output folder '{output_dir}': {error}",
                file=sys.stderr,
            )
            return 1

        index_rows = []
        for hit_frame, offset, frame_index, image_path in image_targets:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
            if not success:
                print(
                    f"Error: could not read video frame {frame_index}.",
                    file=sys.stderr,
                )
                return 1
            try:
                written = cv2.imwrite(
                    str(image_path),
                    frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
            except cv2.error as error:
                print(
                    f"Error: could not save image '{image_path}': {error}",
                    file=sys.stderr,
                )
                return 1
            if not written:
                print(f"Error: could not save image '{image_path}'.", file=sys.stderr)
                return 1
            index_rows.append(
                {
                    "file": image_path.name,
                    "hit_frame": hit_frame,
                    "offset": offset,
                    "time_sec": frame_index / fps,
                }
            )

        try:
            with index_path.open(
                "w",
                newline="",
                encoding="utf-8",
            ) as index_file:
                writer = csv.DictWriter(
                    index_file,
                    fieldnames=("file", "hit_frame", "offset", "time_sec"),
                )
                writer.writeheader()
                writer.writerows(index_rows)
        except OSError as error:
            print(
                f"Error: could not write index file '{index_path}': {error}",
                file=sys.stderr,
            )
            return 1

        print(f"Saved {len(index_rows)} images.")
        print(f"Skipped {out_of_range} out-of-range frame(s).")
        print(f"Skipped {invalid_entries} invalid frame number(s).")
        print(f"Index saved to '{index_path}'.")
        return 0
    finally:
        capture.release()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract frames around video impact moments for labeling."
    )
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument(
        "--frames",
        required=True,
        help="CSV with a frame_index column or text file of frame numbers.",
    )
    parser.add_argument(
        "--out",
        default="data/impact_frames",
        help="Output directory (default: data/impact_frames).",
    )
    parser.add_argument(
        "--offsets",
        type=_parse_offsets,
        default=[0],
        help="Comma-separated frame offsets (default: 0).",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing files.")
    return _run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())

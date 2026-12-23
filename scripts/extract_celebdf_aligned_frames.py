#!/usr/bin/env python3

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from utils.crop_align import OpenFaceAligner


REAL_VIDEO_RE = re.compile(r'^(id\d+)_(\d+)$')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Extract aligned CelebDF face frames for each real video and its matching fake videos.'
    )
    parser.add_argument(
        '--real-root',
        type=Path,
        default=Path('/home/wsl/datasets/celebdf/Celeb-real'),
        help='Directory containing real videos.'
    )
    parser.add_argument(
        '--fake-root',
        type=Path,
        default=Path('/home/wsl/datasets/celebdf/Celeb-synthesis'),
        help='Directory containing fake videos.'
    )
    parser.add_argument(
        '--output-root',
        type=Path,
        default=Path('/home/wsl/datasets/celebdf_aligned'),
        help='Directory where aligned frames will be written.'
    )
    parser.add_argument(
        '--n-frames',
        type=int,
        default=20,
        help='Number of aligned frames to save per video pair.'
    )
    parser.add_argument(
        '--image-size',
        type=int,
        default=224,
        help='Aligned face crop size.'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        help='Device used by the face detector.'
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Overwrite existing aligned frames.'
    )
    return parser.parse_args()


def parse_real_video(video_path: Path) -> tuple[str, str] | None:
    match = REAL_VIDEO_RE.match(video_path.stem)
    if match is None:
        return None
    return match.group(1), match.group(2)


def find_matching_fake_videos(fake_root: Path, target_id: str, video_id: str) -> list[Path]:
    pattern = f'{target_id}_*_{video_id}.mp4'
    return sorted(fake_root.rglob(pattern))


def get_frame_count(video_path: Path) -> int:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            return 0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        return max(frame_count, 0)
    finally:
        capture.release()


def sample_pair_indices(real_count: int, fake_count: int, n_frames: int) -> list[tuple[int, int]]:
    available = min(real_count, fake_count)
    if available <= 0:
        return []

    sample_count = min(n_frames, available)
    if sample_count == 1:
        middle = available // 2
        return [(middle, middle)]

    ratios = np.linspace(0.0, 1.0, num=sample_count)
    pair_indices: list[tuple[int, int]] = []

    for ratio in ratios:
        real_index = int(round(ratio * (real_count - 1)))
        fake_index = int(round(ratio * (fake_count - 1)))
        pair_indices.append((real_index, fake_index))

    return pair_indices


def read_frame(capture: cv2.VideoCapture, frame_index: int) -> np.ndarray | None:
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    if not ok or frame is None:
        return None
    return frame


def save_aligned_frame(frame_bgr: np.ndarray, save_path: Path, aligner: OpenFaceAligner) -> bool:
    aligned = aligner.align(frame_bgr)
    if aligned is None:
        return False

    save_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(save_path), aligned)


def build_real_frame_cache(
    real_video: Path,
    aligner: OpenFaceAligner,
    needed_indices: list[int],
) -> dict[int, np.ndarray]:
    cache: dict[int, np.ndarray] = {}
    if not needed_indices:
        return cache

    capture = cv2.VideoCapture(str(real_video))
    try:
        if not capture.isOpened():
            return cache

        for frame_index in sorted(set(needed_indices)):
            frame_bgr = read_frame(capture, frame_index)
            if frame_bgr is None:
                continue

            aligned = aligner.align(frame_bgr)
            if aligned is not None:
                cache[frame_index] = aligned
    finally:
        capture.release()

    return cache


def process_video_pair(
    target_id: str,
    video_id: str,
    source_id: str,
    fake_video: Path,
    output_root: Path,
    aligner: OpenFaceAligner,
    overwrite: bool,
    pair_indices: list[tuple[int, int]],
    real_frame_cache: dict[int, np.ndarray] | None = None,
) -> tuple[int, int]:
    if not pair_indices:
        return 0, 0

    target_dir = output_root / target_id
    target_dir.mkdir(parents=True, exist_ok=True)

    fake_capture = cv2.VideoCapture(str(fake_video))

    saved_real = 0
    saved_fake = 0

    try:
        if not fake_capture.isOpened():
            return 0, 0

        for pair_index, (real_index, fake_index) in enumerate(pair_indices):
            real_name = f'{target_id}_{source_id}_{video_id}_{pair_index:04d}_real.png'
            fake_name = f'{target_id}_{source_id}_{video_id}_{pair_index:04d}_fake.png'
            real_path = target_dir / real_name
            fake_path = target_dir / fake_name

            if not overwrite and real_path.exists() and fake_path.exists():
                saved_real += 1
                saved_fake += 1
                continue

            real_frame = None if real_frame_cache is None else real_frame_cache.get(real_index)
            fake_frame = read_frame(fake_capture, fake_index)
            if real_frame is None or fake_frame is None:
                continue

            real_path.parent.mkdir(parents=True, exist_ok=True)
            real_ok = cv2.imwrite(str(real_path), real_frame)
            fake_ok = save_aligned_frame(fake_frame, fake_path, aligner)

            if real_ok:
                saved_real += 1
            if fake_ok:
                saved_fake += 1

    finally:
        fake_capture.release()

    return saved_real, saved_fake


def main() -> None:
    args = parse_args()

    if not args.real_root.exists():
        raise FileNotFoundError(f'real-root not found: {args.real_root}')
    if not args.fake_root.exists():
        raise FileNotFoundError(f'fake-root not found: {args.fake_root}')

    args.output_root.mkdir(parents=True, exist_ok=True)

    aligner = OpenFaceAligner(image_size=args.image_size, device=args.device)

    real_videos = sorted(
        path for path in args.real_root.rglob('*.mp4')
        if parse_real_video(path) is not None
    )

    total_pairs = 0
    total_real_frames = 0
    total_fake_frames = 0

    for real_video in tqdm(real_videos, desc='Real videos'):
        real_info = parse_real_video(real_video)
        if real_info is None:
            continue

        target_id, video_id = real_info
        fake_videos = find_matching_fake_videos(args.fake_root, target_id, video_id)
        if not fake_videos:
            continue

        real_count = get_frame_count(real_video)
        if real_count <= 0:
            continue

        fake_specs: list[tuple[Path, int, str, list[tuple[int, int]]]] = []
        needed_real_indices: list[int] = []

        for fake_video in fake_videos:
            fake_count = get_frame_count(fake_video)
            if fake_count <= 0:
                continue

            source_parts = fake_video.stem.split('_')
            source_id = source_parts[1] if len(source_parts) >= 3 else 'source'
            pair_indices = sample_pair_indices(real_count, fake_count, args.n_frames)
            if not pair_indices:
                continue

            fake_specs.append((fake_video, fake_count, source_id, pair_indices))
            needed_real_indices.extend(real_index for real_index, _ in pair_indices)

        if not fake_specs:
            continue

        real_frame_cache = build_real_frame_cache(real_video, aligner, needed_real_indices)
        if not real_frame_cache:
            continue

        for fake_video, _fake_count, source_id, pair_indices in fake_specs:
            saved_real, saved_fake = process_video_pair(
                target_id=target_id,
                video_id=video_id,
                source_id=source_id,
                fake_video=fake_video,
                output_root=args.output_root,
                aligner=aligner,
                overwrite=args.overwrite,
                pair_indices=pair_indices,
                real_frame_cache=real_frame_cache,
            )
            total_pairs += 1
            total_real_frames += saved_real
            total_fake_frames += saved_fake

    print(
        f'Done. processed_pairs={total_pairs}, saved_real_frames={total_real_frames}, '
        f'saved_fake_frames={total_fake_frames}, output_root={args.output_root}'
    )


if __name__ == '__main__':
    main()
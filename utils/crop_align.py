import os
import cv2
import numpy as np

from PIL import Image
from tqdm import tqdm
from facenet_pytorch import MTCNN

import torch


class OpenFaceAligner:

    def __init__(
        self,
        image_size=96,
        device='cuda'
    ):

        self.image_size = image_size

        self.mtcnn = MTCNN(
            image_size=image_size,
            margin=0,
            keep_all=False,
            post_process=False,
            device=device
        )

        # OpenFace canonical landmarks
        # 对应:
        # left_eye, right_eye, nose, mouth_left, mouth_right
        # self.template = np.array([
        #     [30.2946, 51.6963],
        #     [65.5318, 51.5014],
        #     [48.0252, 71.7366],
        #     [33.5493, 92.3655],
        #     [62.7299, 92.2041]
        # ], dtype=np.float32)
        self.template = np.array([ 
            [38.2946, 51.6963], 
            [73.5318, 51.5014], 
            [56.0252, 71.7366], 
            [41.5493, 92.3655], 
            [70.7299, 92.2041] 
        ], dtype=np.float32)

        # OpenFace 使用96×96
        self.template *= (image_size / 112.0)

    def _detect_landmark(self, image_rgb):

        pil_img = Image.fromarray(image_rgb)

        result = self.mtcnn.detect(
            pil_img,
            landmarks=True
        )

        if len(result) == 3:
            boxes, probs, landmarks = result
        else:
            boxes, probs = result
            landmarks = None

        if landmarks is None or len(landmarks) == 0:
            return None

        return landmarks[0].astype(np.float32)

    def _pad_image(self, image_bgr):

        height, width = image_bgr.shape[:2]
        pad_size = max(20, int(max(height, width) * 0.2))

        return cv2.copyMakeBorder(
            image_bgr,
            pad_size,
            pad_size,
            pad_size,
            pad_size,
            borderType=cv2.BORDER_REFLECT_101
        )

    def align(self, image_bgr):

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        landmark = self._detect_landmark(image_rgb)
        aligned_source_rgb = image_rgb

        if landmark is None:
            padded_bgr = self._pad_image(image_bgr)
            padded_rgb = cv2.cvtColor(padded_bgr, cv2.COLOR_BGR2RGB)
            landmark = self._detect_landmark(padded_rgb)
            aligned_source_rgb = padded_rgb

        if landmark is None:
            return None

        # similarity transform
        M = cv2.estimateAffinePartial2D(
            landmark,
            self.template,
            method=cv2.LMEDS
        )[0]

        if M is None:
            return None

        aligned = cv2.warpAffine(
            aligned_source_rgb,
            M,
            (self.image_size, self.image_size),
            borderValue=(0.0, 0.0, 0.0)
        )

        aligned = cv2.cvtColor(aligned, cv2.COLOR_RGB2BGR)

        return aligned


def process_folder(
    input_dir,
    output_dir,
    image_size=96,
    device='cuda'
):

    os.makedirs(output_dir, exist_ok=True)

    aligner = OpenFaceAligner(
        image_size=image_size,
        device=device
    )

    exts = ['.jpg', '.jpeg', '.png', '.bmp']

    image_paths = []

    for root, _, files in os.walk(input_dir):

        for file in files:

            ext = os.path.splitext(file)[1].lower()

            if ext in exts:
                image_paths.append(
                    os.path.join(root, file)
                )

    for path in tqdm(image_paths):

        img = cv2.imread(path)

        if img is None:
            continue

        aligned = aligner.align(img)

        if aligned is None:
            continue

        rel_path = os.path.relpath(path, input_dir)

        save_path = os.path.join(output_dir, rel_path)

        os.makedirs(
            os.path.dirname(save_path),
            exist_ok=True
        )

        cv2.imwrite(save_path, aligned)


if __name__ == '__main__':

    # 保持 VGGface2 的 split / id / filename 目录结构不变，仅生成对齐后的图像。
    input_dir = '/home/wsl/datasets/cdf'
    output_dir = '/home/wsl/datasets/cdf_aligned'

    process_folder(
        input_dir=input_dir,
        output_dir=output_dir,
        image_size=224,
        device='cuda'
    )
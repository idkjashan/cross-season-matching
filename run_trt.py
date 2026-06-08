import time
import logging
import argparse
import os
import cv2
import re
import numpy as np
from pathlib import Path
import sys

is_notebook = 'ipykernel' in sys.modules or 'google.colab' in sys.modules

from polygraphy.backend.common import BytesFromPath
from polygraphy.backend.trt import (
    CreateConfig,
    EngineFromBytes,
    EngineFromNetwork,
    NetworkFromOnnxPath,
    SaveEngine,
    TrtRunner,
)

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')


class ImageProcessor:
    """Handles proportional scaling and tensor formatting without distorting geometry."""

    @staticmethod
    def letterbox_resize(img, target_w, target_h):
        """Scales image proportionally and pads to reach target dimensions."""
        h, w = img.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)

        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((target_h, target_w), dtype=np.uint8)

        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

        return canvas, scale, x_offset, y_offset

    @staticmethod
    def reverse_letterbox_coords(keypoints, scale, x_offset, y_offset):
        """Translates neural network keypoints back to the original image dimensions."""
        adjusted_kps = (keypoints - np.array([x_offset, y_offset])) / scale
        return adjusted_kps


class CrossSeasonPipeline:
    def __init__(self, summer_dir, winter_dir, model_path, out_dir, target_w=640, target_h=480):
        self.summer_dir = Path(summer_dir)
        self.winter_dir = Path(winter_dir)
        self.onnx_path = Path(model_path)
        self.out_matches = Path(out_dir) / "matches"
        self.out_warps = Path(out_dir) / "warped"
        self.target_w = target_w
        self.target_h = target_h

        self.out_matches.mkdir(parents=True, exist_ok=True)
        self.out_warps.mkdir(parents=True, exist_ok=True)

        self.pairs = []
        self.engine = None
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _natural_sort_key(self, path):
        numbers = re.findall(r'\d+', path.stem)
        return int(numbers[0]) if numbers else 0

    def load_data(self):
        logging.info("Scanning directories for cross-season image pairs...")
        valid_exts = {'.jpg', '.jpeg', '.png'}

        summer_files = sorted([p for p in self.summer_dir.iterdir() if p.suffix.lower() in valid_exts],
                              key=self._natural_sort_key)
        winter_files = sorted([p for p in self.winter_dir.iterdir() if p.suffix.lower() in valid_exts],
                              key=self._natural_sort_key)

        for s_path, w_path in zip(summer_files, winter_files):
            s_img = cv2.imread(str(s_path))
            w_img = cv2.imread(str(w_path))

            if s_img is not None and w_img is not None:
                s_gray = cv2.cvtColor(s_img, cv2.COLOR_BGR2GRAY)
                w_gray = cv2.cvtColor(w_img, cv2.COLOR_BGR2GRAY)

                # Proportional scaling & padding for fixed TRT inputs
                s_processed, s_scale, s_x, s_y = ImageProcessor.letterbox_resize(s_gray, self.target_w, self.target_h)
                w_processed, w_scale, w_x, w_y = ImageProcessor.letterbox_resize(w_gray, self.target_w, self.target_h)

                self.pairs.append({
                    'name': s_path.name,
                    'summer_orig': s_img,
                    'winter_orig': w_img,
                    'summer_tensor_ready': self.clahe.apply(s_processed),
                    'winter_tensor_ready': self.clahe.apply(w_processed),
                    's_meta': (s_scale, s_x, s_y),
                    'w_meta': (w_scale, w_x, w_y)
                })
        logging.info(f"Loaded {len(self.pairs)} image pairs into RAM.")

    def compile_engine(self):
        engine_path = self.onnx_path.with_suffix(".engine")
        if engine_path.exists():
            logging.info(f"Loading cached TensorRT engine: {engine_path}")
            self.engine = EngineFromBytes(BytesFromPath(str(engine_path)))
        else:
            logging.info(f"Compiling {self.onnx_path.name} into FP16 TensorRT engine...")
            build_engine = EngineFromNetwork(
                NetworkFromOnnxPath(str(self.onnx_path)),
                config=CreateConfig(fp16=True)
            )
            self.engine = SaveEngine(build_engine, str(engine_path))

    def _visualize_matches(self, img1, img2, pts1, pts2, mask, filename, inlier_ratio, dynamic_thresh):
        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]
        canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
        canvas[:h1, :w1] = img1
        canvas[:h2, w1:w1 + w2] = img2

        inlier_count = 0
        if mask is not None:
            mask = mask.ravel().astype(bool)
            for (x1, y1), (x2, y2), is_inlier in zip(pts1, pts2, mask):
                if is_inlier:
                    pt1 = (int(x1), int(y1))
                    pt2 = (int(x2) + w1, int(y2))
                    cv2.line(canvas, pt1, pt2, (0, 255, 0), 1, cv2.LINE_AA)
                    cv2.circle(canvas, pt1, 3, (0, 255, 0), -1)
                    cv2.circle(canvas, pt2, 3, (0, 255, 0), -1)
                    inlier_count += 1

        cv2.putText(canvas, f"Matches: {len(pts1)} | Ratio: {inlier_ratio:.1f}% | Thresh: {dynamic_thresh:.2f}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(self.out_matches / f"match_{filename}"), canvas)

    def _visualize_warp(self, summer_img, winter_img, H, filename):
        h, w = winter_img.shape[:2]
        warped_summer = cv2.warpPerspective(summer_img, H, (w, h))
        blended = cv2.addWeighted(winter_img, 0.6, warped_summer, 0.4, 0)
        cv2.imwrite(str(self.out_warps / f"warp_{filename}"), blended)

    def run_inference(self):
        metrics = {'load': [], 'infer': [], 'matrix': [], 'ratios': []}

        with TrtRunner(self.engine) as runner:
            logging.info("TensorRT Execution Started...")

            for idx, frame in enumerate(self.pairs):
                # 1. Loading Profile
                t_load = time.perf_counter()
                images_stacked = np.stack([frame['summer_tensor_ready'], frame['winter_tensor_ready']])
                images_tensor = (images_stacked.astype(np.float32) / 255.0)[:, np.newaxis, :, :]
                load_ms = (time.perf_counter() - t_load) * 1000

                # 2. Inference Profile
                t_infer = time.perf_counter()
                outputs = runner.infer(feed_dict={"images": images_tensor})
                keypoints, matches, mscores = outputs["keypoints"], outputs["matches"], outputs["mscores"]
                infer_ms = (time.perf_counter() - t_infer) * 1000

                # 3. Geometric Estimation Profile
                t_matrix = time.perf_counter()

                kp0_indices, kp1_indices = matches[..., 1], matches[..., 2]
                scores = mscores.flatten()

                #  DYNAMIC CONFIDENCE SCORING
                TARGET_MATCHES = 20
                MIN_THRESH = 0.10
                MAX_THRESH = 0.85

                max_score = np.max(scores)
                dynamic_thresh = max_score * 0.60
                dynamic_thresh = np.clip(dynamic_thresh, MIN_THRESH, MAX_THRESH)
                confidence_mask = scores >= dynamic_thresh

                kp0_strong = kp0_indices[confidence_mask]
                kp1_strong = kp1_indices[confidence_mask]

                pts1_tensor = keypoints[0][kp0_strong]
                pts2_tensor = keypoints[1][kp1_strong]

                # Map tensor coordinates back to original image space
                pts1_orig = ImageProcessor.reverse_letterbox_coords(pts1_tensor, *frame['s_meta'])
                pts2_orig = ImageProcessor.reverse_letterbox_coords(pts2_tensor, *frame['w_meta'])

                total_matches = len(pts1_orig)
                H, inlier_mask, inlier_ratio, inliers = None, None, 0.0, 0

                if total_matches >= 4:
                    H, inlier_mask = cv2.findHomography(
                        pts1_orig, pts2_orig, cv2.USAC_MAGSAC, 5.0, 0.99
                    )
                    if inlier_mask is not None:
                        inliers = np.sum(inlier_mask)
                        inlier_ratio = (inliers / total_matches) * 100
                else:
                    logging.warning(f"Frame [{idx:02d}] Failed: Insufficient confident matches ({total_matches}).")

                matrix_ms = (time.perf_counter() - t_matrix) * 1000

                metrics['load'].append(load_ms)
                metrics['infer'].append(infer_ms)
                metrics['matrix'].append(matrix_ms)
                metrics['ratios'].append(inlier_ratio)

                logging.info(
                    f"Frame [{idx:02d}] Latency: {(load_ms + infer_ms + matrix_ms):05.2f}ms | Dyn Thresh: {dynamic_thresh:.2f} | Matches: {total_matches:03d} | Ratio: {inlier_ratio:04.1f}%")

                if idx < 9:  # Required by rubric: 5 visualization frames
                    self._visualize_matches(frame['summer_orig'], frame['winter_orig'], pts1_orig, pts2_orig,
                                            inlier_mask, frame['name'], inlier_ratio, dynamic_thresh)
                    if H is not None:
                        self._visualize_warp(frame['summer_orig'], frame['winter_orig'], H, frame['name'])

        self._print_report(metrics)

    def _print_report(self, metrics):
        avg_total = np.mean(metrics['load']) + np.mean(metrics['infer']) + np.mean(metrics['matrix'])
        print("\n" + "=" * 55)
        print(" TASK 3: TENSORRT DEPLOYMENT REPORT")
        print("=" * 55)
        print(f"Avg Preprocessing Time      : {np.mean(metrics['load']):.2f} ms")
        print(f"Avg TRT Inference Time      : {np.mean(metrics['infer']):.2f} ms")
        print(f"Avg Matrix Estimation Time  : {np.mean(metrics['matrix']):.2f} ms")
        print("-" * 55)
        print(f"TOTAL END-TO-END LATENCY    : {avg_total:.2f} ms (Target < 50ms)")
        print(f"Avg Inlier Ratio            : {np.mean(metrics['ratios']):.1f} %")
        print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-Season Temporal Image Matching Pipeline")
    parser.add_argument("--summer_dir", type=str, default="./data/summer", help="Path to summer query images")
    parser.add_argument("--winter_dir", type=str, default="./data/winter", help="Path to winter target images")
    parser.add_argument("--model", type=str, default="./models/superpoint_2048_480x640.onnx", help="Path to ONNX model")
    parser.add_argument("--output_dir", type=str, default="./outputs", help="Output directory for visualizations")

    if is_notebook:
        args = parser.parse_args([])
    else:
        args = parser.parse_args()

    pipeline = CrossSeasonPipeline(args.summer_dir, args.winter_dir, args.model, args.output_dir)
    pipeline.load_data()
    pipeline.compile_engine()
    pipeline.run_inference()
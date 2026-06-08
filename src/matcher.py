import cv2
import torch
import logging
import numpy as np
from pathlib import Path
from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd

class CrossSeasonMatcher:
    def __init__(self, output_dir: Path, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        logging.info(f"Initializing LightGlue on: {self.device.upper()}")
        
        self.extractor = SuperPoint(max_num_keypoints=2048).eval().to(self.device)
        self.matcher = LightGlue(features='superpoint').eval().to(self.device)
        
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _numpy_to_tensor(self, img: np.ndarray) -> torch.Tensor:
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        tensor = torch.from_numpy(img).float() / 255.0
        return tensor[None, None, ...].to(self.device)

    def match_pair(self, img_summer: np.ndarray, img_winter: np.ndarray):
        tensor_summer = self._numpy_to_tensor(img_summer)
        tensor_winter = self._numpy_to_tensor(img_winter)

        with torch.no_grad():
            feats_summer = self.extractor.extract(tensor_summer)
            feats_winter = self.extractor.extract(tensor_winter)
            matches01 = self.matcher({"image0": feats_summer, "image1": feats_winter})
            
            feats_summer, feats_winter, matches01 = [rbd(x) for x in (feats_summer, feats_winter, matches01)]
            matches = matches01['matches']
            
            points_summer = feats_summer['keypoints'][matches[..., 0]].cpu().numpy()
            points_winter = feats_winter['keypoints'][matches[..., 1]].cpu().numpy()
            
        return points_summer, points_winter

    def filter_and_visualize(self, img_summer, img_winter, pts_summer, pts_winter, filename, save_index):
        if len(pts_summer) < 4:
            return None

        # Robust RANSAC estimation for extreme seasonal shifts
        F, inlier_mask = cv2.findFundamentalMat(
            pts_summer, pts_winter, cv2.USAC_MAGSAC, 4.0, 0.99, 10000
        )
        
        if inlier_mask is None:
            return None

        inlier_mask = inlier_mask.ravel().astype(bool)
        inliers_summer = pts_summer[inlier_mask]
        inliers_winter = pts_winter[inlier_mask]
        
        inlier_ratio = len(inliers_summer) / len(pts_summer)
        logging.info(f"{filename} | Initial: {len(pts_summer)} | Inliers: {len(inliers_summer)} | Ratio: {inlier_ratio:.2%}")

        if save_index < 5:
            self._export_match_image(img_summer, img_winter, inliers_summer, inliers_winter, filename)
            
        return inliers_summer, inliers_winter

    def _export_match_image(self, img1, img2, pts1, pts2, filename):
        img1_bgr = cv2.cvtColor(img1, cv2.COLOR_RGB2BGR)
        img2_bgr = cv2.cvtColor(img2, cv2.COLOR_RGB2BGR)
        
        h1, w1 = img1_bgr.shape[:2]
        h2, w2 = img2_bgr.shape[:2]
        canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
        canvas[:h1, :w1, :] = img1_bgr
        canvas[:h2, w1:w1+w2, :] = img2_bgr

        for (x1, y1), (x2, y2) in zip(pts1, pts2):
            pt1 = (int(x1), int(y1))
            pt2 = (int(x2) + w1, int(y2))
            cv2.line(canvas, pt1, pt2, (0, 255, 0), 1)
            cv2.circle(canvas, pt1, 3, (0, 0, 255), -1)
            cv2.circle(canvas, pt2, 3, (0, 0, 255), -1)

        out_path = self.output_dir / f"match_{filename}"
        cv2.imwrite(str(out_path), canvas)
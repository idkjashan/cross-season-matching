import cv2
import logging
import re
import numpy as np
from pathlib import Path
from typing import Tuple, Optional

class CrossSeasonDataLoader:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.summer_dir = self.data_dir / 'summer'
        self.winter_dir = self.data_dir / 'winter'
        
        if not self.summer_dir.exists() or not self.winter_dir.exists():
            raise FileNotFoundError(f"Missing standardized directories at {self.data_dir}.")

        valid_extensions = ('.png', '.jpg', '.jpeg')
        
        def natural_sort_key(path: Path):
            numbers = re.findall(r'\d+', path.stem)
            return int(numbers[0]) if numbers else 0

        self.summer_paths = sorted(
            [p for p in self.summer_dir.iterdir() if p.suffix.lower() in valid_extensions],
            key=natural_sort_key
        )
        self.winter_paths = sorted(
            [p for p in self.winter_dir.iterdir() if p.suffix.lower() in valid_extensions],
            key=natural_sort_key
        )

        self._validate_dataset_integrity()

    def _validate_dataset_integrity(self):
        if len(self.summer_paths) != len(self.winter_paths):
            logging.warning(f"Imbalance detected: {len(self.summer_paths)} Summer vs {len(self.winter_paths)} Winter frames.")
        if len(self.summer_paths) == 0:
            raise ValueError("Zero valid images found. Check your file extensions (.jpg, .png).")

    def __len__(self) -> int:
        return min(len(self.summer_paths), len(self.winter_paths))

    def get_pair(self, index: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
        summer_file = self.summer_paths[index]
        winter_file = self.winter_paths[index]

        try:
            summer_img = cv2.imread(str(summer_file), cv2.IMREAD_COLOR)
            winter_img = cv2.imread(str(winter_file), cv2.IMREAD_COLOR)

            if summer_img is None or winter_img is None:
                raise ValueError("Encountered an empty or corrupt image file.")
            
            summer_img = cv2.cvtColor(summer_img, cv2.COLOR_BGR2RGB)
            winter_img = cv2.cvtColor(winter_img, cv2.COLOR_BGR2RGB)
            
            return summer_img, winter_img, summer_file.name

        except Exception as e:
            logging.error(f"Error handling frame pair {summer_file.name}: {e}")
            return None, None, summer_file.name
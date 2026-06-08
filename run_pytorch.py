import logging
import random  # NEW IMPORT
from pathlib import Path

from src.dataloader import CrossSeasonDataLoader
from src.matcher import CrossSeasonMatcher
from src.geometry import CrossSeasonWarper

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


def main():
    PROJECT_ROOT = Path(__file__).resolve().parent
    DATA_DIR = PROJECT_ROOT / 'data'
    MATCH_OUTPUT_DIR = PROJECT_ROOT / 'output' / 'matches'
    WARP_OUTPUT_DIR = PROJECT_ROOT / 'output' / 'warped'

    dataloader = CrossSeasonDataLoader(DATA_DIR)
    matcher = CrossSeasonMatcher(MATCH_OUTPUT_DIR)
    warper = CrossSeasonWarper(WARP_OUTPUT_DIR)

    # 1. Generate a list of all possible dataset indices
    all_indices = list(range(len(dataloader)))

    # 2. Shuffle the deck to ensure random sampling across the entire dataset
    random.shuffle(all_indices)

    saved_images_count = 0

    # 3. Iterate through the randomized deck
    for i in all_indices:
        # 4. Strict Exit Strategy: Stop processing the moment we hit our 5 deliverables
        if saved_images_count >= 5:
            logging.info("Successfully generated 5 random sample proofs. Halting pipeline to save time.")
            break

        img_summer, img_winter, filename = dataloader.get_pair(i)

        if img_summer is None:
            continue  # Safe failure handling

        pts_summer, pts_winter = matcher.match_pair(img_summer, img_winter)

        # Notice we pass saved_images_count here to ensure the internal logic
        # still knows we are actively saving these files
        inliers = matcher.filter_and_visualize(
            img_summer, img_winter, pts_summer, pts_winter, filename, save_index=saved_images_count
        )

        if inliers is not None:
            inliers_summer, inliers_winter = inliers

            H, mask = warper.compute_homography(inliers_summer, inliers_winter)

            success = warper.warp_and_blend(
                img_summer, img_winter, H, filename, save_index=saved_images_count
            )

            if success:
                saved_images_count += 1  # Only increment if the entire pipeline succeeded

    logging.info(f"Pipeline Complete. Match and Warp frames exported to {PROJECT_ROOT / 'output'}")


if __name__ == "__main__":
    main()
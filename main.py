# main.py

import cv2
import logging
from image_processor import ImageProcessor
from target_detector import TargetDetector
from hole_detector import HoleDetector
import numpy as np

def main():
    # --- CONFIGURATION AND GROUND TRUTH DATA ---
    IMAGE_PATH = 'image.png' 
    DEBUG_MODE = True # Set to True to see debug images and detailed logs
    
    # Setup logging based on debug mode
    if DEBUG_MODE:
        logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    else:
        logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    TRUE_CENTER = (759, 786)
    # **FIXED**: Corrected a typo in the ground truth data (770,863)
    TRUE_HOLES_RAW = [
        544,367, 405,609, 302,583, 268,671, 410,899, 541,966, 671,948, 634,896, 551,851, 
        532,808, 543,715, 572,643, 653,571, 582,538, 560,543, 560,527, 781,406, 952,386, 
        1055,529, 1000,559, 1019,697, 1020,743, 1028,798, 980,833, 977,873, 930,854, 
        813,931, 782,874, 770,863, 709,817, 698,812, 686,803, 692,790, 673,812, 746,764, 
        638,757, 602,702, 674,704, 710,664, 722,651, 738,615, 761,589, 866,667, 899,639, 
        932,693, 820,770, 794,787, 892,761, 904,787, 930,794, 933,809, 940,818
    ]
    TRUE_HOLES = list(zip(TRUE_HOLES_RAW[0::2], TRUE_HOLES_RAW[1::2]))

    # --- PIPELINE EXECUTION ---

    # 1. Load and Pre-process Image
    processor = ImageProcessor(IMAGE_PATH, debug=DEBUG_MODE)
    processed_img = processor.preprocess()
    
    # 2. Detect Target Center and Rings
    target_detector = TargetDetector(processed_img, debug=DEBUG_MODE)
    target_detector.detect_main_ring()
    target_detector.verify_center(TRUE_CENTER)
    target_detector.define_rings()

    # 3. Detect Bullet Holes
    hole_detector = HoleDetector(
        processor.processed_image, 
        target_detector.center, 
        target_detector.rings,
        target_detector.ring_width,
        original_image=processor.original_image,
        debug=DEBUG_MODE
    )
    thresh_img = hole_detector.detect_holes()
    hole_detector.verify_holes(TRUE_HOLES)

    # --- VISUALIZE AND SAVE FINAL OUTPUT ---
    logging.info("Generating final output images...")
    
    # Get the debug images from each step
    target_debug_img = target_detector.get_debug_image(processor.original_image)
    hole_debug_img = hole_detector.get_debug_image(processor.original_image)

    # Display final results if in debug mode
    if DEBUG_MODE:
        cv2.imshow("1. Target and Rings", target_debug_img)
        cv2.imshow("2. Final Hole Detections", hole_debug_img)

        # Display all intermediate debug images from HoleDetector
        for name, image in hole_detector.debug_images.items():
            cv2.imshow(f"Debug: {name}", image)

        logging.info("Displaying final result windows. Press any key to save and exit.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # Save final output images
    cv2.imwrite('output_1_target_rings.png', target_debug_img)
    cv2.imwrite('output_2_thresholded_holes.png', thresh_img)
    cv2.imwrite('output_3_final_detection.png', hole_debug_img)

    logging.info("Processing complete. Check the 'output_*.png' files.")

if __name__ == '__main__':
    main()
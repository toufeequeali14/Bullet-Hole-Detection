# hole_detector.py

import cv2
import numpy as np
import logging

# --- Setup logging ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def _stack_images(images, scale=0.5):
    """Helper to stack multiple images into a single window for display."""
    rows = []
    max_width = 0
    row_images = []
    total_height = 0
    
    # Group images into rows of 3
    for i, (title, img) in enumerate(images.items()):
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        # Resize for consistent display
        h, w, _ = img.shape
        new_h, new_w = int(h * scale), int(w * scale)
        img = cv2.resize(img, (new_w, new_h))

        # Add title to the image
        cv2.putText(img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        row_images.append(img)
        
        if (i + 1) % 3 == 0 or (i + 1) == len(images):
            max_height_in_row = max(im.shape[0] for im in row_images)
            # Make all images in the row the same height
            for j in range(len(row_images)):
                h, w, _ = row_images[j].shape
                if h < max_height_in_row:
                    padding = np.zeros((max_height_in_row - h, w, 3), dtype=np.uint8)
                    row_images[j] = cv2.vconcat([row_images[j], padding])
            
            rows.append(np.hstack(row_images))
            max_width = max(max_width, rows[-1].shape[1])
            row_images = []

    # Make all rows the same width
    for i in range(len(rows)):
        w = rows[i].shape[1]
        if w < max_width:
            padding = np.zeros((rows[i].shape[0], max_width - w, 3), dtype=np.uint8)
            rows[i] = np.hstack([rows[i], padding])
            
    return np.vstack(rows)


class HoleDetector:
    """Detects bullet holes using a hybrid strategy based on target ring color."""
    def __init__(self, processed_image, center, rings, ring_width, original_image=None, debug=False):
        self.image = processed_image
        self.center = center
        self.rings = rings
        self.ring_width = ring_width
        self.original_image = original_image
        self.holes = []
        self.debug = debug
        self.debug_images = {}
        self.logger = logging.getLogger(self.__class__.__name__)
        if self.debug:
            self.logger.setLevel(logging.DEBUG)
        self.logger.info("HoleDetector initialized for Hybrid Strategy.")
        if self.ring_width > 0:
            self.logger.info(f"Using dynamic parameters based on ring width: {self.ring_width:.2f}px")
        else:
            self.logger.warning("Ring width is 0. Using static fallback parameters.")

    def _create_hybrid_masks(self):
        """
        Creates separate masks for the black and white zones based on the specific target layout:
        - Rings 1-7 are WHITE.
        - The annulus between ring 7 and ring 8 is BLACK.
        - From ring 8 to the center is WHITE.
        """
        h, w = self.image.shape
        white_mask = np.zeros((h, w), dtype="uint8")
        black_mask = np.zeros((h, w), dtype="uint8")

        # We need at least 9 rings defined (from 1 to 9) to distinguish rings 7 and 8.
        if not self.rings or len(self.rings) < 9 or self.center is None:
            self.logger.warning("Not enough ring data for the specified 7/8 split mask. Defaulting to a full white mask.")
            # As a fallback, create a single white mask covering the entire detected target area.
            if self.center and self.rings:
                cv2.circle(white_mask, self.center, int(self.rings[-1] * 1.1), 255, -1)
            else:
                # If we have no info at all, the whole image is treated as a white zone.
                white_mask.fill(255)
            return white_mask, black_mask

        # self.rings is ordered from score 10 (smallest radius) to 1 (largest).
        # radii[0]=r_10, radii[1]=r_9, radii[2]=r_8, radii[3]=r_7, ..., radii[9]=r_1
        radii = [int(r) for r in self.rings]
        
        # Radii needed for the logic:
        # Ring 7 is at index 3 (since 10, 9, 8, 7...)
        # Ring 8 is at index 2
        radius_ring_7 = radii[3]
        radius_ring_8 = radii[2]
        
        # --- Create the Black Mask (Annulus between ring 7 and 8) ---
        # 1. Draw a filled circle out to the edge of ring 7.
        cv2.circle(black_mask, self.center, radius_ring_7, 255, -1)
        # 2. Punch a hole inside it at the edge of ring 8. This leaves only the black ring.
        cv2.circle(black_mask, self.center, radius_ring_8, 0, -1)
        
        # --- Create the White Mask (Everywhere else) ---
        # 1. Create a filled circle for the entire target area.
        cv2.circle(white_mask, self.center, int(radii[9] * 1.1), 255, -1) # Use largest ring (r_1) with a buffer
        # 2. Subtract the black mask area from the white mask.
        white_mask = cv2.bitwise_and(white_mask, cv2.bitwise_not(black_mask))

        self.logger.info(f"Created custom masks: Black mask for ring 7-8, White mask for all other areas.")
        if self.debug:
            # Add the raw masks to debug images *before* they are used
            self.debug_images['0_WhiteMask_Initial'] = white_mask.copy()
            self.debug_images['0_BlackMask_Initial'] = black_mask.copy()

        return white_mask, black_mask

    def _filter_and_add_contours(self, contours, min_area, max_area, min_circularity, min_solidity):
        """Helper function to filter contours based on area, circularity, and solidity."""
        self.logger.debug(f"Filtering {len(contours)} contours...")
        initial_hole_count = len(self.holes)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if min_area < area < max_area:
                perimeter = cv2.arcLength(cnt, True)
                if perimeter == 0: continue
                
                circularity = (4 * np.pi * area) / (perimeter**2)
                
                if circularity > min_circularity:
                    hull = cv2.convexHull(cnt)
                    hull_area = cv2.contourArea(hull)
                    if hull_area == 0: continue
                    solidity = float(area) / hull_area

                    if solidity > min_solidity:
                        (x, y), radius = cv2.minEnclosingCircle(cnt)
                        is_duplicate = False
                        # Check for duplicates before adding
                        for hole_center, _ in self.holes:
                            dist = np.sqrt((hole_center[0] - x)**2 + (hole_center[1] - y)**2)
                            if dist < 20: # Use a generous radius to avoid double-counting
                                self.logger.debug(f"Found duplicate hole at ({int(x)}, {int(y)}). Skipping.")
                                is_duplicate = True
                                break
                        if not is_duplicate:
                            self.logger.debug(f"Found valid hole: Area={area:.2f}, Circularity={circularity:.2f}, Solidity={solidity:.2f}")
                            self.holes.append(((int(x), int(y)), int(radius)))
                    else:
                        self.logger.debug(f"Contour rejected. Solidity {solidity:.2f} < {min_solidity}")
        
        new_holes = len(self.holes) - initial_hole_count
        self.logger.info(f"Contour filtering added {new_holes} new holes.")

    def detect_holes(self):
        """Detects bullet holes using a hybrid strategy:
        - Adaptive Thresholding for white rings.
        - Black-Hat Transform for black rings.
        """
        if self.image is None:
            self.logger.error("Processed image is not available.")
            return np.zeros_like(self.original_image) if self.original_image is not None else None

        # --- Dynamic Parameter Calculation ---
        if self.ring_width > 0:
            # Bullet holes are typically smaller than the ring width.
            min_hole_diameter = self.ring_width * 0.20
            max_hole_diameter = self.ring_width * 0.80
            min_area = np.pi * (min_hole_diameter / 2)**2
            max_area = np.pi * (max_hole_diameter / 2)**2
            
            # Kernel for blackhat should be larger than the biggest feature we want to find.
            blackhat_kernel_size = int(self.ring_width * 1.5)
            if blackhat_kernel_size % 2 == 0:
                blackhat_kernel_size += 1

            # Adaptive block size should be odd and larger than the typical feature.
            adaptive_block_size = int(self.ring_width * 0.75)
            if adaptive_block_size < 3: adaptive_block_size = 3 # Must be >= 3
            if adaptive_block_size % 2 == 0:
                adaptive_block_size += 1

            self.logger.info(f"Dynamic params: Area({min_area:.1f}-{max_area:.1f}), BlackhatKernel({blackhat_kernel_size}), AdaptiveBlock({adaptive_block_size})")
        else:
            # Fallback static parameters if ring width isn't available
            min_area = 40
            max_area = 800
            blackhat_kernel_size = 55
            adaptive_block_size = 41

        self.logger.info("Starting hole detection with hybrid strategy.")
        white_mask, black_mask = self._create_hybrid_masks()
        all_contours = []

        # --- Strategy 1: Adaptive Threshold on White Rings ---
        if cv2.countNonZero(white_mask) > 0:
            self.logger.info("Running Strategy 1: Adaptive Threshold on White Rings")
            img_white = cv2.bitwise_and(self.image, self.image, mask=white_mask)
            img_white[white_mask==0] = 255 # Set non-target area to white
            inverted_white = cv2.bitwise_not(img_white)
            thresh_white_raw = cv2.adaptiveThreshold(inverted_white, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                                 cv2.THRESH_BINARY, adaptive_block_size, 7)
            contours_white, _ = cv2.findContours(thresh_white_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            all_contours.extend(contours_white)
            self.logger.info(f"Found {len(contours_white)} potential contours in white zones.")
            if self.debug:
                self.debug_images['1_WhiteMask'] = white_mask
                self.debug_images['2_ThreshWhite'] = cv2.bitwise_not(thresh_white_raw)

        # --- Strategy 2: Black-Hat on Black Rings ---
        if cv2.countNonZero(black_mask) > 0:
            self.logger.info("Running Strategy 2: Black-Hat on Black Rings")
            img_black = cv2.bitwise_and(self.image, self.image, mask=black_mask)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (blackhat_kernel_size, blackhat_kernel_size))
            blackhat = cv2.morphologyEx(img_black, cv2.MORPH_BLACKHAT, kernel)
            _, thresh_black = cv2.threshold(blackhat, 20, 255, cv2.THRESH_BINARY)
            open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
            thresh_black_cleaned = cv2.morphologyEx(thresh_black, cv2.MORPH_OPEN, open_kernel, iterations=1)
            contours_black, _ = cv2.findContours(thresh_black_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            all_contours.extend(contours_black)
            self.logger.info(f"Found {len(contours_black)} potential contours in black zones.")
            if self.debug:
                self.debug_images['3_BlackMask'] = black_mask
                self.debug_images['4_Blackhat'] = blackhat
                self.debug_images['5_ThreshBlack'] = thresh_black_cleaned

        # --- Filter Combined Contours ---
        self.holes = [] # Reset holes list before filtering
        self._filter_and_add_contours(all_contours, min_area=min_area, max_area=max_area, min_circularity=0.6, min_solidity=0.9)
        self.logger.info(f"Hole detection complete. Found {len(self.holes)} total holes after filtering.")

        # --- Create Final Debug Image ---
        final_thresh_debug = np.zeros_like(self.image)
        if self.debug:
            # Combine threshold images for a complete view
            final_thresh_debug = self.debug_images.get('2_ThreshWhite', np.zeros_like(self.image))
            final_thresh_debug = cv2.bitwise_or(final_thresh_debug, self.debug_images.get('5_ThreshBlack', np.zeros_like(self.image)))
            self.debug_images['6_FinalCombinedThresh'] = final_thresh_debug
            
            stacked_debug_image = _stack_images(self.debug_images)
            cv2.imshow("Hole Detection Steps", stacked_debug_image)
            self.logger.info("Displaying debug window with all detection steps. Press any key to continue.")
            cv2.waitKey(0)
            cv2.destroyWindow("Hole Detection Steps")

        return final_thresh_debug

    def verify_holes(self, true_holes, margin_pixels=25):
        """Checks how many detected holes match the ground truth data."""
        if not self.holes:
            self.logger.warning("Verification skipped: No holes were detected.")
            print(f"  - Ground Truth Holes: {len(true_holes)}\n  - Matched Holes:      0\n  - Unmatched Detections (False Positives): 0\n  - ✔ Recall:             0.00%")
            return
        
        detected_pts = [h[0] for h in self.holes]
        matches = 0
        unmatched_detections = list(detected_pts)

        for th in true_holes:
            best_match_idx = -1
            min_dist = float('inf')
            
            for i, dh in enumerate(unmatched_detections):
                dist = np.sqrt((th[0] - dh[0])**2 + (th[1] - dh[1])**2)
                if dist < margin_pixels and dist < min_dist:
                    min_dist = dist
                    best_match_idx = i
            
            if best_match_idx != -1:
                matches += 1
                unmatched_detections.pop(best_match_idx)

        recall = (matches / len(true_holes)) * 100 if true_holes else 0
        
        self.logger.info(f"Verification Results: Matched={matches}, False Positives={len(unmatched_detections)}, Recall={recall:.2f}%")
        print(f"\n--- Verification Results ---")
        print(f"  - Ground Truth Holes: {len(true_holes)}")
        print(f"  - Matched Holes:      {matches}")
        print(f"  - Unmatched Detections (False Positives): {len(unmatched_detections)}")
        print(f"  - 🎯 Recall:          {recall:.2f}%")

    def get_debug_image(self, original_image):
        """Draws the detected holes on a copy of the original image."""
        output = original_image.copy()
        if not self.holes:
            self.logger.info("No holes to draw on debug image.")
        for center, radius in self.holes:
            # Draw a slightly larger circle to make it more visible
            cv2.circle(output, center, radius + 8, (0, 255, 0), 2) # Green circle around hole
            cv2.circle(output, center, 2, (0, 0, 255), -1) # Red dot at center
        
        if self.debug:
            cv2.imshow("Final Detections", output)
            self.logger.info("Displaying final detection image. Press any key to close.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
        return output
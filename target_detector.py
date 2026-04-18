# target_detector.py

import cv2
import numpy as np
import logging

class TargetDetector:
    """Detects the target's center and scoring rings."""
    def __init__(self, processed_image, debug=False):
        self.image = processed_image
        self.center = None
        self.radius_of_7_ring_line = None 
        self.rings = [] 
        self.ring_width = 0
        self.debug = debug
        self.logger = logging.getLogger(self.__class__.__name__)

    def detect_main_ring(self, dp=1.2, min_dist=100, p1=100, p2=45, min_r=150, max_r=250):
        """Uses Hough Circle Transform to find the main black ring (the 7-ring line)."""
        self.logger.info("Detecting main target ring using Hough Circle Transform...")
        self.logger.debug(f"HoughCircles params: dp={dp}, minDist={min_dist}, param1={p1}, param2={p2}, minRadius={min_r}, maxRadius={max_r}")
        circles = cv2.HoughCircles(self.image, cv2.HOUGH_GRADIENT, dp, min_dist,
                                   param1=p1, param2=p2, minRadius=min_r, maxRadius=max_r)
        
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            main_circle = sorted(circles, key=lambda x: x[2], reverse=True)[0]
            # **IMPROVED**: Convert numpy integers to standard Python integers
            x, y, r = main_circle
            self.center = (int(x), int(y))
            self.radius_of_7_ring_line = int(r) 
            self.logger.info(f"Main target ring detected at center {self.center} with radius {self.radius_of_7_ring_line}px.")
        else:
            self.logger.error("No circles were detected. Try adjusting Hough Circle parameters.")
            raise ValueError("No circles were detected. Try adjusting parameters.")

    def verify_center(self, true_center, margin_pixels=15):
        """Verifies the detected center against the ground truth."""
        if self.center is None:
            self.logger.warning("Verification failed: Center not detected.")
            return

        distance = np.sqrt((self.center[0] - true_center[0])**2 + (self.center[1] - true_center[1])**2)
        self.logger.info(f"Verifying center: Ground Truth={true_center}, Detected={self.center}, Distance={distance:.2f}px")
        
        if distance <= margin_pixels:
            self.logger.info(f"✔ Center verification PASSED (within {margin_pixels}px margin).")
        else:
            self.logger.warning(f"❌ Center verification FAILED (outside {margin_pixels}px margin).")

    def define_rings(self):
        """
        Defines the radii for all 10 scoring rings based on the 7-ring line.
        The list is ordered from smallest radius (score 10) to largest (score 1).
        """
        if self.radius_of_7_ring_line is None:
            self.logger.warning("Cannot define rings: Main ring radius not set.")
            return
        
        # The 7-ring line has a score of 7. Its radius is 4 units from the center of the 10-ring.
        # A standard target has rings of equal width. The 7-ring is the 4th ring from the center.
        self.ring_width = self.radius_of_7_ring_line / 4.0
        
        self.rings = []
        # Rings are defined from score 10 (smallest radius) to 1 (largest radius)
        # The radius for score `s` is `(11-s) * ring_width`.
        # So for score 10, radius is 1*width. For score 1, radius is 10*width.
        for i in range(1, 11): # Corresponds to radius units 1 through 10
            self.rings.append(i * self.ring_width)

        self.logger.info(f"All 10 scoring rings defined. Calculated ring width: {self.ring_width:.2f}px")
        self.logger.debug(f"Ring radii (px) from score 10 to 1: {[int(r) for r in self.rings]}")


    def get_debug_image(self, original_image):
        """Draws the detected center and all rings on a copy of the original image."""
        output = original_image.copy()
        if self.center:
            self.logger.debug("Drawing detected center and rings on debug image.")
            # Draw center point
            cv2.circle(output, self.center, 5, (255, 0, 0), -1) # Blue dot for center
            # Draw the main detected ring (7-ring)
            cv2.circle(output, self.center, int(self.radius_of_7_ring_line), (0, 255, 0), 3) # Green for the detected 7-ring
            
            # Draw all calculated rings
            for i, r in enumerate(self.rings):
                score = 10 - i
                # Use different colors for inner/outer rings for clarity
                color = (255, 150, 0) if score > 6 else (0, 100, 255) # Orange for 7-10, Red-ish for 1-6
                cv2.circle(output, self.center, int(r), color, 2)
                # Add score labels
                cv2.putText(output, str(score), (self.center[0] + int(r) - 25, self.center[1] + 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        else:
            self.logger.warning("No center/rings to draw on debug image.")
        return output
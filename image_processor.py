import cv2
import numpy as np
import logging

class ImageProcessor:
    """Handles loading and basic pre-processing of the target image."""
    def __init__(self, image_path, debug=False):
        self.image_path = image_path
        self.debug = debug
        self.logger = logging.getLogger(self.__class__.__name__)
        
        self.original_image = cv2.imread(self.image_path)
        if self.original_image is None:
            self.logger.error(f"Image not found at {self.image_path}")
            raise FileNotFoundError(f"Image not found at {self.image_path}")
        
        self.logger.info(f"Successfully loaded image from {self.image_path}")
        self.gray_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2GRAY)
        self.processed_image = None

    def preprocess(self, blur_kernel_size=(9, 9)):
        """Applies a Gaussian blur to the grayscale image to reduce noise."""
        self.logger.info(f"Applying Gaussian blur with kernel size {blur_kernel_size}...")
        self.processed_image = cv2.GaussianBlur(self.gray_image, blur_kernel_size, 0)
        self.logger.info("Image pre-processing complete.")
        
        if self.debug:
            cv2.imshow("Pre-processed Image", self.processed_image)
            self.logger.debug("Displaying pre-processed (blurred) image. Press any key to continue.")
            cv2.waitKey(0)
            cv2.destroyAllWindows()  # Changed from destroyWindow to destroyAllWindows
            
        return self.processed_image

    def get_debug_image(self):
        """Returns the pre-processed (blurred grayscale) image for debugging."""
        if self.processed_image is not None:
            return self.processed_image
        else:
            # Return original gray if not processed yet
            return self.gray_image
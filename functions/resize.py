import cv2
import numpy as np

def resize(image : np.ndarray, 
           max_width : int =None, 
           max_height : int =None
           ) -> np.ndarray:
    """
    ======
    Resize
    ======

    Resizes image.

    :param image ndarray: Image to resize
    :param max_width int: Maximum width
    :param max_height int: Maximum height
    """
    
    h, w = image.shape[:2]
    aspect_ratio = w/h
    
    if max_width is None:
        new_height = int(max_height/aspect_ratio)
        resized_image = cv2.resize(image, (max_height, new_height), interpolation=cv2.INTER_NEAREST)
    else:
        new_width = int(max_width * aspect_ratio)
        resized_image = cv2.resize(image, (new_width, max_width), interpolation=cv2.INTER_NEAREST)

    return resized_image
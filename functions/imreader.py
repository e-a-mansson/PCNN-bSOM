import numpy as np
import cv2

def imreader(
        path: str,
        gray_scale = False,
        resize_img = False,
        max_w = None,
        max_h = None,
        top_left = None,
        ) -> np.array:
    """
    Reads image from path

    :param str path: Image path
    :param bool gray_scale: True if grayscale 
    :param bool resize_img: True if resize
    :param int max_w: Maximum width of resized image
    :param int max_h: Maximum height of resized image

    :return img/img_r [array]: Array of DNs
    """
    
    if gray_scale:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    else:
        img = cv2.imread(path)

    if resize_img:
        h, w = img.shape[:2]
        ratio = w/h

        if max_w is None:
            n_h = int(max_h/ratio)
            img_r = cv2.resize(img, (max_h, n_h))
        else:
            n_w = int(max_w * ratio)
            img_r = cv2.resize(img, (n_w, max_w))

        if top_left is not None:
            return img_r[top_left[0]:, top_left[1]:]
        else:
            return img_r

    if top_left is not None:
        return img[top_left[0]:, top_left[1]:]
    else:
        return img

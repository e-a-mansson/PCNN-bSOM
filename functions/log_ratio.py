import numpy as np

def log_ratio(
        img_1: np.array, 
        img_2: np.array,
        ) -> np.array:
    """
    =========
    Log ratio
    =========

    Calculates the log ratio only considering
    negative changes.
    
    :param array img_1: Image 1
    :param array img_2: Image 2

    :return array
    """

    with np.errstate(divide='ignore', invalid='ignore'):
        difference = np.divide(img_1, img_2) * ((img_1 - img_2) > 0)
        new_max = np.unique(difference)[-3]
        difference = np.nan_to_num(difference, copy=False, nan=0.0, posinf=new_max, neginf=0.0)
        difference = np.nan_to_num(np.log(difference), neginf=0.0)
        return (difference > 0) * difference

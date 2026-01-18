import os

def get_paths(entry_point: str) -> list:
    
    path_list = []
    try:
        obj = os.scandir(entry_point)
    except:
        path_list.append(entry_point)
        return path_list

    for entry in obj:
        if entry.is_file() and any(x in entry.name for x in ['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp']):
            entry_point = entry_point.strip('/')
            path_list.append(entry_point + '/' +  entry.name)

    return path_list
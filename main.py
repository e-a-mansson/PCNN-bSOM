import cv2
import numpy as np

from classes.bcolors import Colors
from classes.pulse_network import PulseNetwork
from classes.som import bSOM

import tqdm
from functions.get_paths import*
from functions.imreader import*
from functions.log_ratio import*
from functions.calc_performance import*


def PCNN_SOM():
    folder = 'italy'

    MAX_W = 1024
    resize = True

    img_list = []
    paths_pre = get_paths(f"data/{folder}/pre")

    for path in paths_pre:
        img_list.append(imreader(path, gray_scale=True, resize_img=resize, max_w=MAX_W))

    paths_post = get_paths(f"data/{folder}/post")
    img_post = []
    for path in paths_post:
        img_post.append(imreader(path, gray_scale=True, resize_img=resize, max_w=MAX_W))
    
    diff_list = []
    for img in img_list:
        for post in img_post:
            ratio = log_ratio(img, post)
            diff_list.append(ratio)


    max_t = 128
    dim = 9
    alpha_factor = 0.05
    width_downsample = 512
    g_std = 3.0
    pn = PulseNetwork(input_data=diff_list,
                      max_t=max_t, 
                      rand_g=True, 
                      rand_dat=True, 
                      g_dim=dim,
                      g_std=g_std,
                      disp_kernel=False, 
                      store_activation_maps=True,
                      disp_evolution=False,
                      alpha_factor=alpha_factor,
                      downsampled_size=width_downsample)
        
    pn.auto_parameters()
    pn.time_evolution()

    # Load AOI mask
    AOI = cv2.imread(f"data/{folder}/AOI.png", cv2.IMREAD_GRAYSCALE)
    AOI = cv2.resize(AOI, (np.shape(pn.TM_downsampled[0])[1], np.shape(pn.TM_downsampled[0])[0]))
    AOI = np.where(AOI > 0, 1, 0)

    input_vectors = np.asarray(pn.TM_downsampled).reshape(-1, max_t)
    aoi_vector = AOI.reshape(-1)
    filtered_vectors = input_vectors[aoi_vector == 1]

    num_neurons = 16
    max_epochs = 32
    max_dim = num_neurons - 1
    kernel_std = 3.0
    som = bSOM(input_tensor=np.asarray(pn.TM),
               input_vectors=filtered_vectors,
               num_neurons=num_neurons,
               max_epochs=max_epochs,
               max_kernel_dim=max_dim,
               kernel_std=kernel_std,
               show_weights=False,
               store_weights=False)
    
    som.organise()
    som.map_input()
    som.visualise_map()


    # Create mask and labels
    mask = cv2.imread(f"data/{folder}/AOI.png", cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, (np.shape(pn.TM)[2], np.shape(pn.TM)[1]))
    mask = np.where(mask > 0, 1, 0)
    mask = mask.reshape(-1)

    labels = (imreader(get_paths(f"data/{folder}/gt")[0], gray_scale=True, resize_img=resize, max_w=MAX_W) > 0).astype(np.uint8)
    labels = cv2.resize(labels, (np.shape(pn.TM)[2], np.shape(pn.TM)[1]))
    labels = labels.reshape(-1)

    vectors = som.som_map_binary.reshape(-1)
    masked_vectors = vectors[mask == 1]
    masked_labels = labels[mask == 1]

    # Calculate performance scores
    performance = calc_performance(masked_vectors, masked_labels)
    print(Colors.BOLD + Colors.UNDERLINE + "Performance Metrics:" + Colors.ENDC)
    for key, value in performance.items():
        print(f"{key}: {value}")

    return performance

def multiple_runs(num_runs : int):
    perf_list = []
    for i in tqdm.tqdm(range(num_runs), desc="Multiple Runs"):
        print()
        print(Colors.UNDERLINE + Colors.BOLD + f"Run {i+1}/{num_runs}" + Colors.ENDC)
        perf = PCNN_SOM()
        perf_list.append(perf)

    # Calculate average performance
    avg_performance = {}
    for key in perf_list[0].keys():
        avg_performance[key] = np.mean([perf[key] for perf in perf_list])

    print(Colors.BOLD + Colors.UNDERLINE + f"Average Performance over {num_runs} runs:" + Colors.ENDC)
    for key, value in avg_performance.items():
        print(f"{key}: {value}")
    

if __name__ == '__main__':
    multiple_runs(3)

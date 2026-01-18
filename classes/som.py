import numpy as np
import tqdm, os
import matplotlib.pyplot as plt
from classes.bcolors import Colors


class bSOM:
    """
    ============================================
    Binary Self-Organising Map (Kohonen Network)
    ============================================

    1D Binary Self-Organising Map. Inspired by the following works.

    References
    ----------

    [1] T. Kohonen, Self-Organizing Maps, 3rd ed. 2001.
    Berlin, Heidelberg: Springer Berlin Heidelberg,
    2001. doi: 10.1007/978-3-642-56927-2.

    [2] T. Yamakawa, K. Horio, and T. Hiratsuka, “Advanced 
    self-organizing maps using binary weight vector and 
    its digital hardware design,” in ICONIP '02: 
    proceedings of the 9th International Conference on 
    Neural Information Processing: computational 
    intelligence for the E-age: November 18-22, 2002, 
    Singapore, IEEE, 2004. doi: 10.1109/ICONIP.2002.1202837.

    [3] K. Appiah et al., “A binary Self-Organizing Map and its 
    FPGA implementation,” in 2009 International Joint 
    Conference on Neural Networks, IEEE, 2009, pp. 164-71. 
    doi: 10.1109/IJCNN.2009.5179001.

    [4] A. Santana, A. Morais, and M. G. Quiles, “An alternative 
    approach for binary and categorical self-organizing maps,” 
    in Proceedings of International Joint Conference on Neural 
    Networks, IEEE, 2017, pp. 2604-2610. doi: 10.1109/IJCNN.2017.7966174.
    """

    def __init__(self,
                 input_tensor : np.ndarray,
                 input_vectors : np.ndarray,
                 num_neurons : int,
                 max_epochs : int,
                 max_kernel_dim : int,
                 kernel_std : float = None,

                 # Flags
                 show_weights : bool = False,
                 store_weights : bool = False,
                 ) -> None:
        """
        Network constructor.
        
        :param input_vectors ndarray: Input tensor, of form N x M x K
        :param num_neurons int: Number of neurons
        :param max_epochs int: Number of epochs
        :param max_kernel_dim int: Maximum kernel size, e.g. 3 -> 3 x 3
        :param kernel_std float: Standard deviation of Gaussian kernel

        :param show_weights bool: Flag to show weights during training
        :param store_weights bool: Flag to store weights during training
        """
        
        self.input_tensor = input_tensor
        self.input_vectors = input_vectors
        self.num_neurons = num_neurons
        self.max_epochs = max_epochs
        self.max_kernel_dim = max_kernel_dim
        self.kernel_std = kernel_std

        # Input dimensions
        self.dim0 = np.shape(self.input_tensor)[0]    # Vector dimension
        self.dim1 = np.shape(self.input_tensor)[1]    # Original dim 1
        self.dim2 = np.shape(self.input_tensor)[2]    # Original dim 2

        # Initialize weight vectors to be random logical array
        self.weight_vector = np.random.randint(0, 2, (num_neurons, self.dim0))

        self.stored_weights = []
        self.kernel = None

        # 2D SOM map
        self.som_map = np.zeros((self.dim1, self.dim2))
        self.som_map_binary = np.zeros((self.dim1, self.dim2))

        # Flags
        self.show_weights = show_weights
        self.store_weights = store_weights


    def visualise_map(self) -> None:
        """
        =============
        Visualise Map
        =============

        Visualises map
        """

        # Setting font
        plt.rc('font',**{'family':'serif','serif':['Baskerville']})

        # Map plot
        _, ax = plt.subplots(1, 2, gridspec_kw={'width_ratios': [3, 1]})
        ax[0].imshow(self.som_map, cmap='plasma', interpolation=None)
        plt.sca(ax[0])
        plt.title("SOM")

        # Weight plot
        ax[1].imshow(self.weight_vector.transpose(), cmap='binary_r', interpolation=None)
        plt.sca(ax[1])
        plt.title("Weights")
        plt.xticks(range(self.num_neurons))
        plt.show()


    def map_input(self) -> None:
        """
        =========
        Map input
        =========

        Maps input tensor to organised neuron in SOM.
        """

        # Find index of minimum weight vector sum
        min = np.inf
        min_index = -1
        for i, vec in enumerate(self.weight_vector):
            new_min = np.sum(vec)
            if new_min < min:
                min = new_min
                min_index = i

        for i in tqdm.tqdm(range(self.dim1), desc="Mapping input"):
            for j in range(self.dim2):
                vec = self.input_tensor[:, i, j]
                bmu_index = self.best_matching_unit(vec, self.weight_vector)
                self.som_map[i, j] = bmu_index
                if bmu_index != min_index:
                    self.som_map_binary[i, j] = 1


    def visualise_weights(self):
        """
        =================
        Visualise Weights
        =================
        
        Visualises weights in terminal.
        """

        os.system('cls' if os.name == 'nt' else 'clear')
        for k in range(self.num_neurons):
            tmp = f"N{k}{' '*(3 - len(str(k)))}"
            for j in range(self.dim0):
                if self.weight_vector[k, j] == 0:
                    entry = f"{Colors.BLACK}\u2588{Colors.ENDC}"
                else:
                    entry = f"{Colors.LIGHT_WHITE}\u2588{Colors.ENDC}"
                tmp += ''.join(entry)
            print(tmp)     


    def organise(self) -> None:
        """
        ========
        Organise
        ========

        Organises bSOM by first finding the 
        best matching unit and then updating
        the weight vector in addition to its
        neighborhood.
        """

        for epoch in tqdm.tqdm(range(self.max_epochs), desc="Organising map"):
            for i, x in enumerate(self.input_vectors):
                bmu_index = self.best_matching_unit(x, self.weight_vector)
                self.update_neighborhood(x, epoch, bmu_index)

            if self.show_weights: self.visualise_weights()
            if self.store_weights: self.stored_weights.append(np.copy(self.weight_vector))
            

    def update_neighborhood(self,
                            x : np.ndarray,
                            epoch : int,
                            bmu_index : int
                            )->None:
        """
        ==================
        Update Neigborhood
        ==================

        Updates neighborhood around a location

        :param epoch int: Current epoch
        :param bmu_index int: Index of best matching unit, see Kohonen (2001)
        """
        

        # Generates 1D Gaussian kernel
        self.kernel = self.gen_timestep_gaussian(epoch)
        # Generate update probabilities
        coord_prob_dict = self.get_neighborhood(bmu_index)
        
        for index in coord_prob_dict.keys():
            xor = self.XOR(x, self.weight_vector[index])
            indices = np.nonzero(xor)[0]
            prob_vec = np.random.random(np.shape(indices))
            lr = self.learning_rate(epoch) # For convergence
            indices_update = indices[np.nonzero(prob_vec < coord_prob_dict[index])[0]]
            indices_update = indices_update[np.random.rand(indices_update.size) < lr]
            self.weight_vector[index].flat[indices_update] = np.logical_not(self.weight_vector.flat[indices_update])

    
    def best_matching_unit(self,
                           input_vec : np.ndarray,
                           weight_vec : np.ndarray
                           ) -> int:
        """
        ==================
        Best Matching Unit
        ==================
        Finds the best matching unit between input vector 
        (1D) and weight vectors, see Kohonen (2001)

        :param input_vec ndarray: Input vector

        :returns: bmu_index int
        """

        bmu = BMU(-1, np.inf)

        for i, w in enumerate(weight_vec):
            distance = self.hamming_distance(input_vec, w)
            #distance = self.jaccard_distance(input_vec, w)
            if distance < bmu.distance:
                bmu = BMU(i, distance)

        return bmu.index


    def gen_timestep_gaussian(self,
                              epoch : int
                              ) -> np.ndarray:
        """
        ================================
        Gaussian Kernel (time dependent)
        ================================

        Generates a 1D gaussian kernel with
        time dependent morphology

        :param epoch int: Current epoch

        :returns: ndarray Kernel
        """

        a = self.max_epochs/np.log(1/self.max_kernel_dim)
        dim = int(self.max_kernel_dim * np.exp(epoch/a)) + 1
        kernel = self.gen_1D_gaussian(dim)
        return kernel/np.max(kernel)
    

    def gen_1D_gaussian(self,
                        dim : int
                        ) -> np.ndarray:
        """
        ===========
        1D Gaussian
        ===========
        Generates a one dimensional gaussian kernel

        :param dim int: Current dimension

        :returns: ndarray Kernel
        """

        if np.mod(dim, 2) == 0:
            dim = dim + 1
        if self.kernel_std is None:
            self.kernel_std = 0.3 * ((dim - 1) * 0.5 - 1) + 0.8 # See OpenCV docs
        else:
            self.kernel_std = self.kernel_std

        ax = (np.linspace(-(dim - 1)/2.0, (dim - 1)/2.0, dim))
            
        return (np.exp(-0.5 * np.square(ax)/ self.kernel_std**2))
    

    def get_neighborhood(self,
                         bmu_index : int
                         ) -> dict:
        """
        ================
        Get Neighborhood
        ================
        For one dimensional case
        
        :param bmu_index int: Index of Best Matching Unit, see Kohonen (2001)

        :returns: dict Dictionary with keys = indicies and values = update probability
        """
        
        coord_prob_dict = {}
        radius = np.shape(self.kernel)[0]//2
        kern_index = 0
        for i in range(bmu_index - radius, bmu_index + radius + 1):
            index = i
            if i > self.num_neurons - 1:
                index = i - self.num_neurons
            if i < self.num_neurons and i < 0:
                index = i + self.num_neurons
            coord_prob_dict.update({index: self.kernel[kern_index]})
            kern_index += 1

        return coord_prob_dict
    

    def learning_rate(self, epoch : int) -> float:
        """
        =============
        Learning rate
        =============
        Calculates the learning rate.

        :param epoch int: Current timestep

        :returns: float
        """

        #return 1 - epoch/self.max_epochs
        return (1 - epoch/self.max_epochs)**6
    

    def XOR(self,
            vec1 : np.ndarray,
            vec2 : np.ndarray
            ) -> np.ndarray:
        """
        ===
        XOR
        ===

        Exclusive or implementation for code clarity

        :param vec1 ndarray: Vector 1
        :param vec2 ndarray: Vector 2

        :returns: ndarray
        """

        return vec1 != vec2
    

    def jaccard_distance(self,
                         A : np.ndarray, 
                         B : np.ndarray
                         ) -> float:
        """
        ================
        Jaccard Distance
        ================
        
        :param A ndarray: Binary vector
        :param B ndarray: Binary vector

        :returns: jaccard_distance float
        """

        A = A.astype(bool)
        B = B.astype(bool)
        intersection = np.sum(np.bitwise_and(A,B))
        union = np.sum(np.bitwise_or(A,B))
        if union == 0:
            return 1
        else:
            return 1 - intersection/union


    def hamming_distance(self,
                        vec1 : np.ndarray, 
                        vec2 : np.ndarray
                        ) -> np.ndarray:
        """
        ================
        Hamming Distance
        ================
        Calculates the hamming distance as the 
        sum of the XOR vector over vec1 and vec2

        :param vec1 ndarray: Vector 1
        :param vec2 ndarray: Vector 2

        :returns: int
        """

        #return np.sum(vec1 != vec2)
        return np.count_nonzero(vec1 != vec2)
    


class BMU:
    """
    ===
    BMU
    ===

    Helper class for comparing distances
    """
    def __init__(self, 
                 index : int, 
                 distance : float
                 ) -> None:
        """
        BMU constructor.
        
        :param index int: Index of unit
        :param distance float Hamming distance
        """

        self.index = index
        self.distance = distance

    def __lt__(self, other):
        return self.distance < other.distance
import numpy as np
import os
import cv2

from classes.bcolors import*
from functions.resize import*

class PulseNetwork:
    """
    ============================
    Pulse-Coupled Neural Network
    ============================

    SPCNN/RCNN implementation.

    References
    ----------

    [1] R. Eckhorn, H. J. Reitboeck, M. Arndt, and P. Dicke, 
    “Feature Linking via Synchronization among Distributed 
    Assemblies: Simulations of Results from Cat Visual Cortex,” 
    Neural computation, vol. 2, no. 3, pp. 293-307, 1990, 
    doi: 10.1162/neco.1990.2.3.293.

    [2] Y. Chen, S. -K. Park, Y. Ma and R. Ala, "A New Automatic 
    Parameter Setting Method of a Simplified PCNN for Image Segmentation," 
    in IEEE Transactions on Neural Networks, vol. 22, no. 6, pp. 880-892, 
    June 2011, doi: 10.1109/TNN.2011.2128880.

    [3] H. Liu et al., “Random-Coupled Neural Network,” Electronics (Basel), 
    vol. 13, no. 21, pp. 4297-, 2024, doi: 10.3390/electronics13214297.
    """

    def __init__(
        self,
        input_data : list,
        max_t : int,
        g_dim : int = 3,
        g_std : int = None,
        rand_g : bool = False,
        rand_dat : bool = False,
        disp_kernel : bool = False,
        store_activation_maps : bool = False,
        disp_evolution : bool = False,
        alpha_factor : float = 1,
        downsampled_size : int = 64
    ) -> None:
        """
        Network constructor

        :param input_data [list]: Input data
        :param max_t [int]: Maximum number of timesteps
        :param beta [float]: Linking strength coefficient
        :param alpha_theta [float]: Exponential decay coefficient of dynamic threshold
        :param alpha_U [float]: Exponential decay coefficient of the membrane potential
        :param V_theta [float]: Amplitude coefficient of dynamic threshold
        :param V_U [float]: Amplitude coefficient of membrane potential (set to 1 by convention)
        :param g_dim [int]: Specifies dimension of Gaussian kernel (dim X dim)
        :param g_std [int]: Standard deviation of Gaussian kernel
        :param rand_g [bool]: True = RCNN, False = SPCNN
        """

        # Input data
        self.input_data = input_data

        # Metadata
        self.shape = np.shape(input_data[0])
        self.N = len(self.input_data)
        self.set_max = None

        # Hyperparameters
        self.max_t = max_t
        self.beta = []
        self.alpha_theta = []
        self.alpha_U = []
        self.V_theta = []
        self.V_U = []

        # Gaussian kernel parameters
        self.g_dim = g_dim
        self.g_std = g_std
        self.rand_g = rand_g
        self.kernel = None

        # Flags
        self.rand_dat = rand_dat
        self.disp_kernel = disp_kernel
        self.store_activation_maps = store_activation_maps
        self.downsampled_size = downsampled_size
        self.disp_evolution = disp_evolution

        # Time matrix
        self.TM = []
        self.TM_downsampled = []

        # Alpha factor
        self.alpha_factor = alpha_factor

    
    def generate_inactivation_matrix(self) -> np.ndarray:
        """
        Generates random inactivation matrix
        """
        if self.g_std is None:
            std = 0.3 * ((self.g_dim - 1) * 0.5 - 1) + 0.8 # See OpenCV docs
        else:
            std = self.g_std

        inactivation_matrix = np.random.normal(0, std, (self.g_dim, self.g_dim))
        inactivation_matrix = cv2.normalize(inactivation_matrix, None, 0, 1.0, cv2.NORM_MINMAX, cv2.CV_32F)
        return inactivation_matrix
    

    def generate_gaussian_kernel(self) -> np.ndarray:
        """
        Generates Gaussian kernel
        """

        if self.g_std is None:
            std = 0.3 * ((self.g_dim - 1) * 0.5 - 1) + 0.8 # See OpenCV docs
        else:
            std = self.g_std
            

        ax = (np.linspace(-(self.g_dim - 1)
                            / 2.0, (self.g_dim - 1)
                            / 2.0, self.g_dim))
        
        gaussian = (np.exp(-0.5 * np.square(ax)
                            / std**2))
        
        kernel = np.outer(gaussian, gaussian)

        # Center element = 0 to avoid self-feedback
        if self.g_dim % 2 != 0:
            kernel[int(np.ceil(self.g_dim/2)) - 1, 
                    int(np.ceil(self.g_dim/2)) - 1] = 0
            
        kernel = cv2.normalize(kernel, None, 0, 1.0, cv2.NORM_MINMAX, cv2.CV_32F)
        return kernel
    

    def generate_weighted_inactivation_matrix(self):
        """
        Generates weighted random inactivation matrix
        """
        if self.rand_g:
            G = self.generate_gaussian_kernel()
            D = self.generate_inactivation_matrix()
            M = G * (D < G)
        else:
            M = self.generate_gaussian_kernel()

        norm_const = 1/np.max(M)
        self.kernel = M * norm_const
        

    def display_kernel(self) -> None:
        os.system('cls' if os.name == 'nt' else 'clear')
        print(f"{Colors.BLUE}{'=' * self.g_dim * 7}{Colors.ENDC}")
        for k in range(self.g_dim):
            tmp = ''
            for j in range(self.g_dim):
                nums = f"{self.kernel[k][j] :.5f}"
                if self.kernel[k][j] <= 0:
                    entry = f"{Colors.RED}[{nums[0:5]}]{Colors.ENDC}"
                else:
                    entry = f"{Colors.YELLOW}[{nums[0:5]}]{Colors.ENDC}"
                tmp += ''.join(entry)
            print(tmp)


    def auto_parameters(self) -> None:
        
        for data in self.input_data:
            # Often set to 1 according to available literature.
            V_U = 1.0

            # Alpha U
            channel_norm = cv2.normalize(data, None, 0, 1.0, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
            alpha_U = np.log(1/np.std(channel_norm))

            # Beta
            channel_norm_0_255 = cv2.normalize(data, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8UC1)
            S_prime, _ = cv2.threshold(channel_norm_0_255, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            S_prime = S_prime/255
            S_max = np.max(data)
            beta = ((S_max/S_prime) - 1)/6*V_U

            # V theta
            V_theta = np.exp(-alpha_U) + 1 + 6*beta*V_U

            # Alpha theta
            M3 = (1 - np.exp(-3*alpha_U))/(1 - np.exp(-alpha_U)) + 6*beta*V_U*np.exp(-alpha_U)
            alpha_theta = np.log(V_theta/(S_prime*M3))

            self.beta.append(beta)
            self.alpha_theta.append(alpha_theta)
            self.alpha_U.append(alpha_U)
            self.V_theta.append(V_theta)
            self.V_U.append(V_U )


    def time_evolution(self, max_iter : int = None):

        # Initializing arrays
        zero_mat = np.zeros(self.shape)
        U = np.zeros(self.shape)
        theta = np.ones(self.shape)
        Y = np.ones(self.shape)
        TM = []
        t = 0
        ind = 0

        # Text parameters
        origin = (self.shape[0]//100, 2*self.shape[0]//100)
        font = cv2.FONT_HERSHEY_PLAIN
        font_scale = self.shape[0]//1000
        color_w = (255,255,255)
        color_k = (0,0,0)
        thickness = 1

        # Evolve
        while True:
            if max_iter is not None and t >= max_iter:
                self.TM = np.stack(TM)
                break

            # Generates gaussian kernel
            self.generate_weighted_inactivation_matrix()

            if t == self.max_t:
                break
            if self.rand_dat:
                ind = np.random.randint(self.N)
            elif (ind == self.N):
                ind = 0


            # Linking strength coefficient
            beta = self.beta[ind] 
        
            # Exponential decay of dynamic threshold
            alpha_theta = self.alpha_theta[ind] * self.alpha_factor 
        
            # Exponential decay coefficient of the membrane potential
            alpha_U = self.alpha_U[ind] 
        
            # Amplitude coefficient of dynamic threshold
            V_theta = self.V_theta[ind] 
        
            # Amplitude coefficient of membrane potential (set to 1 by convention)
            V_U = self.V_U[ind]


            # [1] Feeding input
            L = cv2.filter2D(Y, -1, self.kernel, borderType=cv2.BORDER_ISOLATED)

            # [2] Neural internal activity
            U = self.input_data[ind] * (1 + beta * V_U * L ) + np.exp(-alpha_U) * U

            # [3] Activation map
            Y = np.double(U > theta)

            # [4] Updating dynamic threshold
            theta = np.multiply(np.exp(-alpha_theta), theta) + V_theta * Y


            # Storing activation maps
            if self.store_activation_maps:
                self.TM.append(Y)
                self.TM_downsampled.append(resize(Y, self.downsampled_size))

            # Displaying kernel
            if self.disp_kernel:
                self.display_kernel()

            # Displaying input (blue) and activation maps (red)
            if self.disp_evolution:
                Y_norm = cv2.normalize(Y, None, 0, 1.0, cv2.NORM_MINMAX, cv2.CV_64F)
                input_dat_norm = cv2.normalize(self.input_data[ind], None, 0, 1.0, cv2.NORM_MINMAX, cv2.CV_64F)

                frame = cv2.merge([input_dat_norm - Y_norm, zero_mat, Y_norm])

                txt_str = '['
                for i in range(self.N):
                    if i == ind:
                        txt_str += ''.join(" ")
                    else:
                        txt_str += ''.join("|")
                txt_str += ''.join(f"] {ind}")
                
                frame = cv2.putText(frame, txt_str, origin, font, font_scale, color_k, thickness + 1, cv2.LINE_AA)
                frame = cv2.putText(frame, txt_str, origin, font, font_scale, color_w, thickness, cv2.LINE_AA)

                cv2.imshow(f"Input (B), Activation (R)", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
            t += 1
            ind += 1
        cv2.destroyAllWindows()


                
            


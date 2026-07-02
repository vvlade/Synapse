import numpy as np

class Dense:
    """
    A fully connected (dense) neural network layer.

    This layer performs the linear transformation:

        y = Wx + b

    where:
        x : input vector
        W : weight matrix
        b : bias vector
        y : output vector
    """
    def __init__(self, input_size: int, neurons: int):
        """
        Initialize a dense layer.

        Parameters
        ----------
        input_size : int
            Number of features expected in the input vector.

        neurons : int
            Number of neurons (outputs) in the layer.
        """
        self.weights: np.ndarray = self._initialize_weights(input_size, neurons)
        self.biases: np.ndarray = np.zeros((neurons))
        self.input_size: int = input_size
        self.output_size: int = neurons

        self.last_input: np.ndarray | None = None

        self.dL_dW: np.ndarray = np.zeros((neurons, input_size))
        self.dL_dB: np.ndarray = np.zeros((neurons))


    def _initialize_weights(self, input_size: int, neurons: int) -> np.ndarray:
        return 2 * np.random.random_sample((neurons, input_size)) - 1


    def forward(self, inputs: np.ndarray) -> np.ndarray:
        """
        Perform a forward pass through the layer.

        Parameters
        ----------
        inputs : np.ndarray
            Input vector of shape (input_size,).

        Returns
        -------
        np.ndarray
            Output vector of shape (output_size,).
        """
        if inputs.shape != (self.input_size,):
            raise ValueError( f"Expected input shape {(self.input_size,)}, got {inputs.shape}.")
        self.last_input = inputs.copy()
        return self.weights @ inputs + self.biases


    def backward(self, dL_dy: np.ndarray) -> np.ndarray:
        """
        Perform the backward pass.

        Parameters
        ----------
        dL_dy : np.ndarray
            Gradient of the loss with respect to the layer output.
            Shape: (output_size,).

        Returns
        -------
        np.ndarray
            Gradient of the loss with respect to the layer input.
            Shape: (input_size,).
        
        Raises
        ------
        ValueError
            If the gradient shape is incorrect.

        RuntimeError
            If backward() is called before forward().
        """
        if dL_dy.shape != (self.output_size,):
            raise ValueError(f"Expected gradient shape {(self.output_size,)}, got {dL_dy.shape}.")

        if self.last_input is None:
            raise RuntimeError("Cannot call backward() before forward()")

        self.dL_dW = np.outer(dL_dy, self.last_input)
        self.dL_dB = dL_dy.copy()
        dL_dX: np.ndarray = self.weights.T @ dL_dy

        return dL_dX
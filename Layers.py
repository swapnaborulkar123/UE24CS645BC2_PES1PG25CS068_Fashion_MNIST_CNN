import numpy as np


# -----------------------------------
# Convolution Layer
# -----------------------------------

class ConvLayer:

    def __init__(self, num_filters, filter_size):

        self.num_filters = num_filters
        self.filter_size = filter_size

        # Create random filters
        self.filters = np.random.randn(
            num_filters,
            filter_size,
            filter_size
        ) / (filter_size * filter_size)

    # Generate image regions
    def iterate_regions(self, image):

        h, w = image.shape

        for i in range(h - self.filter_size + 1):
            for j in range(w - self.filter_size + 1):

                region = image[
                    i:(i + self.filter_size),
                    j:(j + self.filter_size)
                ]

                yield region, i, j

    # Forward pass
    def forward(self, input):

        self.last_input = input

        h, w = input.shape

        output = np.zeros((
            h - self.filter_size + 1,
            w - self.filter_size + 1,
            self.num_filters
        ))

        for region, i, j in self.iterate_regions(input):

            output[i, j] = np.sum(
                region * self.filters,
                axis=(1, 2)
            )

        return output


# -----------------------------------
# Max Pooling Layer
# -----------------------------------

class MaxPool:

    # Generate image regions
    def iterate_regions(self, image):

        h, w, num_filters = image.shape

        new_h = h // 2
        new_w = w // 2

        for i in range(new_h):
            for j in range(new_w):

                region = image[
                    (i * 2):(i * 2 + 2),
                    (j * 2):(j * 2 + 2)
                ]

                yield region, i, j

    # Forward pass
    def forward(self, input):

        self.last_input = input

        h, w, num_filters = input.shape

        output = np.zeros((
            h // 2,
            w // 2,
            num_filters
        ))

        for region, i, j in self.iterate_regions(input):

            output[i, j] = np.amax(region, axis=(0, 1))

        return output


# -----------------------------------
# Fully Connected Layer (Softmax)
# -----------------------------------

class Softmax:

    def __init__(self, input_len, nodes):

        self.weights = np.random.randn(input_len, nodes) / input_len
        self.biases = np.zeros(nodes)

    # Forward pass
    def forward(self, input):

        self.last_input_shape = input.shape

        input = input.flatten()
        self.last_input = input

        totals = np.dot(input, self.weights) + self.biases

        self.last_totals = totals

        exp = np.exp(totals)

        return exp / np.sum(exp, axis=0)

    # Backward pass
    def backprop(self, d_L_d_out, learning_rate):

        for i, gradient in enumerate(d_L_d_out):

            if gradient == 0:
                continue

            # Calculate softmax gradients
            t_exp = np.exp(self.last_totals)

            S = np.sum(t_exp)

            d_out_d_t = -t_exp[i] * t_exp / (S ** 2)

            d_out_d_t[i] = (
                t_exp[i] * (S - t_exp[i]) / (S ** 2)
            )

            # Gradients for totals
            d_L_d_t = gradient * d_out_d_t

            # Gradients for weights
            d_L_d_w = (
                self.last_input[np.newaxis].T
                @ d_L_d_t[np.newaxis]
            )

            # Gradients for biases
            d_L_d_b = d_L_d_t

            # Gradients for inputs
            d_L_d_inputs = self.weights @ d_L_d_t

            # Update weights and biases
            self.weights -= learning_rate * d_L_d_w

            self.biases -= learning_rate * d_L_d_b

            return d_L_d_inputs.reshape(
                self.last_input_shape
            )
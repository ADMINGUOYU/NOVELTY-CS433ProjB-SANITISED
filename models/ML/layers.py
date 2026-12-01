# file: layers.py
# sourced from my own implementation of CS231n
# link: https://github.com/ADMINGUOYU/COMP4471-HKUST-/blob/main/assignment1/cs231n/layers.py
# Small shared NumPy layers
# TODO: consider extending to layers with back propagation for training

# import for type hinting
from __future__ import annotations

# import libraries
from builtins import range
import numpy as np
from typing import Callable

def affine_forward(x, w, b):
    """
    Computes the forward pass for an affine (fully-connected) layer.

    The input x has shape (N, d_1, ..., d_k) and contains a minibatch of N
    examples, where each example x[i] has shape (d_1, ..., d_k). We will
    reshape each input into a vector of dimension D = d_1 * ... * d_k, and
    then transform it to an output vector of dimension M.

    Inputs:
    - x: A numpy array containing input data, of shape (N, d_1, ..., d_k)
    - w: A numpy array of weights, of shape (D, M)
    - b: A numpy array of biases, of shape (M,)

    Returns a tuple of:
    - out: output, of shape (N, M)
    - cache: (x, w, b)
    """
    out = None
    ###########################################################################
    # TODO: Implement the affine forward pass. Store the result in out. You   #
    # will need to reshape the input into rows.                               #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # Reshape x to (N, D)
    N = x.shape[0]
    D = np.prod(x.shape[1:])
    x_reshaped = x.reshape(N, D)
    # NOTE: alternatively, we can also use x.reshape(N, -1) to automatically infer the value of D

    # Compute the output
    out = x_reshaped.dot(w) + b

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b)
    return out, cache


def affine_backward(dout, cache):
    """
    Computes the backward pass for an affine layer.

    Inputs:
    - dout: Upstream derivative, of shape (N, M)
    - cache: Tuple of:
      - x: Input data, of shape (N, d_1, ... d_k)
      - w: Weights, of shape (D, M)
      - b: Biases, of shape (M,)

    Returns a tuple of:
    - dx: Gradient with respect to x, of shape (N, d1, ..., d_k)
    - dw: Gradient with respect to w, of shape (D, M)
    - db: Gradient with respect to b, of shape (M,)
    """
    x, w, b = cache
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Implement the affine backward pass.                               #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # Reshape x to (N, D)
    N = x.shape[0]
    D = np.prod(x.shape[1:])
    x_reshaped = x.reshape(N, D)
    # NOTE: alternatively, we can also use x.reshape(N, -1) to automatically infer the value of D

    # Compute gradients
    dx_reshaped = dout.dot(w.T) # (N, M) x (M, D) -> (N, D)
    dw = x_reshaped.T.dot(dout) # (D, N) x (N, M) -> (D, M)
    db = np.sum(dout, axis=0) # (M,) axis = 0 means we sum over rows
    
    # Reshape dx back to the shape of x
    dx = dx_reshaped.reshape(x.shape)

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def relu_forward(x):
    """
    Computes the forward pass for a layer of rectified linear units (ReLUs).

    Input:
    - x: Inputs, of any shape

    Returns a tuple of:
    - out: Output, of the same shape as x
    - cache: x
    """
    out = None
    ###########################################################################
    # TODO: Implement the ReLU forward pass.                                  #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    out = np.maximum(0, x)

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = x
    return out, cache


def relu_backward(dout, cache):
    """
    Computes the backward pass for a layer of rectified linear units (ReLUs).

    Input:
    - dout: Upstream derivatives, of any shape
    - cache: Input x, of same shape as dout

    Returns:
    - dx: Gradient with respect to x
    """
    dx, x = None, cache
    ###########################################################################
    # TODO: Implement the ReLU backward pass.                                 #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # NOTE: * is element-wise multiplication in numpy
    dx = dout * (x > 0).astype(dout.dtype)

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def batchnorm_forward(x, gamma, beta, bn_param):
    """
    Forward pass for batch normalization.

    During training the sample mean and (uncorrected) sample variance are
    computed from minibatch statistics and used to normalize the incoming data.
    During training we also keep an exponentially decaying running mean of the
    mean and variance of each feature, and these averages are used to normalize
    data at test-time.

    At each timestep we update the running averages for mean and variance using
    an exponential decay based on the momentum parameter:

    running_mean = momentum * running_mean + (1 - momentum) * sample_mean
    running_var = momentum * running_var + (1 - momentum) * sample_var

    Note that the batch normalization paper suggests a different test-time
    behavior: they compute sample mean and variance for each feature using a
    large number of training images rather than using a running average. For
    this implementation we have chosen to use running averages instead since
    they do not require an additional estimation step; the torch7
    implementation of batch normalization also uses running averages.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    mode = bn_param["mode"]
    eps = bn_param.get("eps", 1e-5)
    momentum = bn_param.get("momentum", 0.9)

    N, D = x.shape
    running_mean = bn_param.get("running_mean", np.zeros(D, dtype=x.dtype))
    running_var = bn_param.get("running_var", np.zeros(D, dtype=x.dtype))

    out, cache = None, None
    if mode == "train":
        #######################################################################
        # TODO: Implement the training-time forward pass for batch norm.      #
        # Use minibatch statistics to compute the mean and variance, use      #
        # these statistics to normalize the incoming data, and scale and      #
        # shift the normalized data using gamma and beta.                     #
        #                                                                     #
        # You should store the output in the variable out. Any intermediates  #
        # that you need for the backward pass should be stored in the cache   #
        # variable.                                                           #
        #                                                                     #
        # You should also use your computed sample mean and variance together #
        # with the momentum variable to update the running mean and running   #
        # variance, storing your result in the running_mean and running_var   #
        # variables.                                                          #
        #                                                                     #
        # Note that though you should be keeping track of the running         #
        # variance, you should normalize the data based on the standard       #
        # deviation (square root of variance) instead!                        #
        # Referencing the original paper (https://arxiv.org/abs/1502.03167)   #
        # might prove to be helpful.                                          #
        #######################################################################
        # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

        # What is batchnorm?
        # Batch normalization is a technique to normalize the activations of 
        # a layer across the batch dimension. It helps to stabilize and 
        # accelerate the training of deep neural networks.
        # -> batch norm is perform on an unit of batch data (N, D)
        # -> for each feature dimension, we compute the mean and variance across the batch dimension, 
        # and use these statistics to normalize the data
        # TARGET: get mean and var for each feature dimension.
        
        # Step 1: compute the sample mean and variance from the batch data
        sample_mean = np.mean(x, axis = 0) # shape (D,)
        sample_var = np.var(x, axis = 0) # shape (D,)

        # Step 2: normalize the batch data using the sample mean and variance
        x_normalized = (x - sample_mean) / np.sqrt(sample_var + eps) # shape (N, D)

        # Step 3: scale and shift the normalized data using gamma and beta
        out = gamma * x_normalized + beta # shape (N, D)

        # Step 4: update the running mean and variance using momentum
        running_mean = momentum * running_mean + (1 - momentum) * sample_mean # shape (D,)
        running_var = momentum * running_var + (1 - momentum) * sample_var # shape (D,)

        # Step 5: store the intermediate variables needed for backward pass in cache
        cache = (x, x_normalized, sample_mean, sample_var, gamma, beta, eps)

        # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
        #######################################################################
        #                           END OF YOUR CODE                          #
        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: Implement the test-time forward pass for batch normalization. #
        # Use the running mean and variance to normalize the incoming data,   #
        # then scale and shift the normalized data using gamma and beta.      #
        # Store the result in the out variable.                               #
        #######################################################################
        # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

        # At test time, we use the running mean and variance to normalize the data

        # step 1: Normalize the data using the running mean and variance
        x_normalized = (x - running_mean) / np.sqrt(running_var + eps) # shape (N, D)

        # step 2: Scale and shift the normalized data using gamma and beta
        out = gamma * x_normalized + beta # shape (N, D)

        # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
    else:
        raise ValueError('Invalid forward batchnorm mode "%s"' % mode)

    # Store the updated running means back into bn_param
    bn_param["running_mean"] = running_mean
    bn_param["running_var"] = running_var

    return out, cache


def batchnorm_backward(dout, cache):
    """
    Backward pass for batch normalization.

    For this implementation, you should write out a computation graph for
    batch normalization on paper and propagate gradients backward through
    intermediate nodes.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from batchnorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for batch normalization. Store the    #
    # results in the dx, dgamma, and dbeta variables.                         #
    # Referencing the original paper (https://arxiv.org/abs/1502.03167)       #
    # might prove to be helpful.                                              #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # unpack cache
    x, x_normalized, sample_mean, sample_var, gamma, beta, eps = cache

    # forward formula:
    # sample_mean = np.mean(x, axis = 0) # shape (D,)
    # sample_var = np.var(x, axis = 0) # shape (D,)
    # x_normalized = (x - sample_mean) / np.sqrt(sample_var + eps) # shape (N, D)
    # out = gamma * x_normalized + beta # shape (N, D)

    # we want to calculate the gradients of the loss with respect to x, gamma, and beta

    # 1. dbeta
    # dbeta = sum of dout over the batch dimension (N) for each feature dimension (D)
    dbeta = np.sum(dout, axis = 0) # shape (D,)

    # 2. dgamma
    # dgamma = sum of dout * x_normalized over the batch dimension (N) for each feature dimension (D)
    dgamma = np.sum(dout * x_normalized, axis = 0) # shape (D,)

    # 3. dx (this is bit more tricky)
    # x_normalized = (x - sample_mean) / np.sqrt(sample_var + eps)
    #              = (x - sample_mean) * (sample_var + eps)^{-1/2}
    # -> dx = d_normalized * 
    #         d(x - sample_mean) * (sample_var + eps)^{-1/2} + 
    #         d((sample_var + eps)^{-1/2}) * (x - sample_mean)
    #       = d_normalized * 
    #         (1 - dsample_mean) * (sample_var + eps)^{-1/2} +
    #         (-1/2) * (sample_var + eps)^{-3/2} * d_sample_var * (x - sample_mean) ...
    # NOTE: the above analysis (directly from d_normalized to dx) is a bit complicated, 
    # we can also break it down into smaller steps by introducing intermediate variables, 
    # which will make the backward pass easier to understand and implement. -> 
    # this would then be similar to computation graph.

    # d_normalized = dout * gamma # shape (N, D)
    d_normalized = dout * gamma # shape (N, D)
    # d_sample_var = sum of { d_normalized * (x - sample_mean) * (-1/2) * (sample_var + eps)^{-3/2} } # shape (D,)
    d_sample_var = np.sum(d_normalized * (x - sample_mean) * (-0.5) * (sample_var + eps)**(-1.5), axis = 0) # shape (D,)
    # d_sample_mean = sum of { d_normalized * (-1) * (sample_var + eps)^{-1/2} } + d_sample_var * sum of { (-2) * (x - sample_mean) } / N # shape (D,)
    d_sample_mean = np.sum(d_normalized * (-1) * (sample_var + eps)**(-0.5), axis = 0) + d_sample_var * np.sum(-2 * (x - sample_mean), axis = 0) / x.shape[0] # shape (D,)
    # dx = d_normalized * (sample_var + eps)^{-1/2} + d_sample_var * 2 * (x - sample_mean) / N + d_sample_mean / N # shape (N, D)
    dx = d_normalized * (sample_var + eps)**(-0.5) + d_sample_var * 2 * (x - sample_mean) / x.shape[0] + d_sample_mean / x.shape[0] # shape (N, D)


    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def batchnorm_backward_alt(dout, cache):
    """
    Alternative backward pass for batch normalization.

    For this implementation you should work out the derivatives for the batch
    normalizaton backward pass on paper and simplify as much as possible. You
    should be able to derive a simple expression for the backward pass.
    See the jupyter notebook for more hints.

    Note: This implementation should expect to receive the same cache variable
    as batchnorm_backward, but might not use all of the values in the cache.

    Inputs / outputs: Same as batchnorm_backward
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for batch normalization. Store the    #
    # results in the dx, dgamma, and dbeta variables.                         #
    #                                                                         #
    # After computing the gradient with respect to the centered inputs, you   #
    # should be able to compute gradients with respect to the inputs in a     #
    # single statement; our implementation fits on a single 80-character line.#
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # unpack cache
    x, x_normalized, sample_mean, sample_var, gamma, beta, eps = cache

    # we calculate dgamma and dbeta the same way as in the previous backward pass
    dbeta = np.sum(dout, axis = 0) # shape (D,)
    dgamma = np.sum(dout * x_normalized, axis = 0) # shape (D,)

    # for dx we simplify the previous obtained formula
    # NOTE: sum(x - sample_mean) = 0 -> we can get rid of the term with d_sample_mean)
    # NOTE: you can replace: (SAME FORMULA)
    #       - np.sum(dout, axis = 0) term with dbeta
    #       - np.sum(dout * x_normalized, axis = 0) term with dgamma

    # dx = (1. / x.shape[0]) * gamma * (sample_var + eps)**(-0.5) * \
    #     (x.shape[0] * dout \
    #      - np.sum(dout, axis = 0) \
    #      - x_normalized * np.sum(dout * x_normalized, axis = 0))

    # Further simplified:
    dx = (1. / x.shape[0]) * gamma * (sample_var + eps)**(-0.5) * \
        (x.shape[0] * dout - dbeta - x_normalized * dgamma)

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def layernorm_forward(x, gamma, beta, ln_param):
    """
    Forward pass for layer normalization.

    During both training and test-time, the incoming data is normalized per data-point,
    before being scaled by gamma and beta parameters identical to that of batch normalization.

    Note that in contrast to batch normalization, the behavior during train and test-time for
    layer normalization are identical, and we do not need to keep track of running averages
    of any sort.

    Input:
    - x: Data of shape (N, D)
    - gamma: Scale parameter of shape (D,)
    - beta: Shift paremeter of shape (D,)
    - ln_param: Dictionary with the following keys:
        - eps: Constant for numeric stability

    Returns a tuple of:
    - out: of shape (N, D)
    - cache: A tuple of values needed in the backward pass
    """
    out, cache = None, None
    eps = ln_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the training-time forward pass for layer norm.          #
    # Normalize the incoming data, and scale and  shift the normalized data   #
    #  using gamma and beta.                                                  #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of  batch normalization, and inserting a line or two of  #
    # well-placed code. In particular, can you think of any matrix            #
    # transformations you could perform, that would enable you to copy over   #
    # the batch norm code and leave it almost unchanged?                      #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # NOTE: We actually can transpose x, gamma, beta and use batch normalization
    # to implement layer normalization, but let's just write it out here for clarity
    # WHY also transpose gamma and beta? 
    # - because we want to keep the same formula as batch normalization
    # - gamma and beta are of shape (D,) which is the same as the feature dimension

    # step 1: compute the sample mean and variance from the data 
    # (note that we normalize per data-point, so we compute mean 
    # and var across the feature dimension D for each data-point)
    sample_mean = np.mean(x, axis = 1, keepdims = True) # shape (N, 1)
    sample_var = np.var(x, axis = 1, keepdims = True) # shape (N, 1)

    # step 2: normalize the data using the sample mean and variance
    x_normalized = (x - sample_mean) / np.sqrt(sample_var + eps) # shape (N, D)

    # step 3: scale and shift the normalized data using gamma and beta
    out = gamma * x_normalized + beta # shape (N, D)

    # save cache
    cache = (x, x_normalized, sample_mean, sample_var, gamma, beta, eps)

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def layernorm_backward(dout, cache):
    """
    Backward pass for layer normalization.

    For this implementation, you can heavily rely on the work you've done already
    for batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, D)
    - cache: Variable of intermediates from layernorm_forward.

    Returns a tuple of:
    - dx: Gradient with respect to inputs x, of shape (N, D)
    - dgamma: Gradient with respect to scale parameter gamma, of shape (D,)
    - dbeta: Gradient with respect to shift parameter beta, of shape (D,)
    """
    dx, dgamma, dbeta = None, None, None
    ###########################################################################
    # TODO: Implement the backward pass for layer norm.                       #
    #                                                                         #
    # HINT: this can be done by slightly modifying your training-time         #
    # implementation of batch normalization. The hints to the forward pass    #
    # still apply!                                                            #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # Actually, the formula is the same as batch normalization
    # the only difference is which axis we compute the summation
    # we can use the implementation above, but let's just write it out here for clarity

    # unpack cache
    x, x_normalized, sample_mean, sample_var, gamma, beta, eps = cache

    # 1. dbeta
    # dbeta = sum of dout over the batch dimension (N) for each feature dimension (D)
    dbeta = np.sum(dout, axis = 0) # shape (D,)

    # 2. dgamma
    # dgamma = sum of dout * x_normalized over the batch dimension (N) for each feature dimension (D)
    dgamma = np.sum(dout * x_normalized, axis = 0) # shape (D,)

    # 3. dx
    # d_normalized
    d_normalized = dout * gamma # shape (N, D)
    # d_sample_var
    d_sample_var = np.sum(d_normalized * (x - sample_mean) * (-0.5) * (sample_var + eps)**(-1.5), axis = 1, keepdims = True) # shape (N, 1)
    # d_sample_mean
    d_sample_mean = np.sum(d_normalized * (-1) * (sample_var + eps)**(-0.5), axis = 1, keepdims = True) + d_sample_var * np.sum(-2 * (x - sample_mean), axis = 1, keepdims = True) / x.shape[1] # shape (N, 1)
    # dx
    dx = d_normalized * (sample_var + eps)**(-0.5) + d_sample_var * 2 * (x - sample_mean) / x.shape[1] + d_sample_mean / x.shape[1] # shape (N, D)

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta


def dropout_forward(x, dropout_param):
    """
    Performs the forward pass for (inverted) dropout.

    Inputs:
    - x: Input data, of any shape
    - dropout_param: A dictionary with the following keys:
      - p: Dropout parameter. We keep each neuron output with probability p.
      - mode: 'test' or 'train'. If the mode is train, then perform dropout;
        if the mode is test, then just return the input.
      - seed: Seed for the random number generator. Passing seed makes this
        function deterministic, which is needed for gradient checking but not
        in real networks.

    Outputs:
    - out: Array of the same shape as x.
    - cache: tuple (dropout_param, mask). In training mode, mask is the dropout
      mask that was used to multiply the input; in test mode, mask is None.

    NOTE: Please implement **inverted** dropout, not the vanilla version of dropout.
    See http://cs231n.github.io/neural-networks-2/#reg for more details.

    NOTE 2: Keep in mind that p is the probability of **keep** a neuron
    output; this might be contrary to some sources, where it is referred to
    as the probability of dropping a neuron output.
    """
    p, mode = dropout_param["p"], dropout_param["mode"]
    if "seed" in dropout_param:
        np.random.seed(dropout_param["seed"])

    mask = None
    out = None

    if mode == "train":
        #######################################################################
        # TODO: Implement training phase forward pass for inverted dropout.   #
        # Store the dropout mask in the mask variable.                        #
        #######################################################################
        # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

        # Step 1: create a dropout mask. For each neuron output, 
        # we keep it with probability p, and drop it with probability (1 - p)
        mask = (np.random.rand(*x.shape) < p) / p # shape (same as x)
        # NOTE: we divide by p to make sure the expected value (average = 0.5) 
        # of the output is the same as the input, which is the key idea of 
        # inverted dropout

        # Step 2: apply the dropout mask to the input x
        out = x * mask # shape (same as x)

        # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
        #######################################################################
        #                           END OF YOUR CODE                          #
        #######################################################################
    elif mode == "test":
        #######################################################################
        # TODO: Implement the test phase forward pass for inverted dropout.   #
        #######################################################################
        # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

        out = x # we do not drop in test mode

        # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
        #######################################################################
        #                            END OF YOUR CODE                         #
        #######################################################################

    cache = (dropout_param, mask)
    out = out.astype(x.dtype, copy=False)

    return out, cache


def dropout_backward(dout, cache):
    """
    Perform the backward pass for (inverted) dropout.

    Inputs:
    - dout: Upstream derivatives, of any shape
    - cache: (dropout_param, mask) from dropout_forward.
    """
    dropout_param, mask = cache
    mode = dropout_param["mode"]

    dx = None
    if mode == "train":
        #######################################################################
        # TODO: Implement training phase backward pass for inverted dropout   #
        #######################################################################
        # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

        # We drop the dout to clear the gradients for the dropped neurons
        dx = dout * mask # shape (same as dout)

        # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
        #######################################################################
        #                          END OF YOUR CODE                           #
        #######################################################################
    elif mode == "test":
        dx = dout
    return dx


def conv_forward_naive(x, w, b, conv_param):
    """
    A naive implementation of the forward pass for a convolutional layer.

    The input consists of N data points, each with C channels, height H and
    width W. We convolve each input with F different filters, where each filter
    spans all C channels and has height HH and width WW.

    Input:
    - x: Input data of shape (N, C, H, W)
    - w: Filter weights of shape (F, C, HH, WW)
    - b: Biases, of shape (F,)
    - conv_param: A dictionary with the following keys:
      - 'stride': The number of pixels between adjacent receptive fields in the
        horizontal and vertical directions.
      - 'pad': The number of pixels that will be used to zero-pad the input.


    During padding, 'pad' zeros should be placed symmetrically (i.e equally on both sides)
    along the height and width axes of the input. Be careful not to modfiy the original
    input x directly.

    Returns a tuple of:
    - out: Output data, of shape (N, F, H', W') where H' and W' are given by
      H' = 1 + (H + 2 * pad - HH) / stride
      W' = 1 + (W + 2 * pad - WW) / stride
    - cache: (x, w, b, conv_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the convolutional forward pass.                         #
    # Hint: you can use the function np.pad for padding.                      #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # get padding and stride from conv_param
    # these apply to ALL boarders
    pad = conv_param.get('pad', 0)
    stride = conv_param.get('stride', 1)

    # get dimensions of input and filters
    N, C, H_img, W_img = x.shape
    F, _, H_filter, W_filter = w.shape

    # compute dimensions of output
    H_out = 1 + (H_img + 2 * pad - H_filter) // stride
    W_out = 1 + (W_img + 2 * pad - W_filter) // stride

    # step 1: pad the input
    x_padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode = 'constant') # shape (N, C, H_img + 2*pad, W_img + 2*pad)

    # step 2: initialize the output
    out = np.zeros((N, F, H_out, W_out)) # shape (N, F, H_out, W_out)

    # step 3: perform the convolution
    for n in range(N): # loop over each data sample in batch
        for f in range(F): # loop over each filter
            # NOTE: !!! we convolute C channels together
            for h in range(H_out): # loop over output height
                for w_ in range(W_out): # loop over output width (variable w is taken)
                    # compute the convolution for this position
                    h_start = h * stride
                    h_end = h_start + H_filter
                    w_start = w_ * stride
                    w_end = w_start + W_filter

                    # extract the region of interest from the padded input
                    x_region = x_padded[n, :, h_start:h_end, w_start:w_end] # shape (C, H_filter, W_filter)

                    # perform element-wise multiplication and sum to get the output value
                    out[n, f, h, w_] = np.sum(x_region * w[f]) + b[f]

    # NOTE: a more powerful approach
    # np.lib.stride_tricks.sliding_window_view(x, (<window shape>))[..., ::stride, ::stride]
    # would give us a view of the input with shape (N, H_out, W_out, C, H_filter, W_filter)
    # we can then reshape it to (N, H_out, W_out, -1) and perform matrix multiplication.
    # make it a (1, C*H_filter*W_filter) @ (C*H_filter*W_filter, F) to get (1, F) for each position, 
    # which we can reshape back to (N, F, H_out, W_out)

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, w, b, conv_param)
    return out, cache


def conv_backward_naive(dout, cache):
    """
    A naive implementation of the backward pass for a convolutional layer.

    Inputs:
    - dout: Upstream derivatives.
    - cache: A tuple of (x, w, b, conv_param) as in conv_forward_naive

    Returns a tuple of:
    - dx: Gradient with respect to x
    - dw: Gradient with respect to w
    - db: Gradient with respect to b
    """
    dx, dw, db = None, None, None
    ###########################################################################
    # TODO: Implement the convolutional backward pass.                        #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # unpack cache
    x, w, b, conv_param = cache

    # get padding and stride from conv_param
    pad = conv_param.get('pad', 0)
    stride = conv_param.get('stride', 1)

    # pad the input
    x_padded = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode = 'constant') # shape (N, C, H_img + 2*pad, W_img + 2*pad)

    # get dimensions of input and filters
    N, C, H_img, W_img = x.shape
    F, _, H_filter, W_filter = w.shape
    _, _, H_out, W_out = dout.shape

    # initialize gradients
    dx = np.zeros_like(x_padded) # shape (N, C, H_img + 2*pad, W_img + 2*pad)
    dw = np.zeros_like(w) # shape (F, C, H_filter, W_filter)
    db = np.zeros_like(b) # shape (F,)

    # compute gradients
    for n in range(N): # loop over each data sample in batch
        for f in range(F): # loop over each filter
            for h in range(H_out): # loop over output height
                for w_ in range(W_out): # loop over output width (variable w is taken)
                    # compute the convolution for this position
                    h_start = h * stride
                    h_end = h_start + H_filter
                    w_start = w_ * stride
                    w_end = w_start + W_filter

                    # extract the region of interest from the input
                    x_region = x_padded[n, :, h_start:h_end, w_start:w_end] # shape (C, H_filter, W_filter)

                    # compute gradients
                    dw[f] += dout[n, f, h, w_] * x_region # shape (C, H_filter, W_filter)
                    dx[n, :, h_start:h_end, w_start:w_end] += dout[n, f, h, w_] * w[f] # shape (C, H_filter, W_filter)
                    db[f] += dout[n, f, h, w_] # shape ()

    # Reshape dx to match the shape of the original input (remove padding)
    dx = dx[:, :, pad:H_img + pad, pad:W_img + pad] # shape (N, C, H_img, W_img)

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dw, db


def max_pool_forward_naive(x, pool_param):
    """
    A naive implementation of the forward pass for a max-pooling layer.

    Inputs:
    - x: Input data, of shape (N, C, H, W)
    - pool_param: dictionary with the following keys:
      - 'pool_height': The height of each pooling region
      - 'pool_width': The width of each pooling region
      - 'stride': The distance between adjacent pooling regions

    No padding is necessary here, eg you can assume:
      - (H - pool_height) % stride == 0
      - (W - pool_width) % stride == 0

    Returns a tuple of:
    - out: Output data, of shape (N, C, H', W') where H' and W' are given by
      H' = 1 + (H - pool_height) / stride
      W' = 1 + (W - pool_width) / stride
    - cache: (x, pool_param)
    """
    out = None
    ###########################################################################
    # TODO: Implement the max-pooling forward pass                            #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # get pooling parameters
    pool_height = pool_param.get('pool_height')
    pool_width = pool_param.get('pool_width')
    stride = pool_param.get('stride')

    # get dimensions of input
    N, C, H_img, W_img = x.shape

    # assert that input size is compatible with pooling parameters
    assert (H_img - pool_height) % stride == 0, 'Invalid pooling parameters: height does not fit'
    assert (W_img - pool_width) % stride == 0, 'Invalid pooling parameters: width does not fit'
    
    # compute dimensions of output
    H_out = 1 + (H_img - pool_height) // stride
    W_out = 1 + (W_img - pool_width) // stride

    # initialize output
    out = np.zeros((N, C, H_out, W_out)) # shape (N, C, H_out, W_out)

    # perform max pooling
    for n in range(N): # loop over each data sample in batch
        for c in range(C): # loop over each channel
            for h in range(H_out): # loop over output height
                for w_ in range(W_out): # loop over output width (variable w is taken)
                    # compute the pooling region for this position
                    h_start = h * stride
                    h_end = h_start + pool_height
                    w_start = w_ * stride
                    w_end = w_start + pool_width

                    # extract the region of interest from the input
                    x_region = x[n, c, h_start:h_end, w_start:w_end] # shape (pool_height, pool_width)

                    # perform max pooling to get the output value
                    out[n, c, h, w_] = np.max(x_region) # shape ()

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    cache = (x, pool_param)
    return out, cache


def max_pool_backward_naive(dout, cache):
    """
    A naive implementation of the backward pass for a max-pooling layer.

    Inputs:
    - dout: Upstream derivatives
    - cache: A tuple of (x, pool_param) as in the forward pass.

    Returns:
    - dx: Gradient with respect to x
    """
    dx = None
    ###########################################################################
    # TODO: Implement the max-pooling backward pass                           #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # unpack cache
    x, pool_param = cache

    # get pooling parameters
    pool_height = pool_param.get('pool_height')
    pool_width = pool_param.get('pool_width')
    stride = pool_param.get('stride')

    # get dimensions of input and dout
    N, C, H_img, W_img = x.shape
    _, _, H_out, W_out = dout.shape

    # initialize dx
    dx = np.zeros_like(x) # shape (N, C, H_img, W_img)

    # perform max pooling backward pass
    for n in range(N): # loop over each data sample in batch
        for c in range(C): # loop over each channel
            for h in range(H_out): # loop over output height
                for w_ in range(W_out): # loop over output width (variable w is taken)
                    # compute the pooling region for this position
                    h_start = h * stride
                    h_end = h_start + pool_height
                    w_start = w_ * stride
                    w_end = w_start + pool_width

                    # extract the region of interest from the input
                    x_region = x[n, c, h_start:h_end, w_start:w_end] # shape (pool_height, pool_width)

                    # find the index of the maximum value in the pooling region
                    max_index = np.unravel_index(np.argmax(x_region), x_region.shape) # shape (2,)

                    # propagate the gradient to the position of the maximum value
                    dx[n, c, h_start:h_end, w_start:w_end][max_index] += dout[n, c, h, w_] # shape ()

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx


def spatial_batchnorm_forward(x, gamma, beta, bn_param):
    """
    Computes the forward pass for spatial batch normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (C,)
    - beta: Shift parameter, of shape (C,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance. momentum=0 means that
        old information is discarded completely at every time step, while
        momentum=1 means that new information is never incorporated. The
        default of momentum=0.9 should work well in most situations.
      - running_mean: Array of shape (D,) giving running mean of features
      - running_var Array of shape (D,) giving running variance of features

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    out, cache = None, None

    ###########################################################################
    # TODO: Implement the forward pass for spatial batch normalization.       #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # We can treat the (N, H, W) dimensions as a single dimension 
    # when applying batch normalization
    # We want to swap C out

    # get shapes
    N, C, H, W = x.shape

    # reshape x to (N*H*W, C) and apply batch normalization
    # put C to the end so that gamma and beta can be correctly computed
    # consider the old case: D is the last dimension
    x_reshaped = x.transpose(0, 2, 3, 1).reshape(-1, C) # shape (N*H*W, C)

    # apply batch normalization
    out, cache = batchnorm_forward(x_reshaped, gamma, beta, bn_param) # shape (N*H*W, C)

    # reshape the output back to (N, C, H, W)
    out = out.reshape(N, H, W, C).transpose(0, 3, 1, 2)

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return out, cache


def spatial_batchnorm_backward(dout, cache):
    """
    Computes the backward pass for spatial batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (C,)
    - dbeta: Gradient with respect to shift parameter, of shape (C,)
    """
    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial batch normalization.      #
    #                                                                         #
    # HINT: You can implement spatial batch normalization by calling the      #
    # vanilla version of batch normalization you implemented above.           #
    # Your implementation should be very short; ours is less than five lines. #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # We can treat the (N, H, W) dimensions as a single dimension AGAIN
    # when applying batch normalization backward pass
    # We want to swap C out again

    # get shapes
    N, C, H, W = dout.shape

    # reshape dout to (N*H*W, C) and apply batch normalization backward pass
    dout_reshaped = dout.transpose(0, 2, 3, 1).reshape(-1, C) # shape (N*H*W, C)

    # apply batch normalization backward pass
    dx, dgamma, dbeta = batchnorm_backward(dout_reshaped, cache) # dx shape (N*H*W, C), dgamma shape (C,), dbeta shape (C,)

    # reshape dx back to (N, C, H, W)
    dx = dx.reshape(N, H, W, C).transpose(0, 3, 1, 2)

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################

    return dx, dgamma, dbeta


def spatial_groupnorm_forward(x, gamma, beta, G, gn_param):
    """
    Computes the forward pass for spatial group normalization.
    In contrast to layer normalization, group normalization splits each entry
    in the data into G contiguous pieces, which it then normalizes independently.
    Per feature shifting and scaling are then applied to the data, in a manner identical to that of batch normalization and layer normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (1, C, 1, 1)
    - beta: Shift parameter, of shape (1, C, 1, 1)
    - G: Integer mumber of groups to split into, should be a divisor of C
    - gn_param: Dictionary with the following keys:
      - eps: Constant for numeric stability

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    out, cache = None, None
    eps = gn_param.get("eps", 1e-5)
    ###########################################################################
    # TODO: Implement the forward pass for spatial group normalization.       #
    # This will be extremely similar to the layer norm implementation.        #
    # In particular, think about how you could transform the matrix so that   #
    # the bulk of the code is similar to both train-time batch normalization  #
    # and layer normalization!                                                #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # Forget about layer norm
    # Let's start from scratch

    # get shapes
    N, C, H, W = x.shape

    # assert that C is divisible by G
    assert C % G == 0, 'Invalid group number: C must be divisible by G'

    # calculate the number of channels per group
    C_per_group = C // G

    # Reshape x into groups: (N, G, C//G, H, W)
    x_grouped = x.reshape(N, G, C_per_group, H, W)

    # Compute mean and variance for each group (axes 2,3,4: C//G, H, W)
    sample_mean = np.mean(x_grouped, axis = (2, 3, 4), keepdims = True)
    sample_var = np.var(x_grouped, axis = (2, 3, 4), keepdims = True)

    # Normalize each group
    x_normalized = (x_grouped - sample_mean) / np.sqrt(sample_var + eps)

    # Reshape back to original dimensions (N, C, H, W)
    x_normalized = x_normalized.reshape(N, C, H, W)

    # Apply scale (gamma) and shift (beta)
    out = gamma * x_normalized + beta

    # save cache
    cache = (x, x_normalized, sample_mean, sample_var, gamma, beta, G, eps)
    
    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return out, cache


def spatial_groupnorm_backward(dout, cache):
    """
    Computes the backward pass for spatial group normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (1, C, 1, 1)
    - dbeta: Gradient with respect to shift parameter, of shape (1, C, 1, 1)
    """
    dx, dgamma, dbeta = None, None, None

    ###########################################################################
    # TODO: Implement the backward pass for spatial group normalization.      #
    # This will be extremely similar to the layer norm implementation.        #
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # unpack cache
    x, x_normalized, sample_mean, sample_var, gamma, beta, G, eps = cache

    # get shapes
    N, C, H, W = x.shape

    # calculate the number of channels per group
    C_per_group = C // G

    # Reshape x and x_normalized into groups: (N, G, C//G, H, W)
    x_grouped = x.reshape(N, G, C_per_group, H, W)
    x_normalized_grouped = x_normalized.reshape(N, G, C_per_group, H, W)
    dout_grouped = dout.reshape(N, G, C_per_group, H, W)

    # dbeta
    dbeta = np.sum(dout, axis = (0, 2, 3), keepdims = True) # shape (1, C, 1, 1)

    # dgamma
    dgamma = np.sum(dout * x_normalized, axis = (0, 2, 3), keepdims = True) # shape (1, C, 1, 1)

    # dx
    # d_normalized
    d_normalized = dout * gamma # shape (N, C, H, W)
    d_normalized_grouped = d_normalized.reshape(N, G, C_per_group, H, W) # shape (N, G, C//G, H, W)
    # d_sample_var
    d_sample_var = np.sum(d_normalized_grouped * (x_grouped - sample_mean) * (-0.5) * (sample_var + eps)**(-1.5), axis = (2, 3, 4), keepdims = True) # shape (N, G, 1, 1, 1)
    # d_sample_mean
    d_sample_mean = np.sum(d_normalized_grouped * (-1) * (sample_var + eps)**(-0.5), axis = (2, 3, 4), keepdims = True) + d_sample_var * np.sum(-2 * (x_grouped - sample_mean), axis = (2, 3, 4), keepdims = True) / (C_per_group * H * W) # shape (N, G, 1, 1, 1)
    # dx
    dx_grouped = d_normalized_grouped * (sample_var + eps)**(-0.5) + d_sample_var * 2 * (x_grouped - sample_mean) / (C_per_group * H * W) + d_sample_mean / (C_per_group * H * W) # shape (N, G, C//G, H, W)
    dx = dx_grouped.reshape(N, C, H, W) # shape (N, C, H, W)

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return dx, dgamma, dbeta


def svm_loss(x, y):
    """
    Computes the loss and gradient using for multiclass SVM classification.

    Inputs:
    - x: Input data, of shape (N, C) where x[i, j] is the score for the jth
      class for the ith input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and
      0 <= y[i] < C

    Returns a tuple of:
    - loss: Scalar giving the loss
    - dx: Gradient of the loss with respect to x
    """
    loss, dx = None, None

    ###########################################################################
    # TODO: Copy over your solution from A1.
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # NOTE: we use delta = 1
    delta = 1.0

    # Get the number of training examples and number of classes
    N, C = x.shape

    # Get the scores of the correct classes for each training example
    correct_class_scores = x[np.arange(N), y]

    # Compute the margins for all classes in one vector operation
    margins = np.maximum(0, x - correct_class_scores[:, np.newaxis] + delta)
    margins[np.arange(N), y] = 0  # Do not consider correct class in loss

    # Average the loss over the batch
    loss = np.sum(margins) / N

    # Compute the gradient on scores
    num_pos = np.sum(margins > 0, axis = 1) # Count how many positive margins
    dx = np.zeros_like(x)
    dx[margins > 0] = 1  # For positive margins
    dx[np.arange(N), y] -= num_pos  # For correct classes

    # Average the gradient over the batch
    dx /= N

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return loss, dx


def softmax_loss(x, y):
    """
    Computes the loss and gradient for softmax classification.

    Inputs:
    - x: Input data, of shape (N, C) where x[i, j] is the score for the jth
      class for the ith input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and
      0 <= y[i] < C

    Returns a tuple of:
    - loss: Scalar giving the loss
    - dx: Gradient of the loss with respect to x
    """
    loss, dx = None, None

    ###########################################################################
    # TODO: Copy over your solution from A1.
    ###########################################################################
    # *****START OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****

    # Get the number of training examples and number of classes
    N, C = x.shape

    # Shift the logits to avoid numerical instability
    shifted_logits = x - np.max(x, axis=1, keepdims = True)

    # Compute softmax probabilities
    exp_logits = np.exp(shifted_logits)  # shape (N, C)
    probs = exp_logits / np.sum(exp_logits, axis = 1, keepdims = True)  # shape (N, C)

    # Compute the loss: average cross-entropy loss
    correct_logprobs = -np.log(probs[np.arange(N), y])  # shape (N,)
    loss = np.sum(correct_logprobs) / N

    # Compute the gradient on scores
    dx = probs.copy()  # shape (N, C)
    dx[np.arange(N), y] -= 1  # For correct classes
    dx /= N  # Average over the batch

    # *****END OF YOUR CODE (DO NOT DELETE/MODIFY THIS LINE)*****
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return loss, dx


# added for CS433
# logistic loss -> actually sigmoid loss
def sigmoid_loss(x, y):
    """
    Computes the loss and gradient for sigmoid classification.

    Inputs:
    - x: Input data, of shape (N, 1) where x[i] is the score for the ith input.
    - y: Vector of labels, of shape (N,) where y[i] is the label for x[i] and
      0 <= y[i] < 2

    Returns a tuple of:
    - loss: Scalar giving the loss
    - logits: The logits after applying the sigmoid function
    - dx: Gradient of the loss with respect to x
    """

    # for clarity, define a lambda function for the sigmoid function
    sigmoid: Callable[[np.ndarray], np.ndarray] = \
        lambda z: np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))
    # define a lambda function for the loss function (negative log-likelihood)
    log_loss: Callable[[np.ndarray, np.ndarray], float] = \
        lambda y, y_pred: float(
            -1/y.shape[0] * 
            (y.T.dot(np.log(y_pred)) + (1 - y).T.dot(np.log(1 - y_pred)))
            )
    # define a lambda function for the gradient of the loss function
    log_grad: Callable[[np.ndarray, np.ndarray], np.ndarray] = \
        lambda y, y_pred: (y_pred - y) / y.shape[0]

    # compute the predicted probabilities
    y_pred = sigmoid(x)
    # compute the loss
    loss = log_loss(y, y_pred)
    # compute the gradient
    dx = log_grad(y, y_pred)

    # return the loss, logits and gradient
    return (loss, y_pred, dx)

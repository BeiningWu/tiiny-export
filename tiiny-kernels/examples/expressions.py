"""Small standalone examples for multi-input, multi-output, nonlinear and TE lowering."""

import tiiny_kernels as tk
import tiiny_kernels.language as tl


@tk.kernel
def affine_relu(x, y, z):
    return tl.relu((x + y) * 0.5 - z)


@tk.kernel
def paired(x, y, z, w):
    s = x + y
    return s, s * z - w


@tk.kernel
def silu(x):
    return tl.silu(x)


@tk.kernel
def sigmoid(x):
    return tl.sigmoid(x)


@tk.kernel
def tanh(x):
    return tl.tanh(x)


@tk.kernel
def gelu(x):
    return tl.gelu(x)


@tk.kernel
def exp(x):
    return tl.exp(x)


@tk.kernel
def gelu_product(x, y):
    return tl.gelu(x + y) * x


@tk.kernel
def inv(x):
    return tl.rsqrt(tl.abs(x) + 1.0)


@tk.kernel
def projection(x, weight):
    return tl.linear(x, weight)


@tk.kernel
def residual_norm(x, y, weight):
    return tl.residual_rms_norm(x, y, weight, eps=1e-6)


@tk.kernel
def centered(x):
    return x - tl.mean(x)


@tk.kernel
def row_sum(x):
    return tl.sum(x)


@tk.kernel
def row_max(x):
    return tl.max(x)


@tk.kernel
def row_dot(x, y):
    return tl.dot(x, y)


@tk.kernel
def scaled_sum(x):
    return 0.5 * tl.sum(x)


@tk.kernel
def l2_norm(x):
    return x * tl.rsqrt(tl.dot(x, x) + 1e-6)


@tk.kernel
def softmax(x):
    return tl.softmax(x)


@tk.kernel
def norm(x, weight):
    return tl.rms_norm(x, weight)


@tk.kernel
def tiny_epsilon(x, weight):
    return tl.rms_norm(x, weight, eps=1e-12)


@tk.kernel
def layer_norm(x, weight, bias):
    return tl.layer_norm(x, weight, bias)

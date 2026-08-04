# Reasoning Behind the Dense Layer Backward Pass

## Introduction

The purpose of the backward pass is to compute how the loss changes with
respect to the trainable parameters of the layer, as well as how the
loss changes with respect to the layer's input.

For a Dense layer, the forward computation is

``` text
y = Wx + b
```

where

-   **x** is the input vector,
-   **W** is the weight matrix,
-   **b** is the bias vector,
-   **y** is the output vector.

During backpropagation, the next layer provides the gradient

``` text
∂L/∂y
```

which represents how the loss changes with respect to this layer's
output.

The objective of the Dense layer is to compute the following three
gradients:

1.  **∂L/∂W**
2.  **∂L/∂b**
3.  **∂L/∂x**

------------------------------------------------------------------------

## Assumed Dimensions

Assume

-   **n** is the number of neurons (outputs),
-   **m** is the number of input features.

Then

``` text
W ∈ ℝ^(n×m)
x ∈ ℝ^m
b ∈ ℝ^n
y ∈ ℝ^n
```

------------------------------------------------------------------------

## Gradient with Respect to the Weights

The first objective is to determine how each weight contributes to the
loss.

Using the chain rule,

``` text
∂L/∂W = (∂L/∂y)(∂y/∂W)
```

Each neuron computes

``` text
y_i = Σ(w_ij x_j) + b_i
```

Taking the partial derivative with respect to a weight gives

``` text
∂y_i/∂w_ij = x_j
```

Therefore, every neuron receives the same input vector when computing
its weight gradients.

If

``` text
∂L/∂y = [g₁, g₂, ..., gₙ]ᵀ
```

then

``` text
∂L/∂W =
[
 g₁xᵀ
 g₂xᵀ
 ...
 gₙxᵀ
]
```

which is precisely the **outer product**

``` text
∂L/∂W = (∂L/∂y) ⊗ x
```

and corresponds to the implementation

``` python
np.outer(dL_dy, last_input)
```

------------------------------------------------------------------------

## Gradient with Respect to the Biases

Again applying the chain rule,

``` text
∂L/∂b = (∂L/∂y)(∂y/∂b)
```

Since

``` text
y_i = ... + b_i
```

it follows that

``` text
∂y_i/∂b_i = 1
```

Therefore,

``` text
∂L/∂b = ∂L/∂y
```

meaning the bias gradient is simply the incoming gradient.

------------------------------------------------------------------------

## Gradient with Respect to the Input

The final objective is to determine how the input to the layer
contributed to the loss.

Applying the chain rule,

``` text
∂L/∂x = (∂L/∂y)(∂y/∂x)
```

The Jacobian of

``` text
y = Wx + b
```

with respect to the input is the weight matrix **W**.

Expanding one component,

``` text
∂L/∂x_j = Σ (∂L/∂y_i) w_ij
```

Writing this compactly in matrix form gives

``` text
∂L/∂x = Wᵀ (∂L/∂y)
```

which is implemented as

``` python
weights.T @ dL_dy
```

------------------------------------------------------------------------

## Summary

The backward pass of a Dense layer computes three gradients:

| Gradient | Meaning | Implementation |
|----------|---------|----------------|
| `dL/dW` | Gradient of the loss with respect to the weights | `np.outer(dL_dy, last_input)` |
| `dL/dB` | Gradient of the loss with respect to the biases | `dL_dB = dL_dy` |
| `dL/dX` | Gradient propagated to the previous layer | `weights.T @ dL_dy` |
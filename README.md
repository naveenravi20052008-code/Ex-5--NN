H3>ENTER YOUR NAME:Naveen R </H3>
<H3>ENTER YOUR REGISTER NO:212225040276</H3>
<H3>EX. NO.5</H3>
<H3>DATE:2/12/2026</H3>
<H1 ALIGN =CENTER>Implementation of XOR  using RBF</H1>
<H3>Aim:</H3>
To implement a XOR gate classification using Radial Basis Function  Neural Network.

<H3>Theory:</H3>
<P>Exclusive or is a logical operation that outputs true when the inputs differ.For the XOR gate, the TRUTH table will be as follows XOR truth table </P>

<P>XOR is a classification problem, as it renders binary distinct outputs. If we plot the INPUTS vs OUTPUTS for the XOR gate, as shown in figure below </P>




<P>The graph plots the two inputs corresponding to their output. Visualizing this plot, we can see that it is impossible to separate the different outputs (1 and 0) using a linear equation.
A Radial Basis Function Network (RBFN) is a particular type of neural network. The RBFN approach is more intuitive than MLP. An RBFN performs classification by measuring the input’s similarity to examples from the training set. Each RBFN neuron stores a “prototype”, which is just one of the examples from the training set. When we want to classify a new input, each neuron computes the Euclidean distance between the input and its prototype. Thus, if the input more closely resembles the class A prototypes than the class B prototypes, it is classified as class A ,else class B.
A Neural network with input layer, one hidden layer with Radial Basis function and a single node output layer (as shown in figure below) will be able to classify the binary data according to XOR output.
</P>





<H3>ALGORITHM:</H3>
Step 1: Initialize the input  vector for you bit binary data<Br>
Step 2: Initialize the centers for two hidden neurons in hidden layer<Br>
Step 3: Define the non- linear function for the hidden neurons using Gaussian RBF<br>
Step 4: Initialize the weights for the hidden neuron <br>
Step 5 : Determine the output  function as 
                 Y=W1*φ1 +W1 *φ2 <br>
Step 6: Test the network for accuracy<br>
Step 7: Plot the Input space and Hidden space of RBF NN for XOR classification.

<H3>PROGRAM:</H3>

import numpy as np
import matplotlib.pyplot as plt

# XOR truth table
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([0, 1, 1, 0], dtype=float)

# RBF centers: the two XOR inputs whose output is 1
centers = np.array([
    [0, 1],
    [1, 0]
], dtype=float)

gamma = 1.0


def gaussian_rbf(x, center, gamma=1.0):
    """Compute a Gaussian RBF activation."""
    return np.exp(-gamma * np.sum((x - center) ** 2))


def transform_inputs(X, centers, gamma=1.0):
    """Transform each input into its RBF activations."""
    return np.array([
        [gaussian_rbf(x, center, gamma) for center in centers]
        for x in X
    ])


def fit_rbf_output(X, y, centers, gamma=1.0):
    """Fit output weights and bias using least squares."""
    features = transform_inputs(X, centers, gamma)
    design = np.column_stack([features, np.ones(len(X))])
    weights, *_ = np.linalg.lstsq(design, y, rcond=None)
    return weights, features


def predict(X, centers, weights, gamma=1.0):
    """Predict binary XOR outputs."""
    X = np.atleast_2d(X)
    features = transform_inputs(X, centers, gamma)
    design = np.column_stack([features, np.ones(len(features))])
    scores = design @ weights
    return np.rint(scores).astype(int)


# Train and evaluate
weights, features = fit_rbf_output(X, y, centers, gamma)
predictions = predict(X, centers, weights, gamma)

print("Weights [w1, w2, bias]:", weights)
print("Input | Expected | Predicted")
for x, expected, predicted in zip(X.astype(int), y.astype(int), predictions):
    print(f"{x.tolist()} | {expected} | {predicted}")

accuracy = np.mean(predictions == y)
print(f"Training accuracy: {accuracy:.0%}")


# Plot original and transformed input spaces
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
colors = np.where(y == 1, "blue", "red")

# Original XOR input space
axes[0].scatter(X[:, 0], X[:, 1], c=colors, s=75)
for i, label in enumerate(y.astype(int)):
    axes[0].annotate(str(label), (X[i, 0] + 0.025, X[i, 1] + 0.025))

axes[0].set(
    xlabel="X1",
    ylabel="X2",
    title="XOR: linearly inseparable",
    xlim=(-0.1, 1.1),
    ylim=(-0.1, 1.1)
)
axes[0].grid(alpha=0.25)

# RBF transformed feature space
axes[1].scatter(features[:, 0], features[:, 1], c=colors, s=75)
for i, label in enumerate(y.astype(int)):
    axes[1].annotate(
        str(label),
        (features[i, 0] + 0.015, features[i, 1] + 0.015)
    )

# Fitted decision boundary: output score = 0.5
w1, w2, bias = weights
if abs(w2) > 1e-12:
    xline = np.linspace(0, 1.1, 200)
    yline = (0.5 - bias - w1 * xline) / w2
    axes[1].plot(
        xline,
        yline,
        "k--",
        label="Decision boundary (score = 0.5)"
    )

axes[1].set(
    xlabel=f"RBF feature 1 (center {centers[0].astype(int).tolist()})",
    ylabel=f"RBF feature 2 (center {centers[1].astype(int).tolist()})",
    title="RBF transformed space",
    xlim=(-0.05, 1.1),
    ylim=(-0.05, 1.1)
)
axes[1].legend()
axes[1].grid(alpha=0.25)

plt.tight_layout()
plt.show()


<H3>OUTPUT:</H3>

<img width="1437" height="745" alt="image" src="https://github.com/user-attachments/assets/70e292f1-21ba-4fa6-9310-ac3151846737" />


<H3>Result:</H3>
Thus , a Radial Basis Function Neural Network is implemented to classify XOR data.









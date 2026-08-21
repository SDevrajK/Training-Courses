# Ridge Regression: Mathematical Prerequisites

> **Audience:** Researchers with bachelor's-level mathematics. You have seen this material before — this is a refresher, not a first introduction.
> **Goal:** By the end of this document you should be comfortable with every piece of notation and algebra that appears in the theory files (01–07).
> **How to use:** Work through the sections in order. Do the pencil-and-paper exercises. Each section ends with a direct connection to ridge regression.

---

## Table of Contents

1. Vectors and Matrices
2. The Matrix Inverse
3. Systems of Linear Equations
4. Vector Calculus / Matrix Gradients
5. Eigenvalues and Eigenvectors
6. The Gram Matrix $X^T X$
7. Singular Value Decomposition (SVD)
8. Condition Number
9. The Normal Equations

---

## 1. Vectors and Matrices

### 1.1 Notation and Definitions

A **vector** is an ordered list of numbers. We write vectors as bold lowercase letters or as column arrays:

$$
\mathbf{v} = \begin{pmatrix} v_1 \\ v_2 \\ \vdots \\ v_n \end{pmatrix} \in \mathbb{R}^n
$$

A **matrix** is a rectangular array of numbers arranged in rows and columns:

$$
A = \begin{pmatrix}
a_{11} & a_{12} & \dots & a_{1p} \\
a_{21} & a_{22} & \dots & a_{2p} \\
\vdots & \vdots & \ddots & \vdots \\
a_{n1} & a_{n2} & \dots & a_{np}
\end{pmatrix} \in \mathbb{R}^{n \times p}
$$

We say $A$ has dimensions $n \times p$ ($n$ rows, $p$ columns). The entry in row $i$, column $j$ is $A_{ij}$ or $a_{ij}$.

In regression, our **design matrix** $X$ is $n \times p$ where $n$ is the number of observations and $p$ is the number of predictors. Our **response vector** $y$ is $n \times 1$.

### 1.2 The Dot (Inner) Product

Given two vectors $\mathbf{u}, \mathbf{v} \in \mathbb{R}^n$, their **dot product** (also called **inner product**) is:

$$
\mathbf{u} \cdot \mathbf{v} = \sum_{i=1}^n u_i v_i = \mathbf{u}^T \mathbf{v}
$$

The dot product measures how aligned two vectors are. If $\mathbf{u}^T \mathbf{v} = 0$, the vectors are **orthogonal** (perpendicular).

**Example**:

$$
\mathbf{u} = \begin{pmatrix} 2 \\ -1 \\ 3 \end{pmatrix}, \quad
\mathbf{v} = \begin{pmatrix} 1 \\ 0 \\ -1 \end{pmatrix}, \quad
\mathbf{u}^T \mathbf{v} = 2(1) + (-1)(0) + 3(-1) = 2 - 3 = -1
$$

In regression, the dot product $\mathbf{x}_i^T \beta$ gives the predicted value for observation $i$, where $\mathbf{x}_i^T$ is the $i$-th row of $X$.

### 1.3 Matrix Multiplication

Matrix multiplication is **row-times-column**. If $A \in \mathbb{R}^{n \times k}$ and $B \in \mathbb{R}^{k \times m}$, then $C = AB \in \mathbb{R}^{n \times m}$ where:

$$
C_{ij} = \sum_{\ell=1}^k A_{i\ell} \, B_{\ell j}
$$

The inner dimensions must match: $(n \times k)(k \times m) \to (n \times m)$.

**Example**:

$$
A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix},\quad
B = \begin{pmatrix} 5 & 6 \\ 7 & 8 \end{pmatrix}
$$

$$
AB = \begin{pmatrix}
1\cdot5 + 2\cdot7 & 1\cdot6 + 2\cdot8 \\
3\cdot5 + 4\cdot7 & 3\cdot6 + 4\cdot8
\end{pmatrix}
= \begin{pmatrix}
5 + 14 & 6 + 16 \\
15 + 28 & 18 + 32
\end{pmatrix}
= \begin{pmatrix}
19 & 22 \\
43 & 50
\end{pmatrix}
$$

**Key rule**: matrix multiplication is **not commutative** — $AB \neq BA$ in general. It is **associative**: $(AB)C = A(BC)$.

In regression, the product $X\beta$ multiplies an $n \times p$ matrix by a $p \times 1$ vector, producing an $n \times 1$ vector of predictions:

$$
X\beta = \begin{pmatrix} \mathbf{x}_1^T \beta \\ \mathbf{x}_2^T \beta \\ \vdots \\ \mathbf{x}_n^T \beta \end{pmatrix}
$$

### 1.4 The Transpose

The **transpose** of a matrix $A$ (denoted $A^T$) swaps rows and columns: $(A^T)_{ij} = A_{ji}$.

Properties:
- $(A^T)^T = A$
- $(AB)^T = B^T A^T$ (note the reversal)
- $(A + B)^T = A^T + B^T$
- $(A^{-1})^T = (A^T)^{-1}$ when $A$ is invertible

**Example**:

$$
A = \begin{pmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \end{pmatrix}_{3 \times 2}, \quad
A^T = \begin{pmatrix} 1 & 3 & 5 \\ 2 & 4 & 6 \end{pmatrix}_{2 \times 3}
$$

In regression, $X^T$ appears everywhere — it's the workhorse that lets us multiply in the "other direction."

### 1.5 Connection to Ridge Regression

Every operation in ridge regression is built from these primitives. The ridge loss $\|y - X\beta\|^2 + \alpha\|\beta\|^2$ involves matrix-vector multiplication ($X\beta$), dot products ($\| \cdot \|^2$), and transposes. Getting comfortable with these building blocks will make everything that follows mechanical.

---

## 2. The Matrix Inverse

### 2.1 Definition

For a **square** matrix $A \in \mathbb{R}^{p \times p}$, its **inverse** $A^{-1}$ is the unique matrix satisfying:

$$
A A^{-1} = A^{-1} A = I
$$

where $I$ is the $p \times p$ identity matrix (ones on the diagonal, zeros elsewhere).

The inverse is the matrix analogue of division: if $A\mathbf{x} = \mathbf{b}$, then $\mathbf{x} = A^{-1}\mathbf{b}$ (provided $A^{-1}$ exists).

### 2.2 When Does an Inverse Exist?

A square matrix $A$ is **invertible** (also called **non-singular**) if and only if:
- $\det(A) \neq 0$
- The columns (equivalently rows) are linearly independent
- It has full rank: $\text{rank}(A) = p$
- All eigenvalues are non-zero
- The nullspace is $\{0\}$ (only the zero vector maps to zero)

If any of these fail, $A$ is **singular** and cannot be inverted.

### 2.3 The $2 \times 2$ Case

For a $2 \times 2$ matrix, the inverse has a simple closed form:

$$
A = \begin{pmatrix} a & b \\ c & d \end{pmatrix}, \quad
A^{-1} = \frac{1}{ad - bc} \begin{pmatrix} d & -b \\ -c & a \end{pmatrix}
$$

The quantity $ad - bc$ is the **determinant** $\det(A)$.

**Example**:

$$
A = \begin{pmatrix} 4 & 3 \\ 2 & 1 \end{pmatrix}, \quad
\det(A) = 4(1) - 3(2) = 4 - 6 = -2
$$

$$
A^{-1} = \frac{1}{-2} \begin{pmatrix} 1 & -3 \\ -2 & 4 \end{pmatrix}
= \begin{pmatrix} -0.5 & 1.5 \\ 1 & -2 \end{pmatrix}
$$

Verify:

$$
A A^{-1} = \begin{pmatrix} 4 & 3 \\ 2 & 1 \end{pmatrix}
\begin{pmatrix} -0.5 & 1.5 \\ 1 & -2 \end{pmatrix}
= \begin{pmatrix} -2 + 3 & 6 - 6 \\ -1 + 1 & 3 - 2 \end{pmatrix}
= \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}
$$

### 2.4 Why the Inverse Matters

Given $A\mathbf{x} = \mathbf{b}$, multiplying both sides by $A^{-1}$ gives $\mathbf{x} = A^{-1}\mathbf{b}$. This is how we solve linear systems — and solving $X\beta = y$ (or the normal equations) is the central computational problem of regression.

### 2.5 Connection to Ridge Regression

When $X^T X$ is nearly singular (predictors are highly correlated), its inverse explodes — tiny changes in $y$ produce huge changes in $\hat{\beta}_{OLS} = (X^T X)^{-1} X^T y$. Ridge regression replaces $X^T X$ with $X^T X + \alpha I$, which is always invertible because the added $\alpha I$ pushes eigenvalues away from zero.

---

## 3. Systems of Linear Equations

### 3.1 Writing $X\beta = y$

A system of linear equations can be written compactly as a single matrix equation:

$$
X\beta = y
$$

where $X \in \mathbb{R}^{n \times p}$, $\beta \in \mathbb{R}^p$, and $y \in \mathbb{R}^n$.

Expanded, this is:

$$
\begin{pmatrix}
x_{11} & x_{12} & \dots & x_{1p} \\
x_{21} & x_{22} & \dots & x_{2p} \\
\vdots & \vdots & \ddots & \vdots \\
x_{n1} & x_{n2} & \dots & x_{np}
\end{pmatrix}
\begin{pmatrix} \beta_1 \\ \beta_2 \\ \vdots \\ \beta_p \end{pmatrix}
= \begin{pmatrix} y_1 \\ y_2 \\ \vdots \\ y_n \end{pmatrix}
$$

which represents $n$ equations:

$$
\sum_{j=1}^p x_{ij}\beta_j = y_i, \quad i = 1, \dots, n
$$

### 3.2 Square Systems: $\beta = X^{-1}y$

When $n = p$ (same number of equations as unknowns) and $X$ is invertible, the solution is unique:

$$
\beta = X^{-1} y
$$

**Example**:

$$
\begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}
\begin{pmatrix} \beta_1 \\ \beta_2 \end{pmatrix}
= \begin{pmatrix} 5 \\ 10 \end{pmatrix}
$$

$$
\begin{pmatrix} \beta_1 \\ \beta_2 \end{pmatrix}
= \frac{1}{5} \begin{pmatrix} 3 & -1 \\ -1 & 2 \end{pmatrix}
\begin{pmatrix} 5 \\ 10 \end{pmatrix}
= \frac{1}{5} \begin{pmatrix} 15 - 10 \\ -5 + 20 \end{pmatrix}
= \begin{pmatrix} 1 \\ 3 \end{pmatrix}
$$

### 3.3 The Overdetermined Case $(X^T X)^{-1}X^T y$

In regression we almost always have $n > p$ (more observations than predictors). The system $X\beta = y$ has no exact solution — there are more equations than unknowns.

We instead find the $\beta$ that makes $X\beta$ as **close as possible** to $y$. The solution minimizes $\|y - X\beta\|^2$ and is given by:

$$
\hat{\beta} = (X^T X)^{-1} X^T y
$$

This is the **ordinary least squares (OLS)** solution, which we derive in Section 9.

**Example**:

$$
X = \begin{pmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{pmatrix},\quad
y = \begin{pmatrix} 1 \\ 2 \\ 4 \end{pmatrix}
$$

Step 1: Compute $X^T X$:

$$
X^T X = \begin{pmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \end{pmatrix}
\begin{pmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{pmatrix}
= \begin{pmatrix} 3 & 3 \\ 3 & 5 \end{pmatrix}
$$

Step 2: Compute $(X^T X)^{-1}$:

$$
\det = 3(5) - 3(3) = 6,\quad
(X^T X)^{-1} = \frac{1}{6} \begin{pmatrix} 5 & -3 \\ -3 & 3 \end{pmatrix}
$$

Step 3: Compute $X^T y$:

$$
X^T y = \begin{pmatrix} 1 & 1 & 1 \\ 0 & 1 & 2 \end{pmatrix}
\begin{pmatrix} 1 \\ 2 \\ 4 \end{pmatrix}
= \begin{pmatrix} 7 \\ 10 \end{pmatrix}
$$

Step 4: Multiply:

$$
\hat{\beta} = \frac{1}{6} \begin{pmatrix} 5 & -3 \\ -3 & 3 \end{pmatrix}
\begin{pmatrix} 7 \\ 10 \end{pmatrix}
= \frac{1}{6} \begin{pmatrix} 35 - 30 \\ -21 + 30 \end{pmatrix}
= \begin{pmatrix} 5/6 \\ 3/2 \end{pmatrix}
= \begin{pmatrix} 0.8333 \\ 1.5 \end{pmatrix}
$$

So the fitted line is $y = 0.8333 + 1.5x$.

### 3.4 Connection to Ridge Regression

When $X^T X$ is nearly singular, $(X^T X)^{-1}$ is numerically unstable. Ridge replaces the normal equations with $(X^T X + \alpha I)\beta = X^T y$, whose solution $\hat{\beta}_\text{ridge} = (X^T X + \alpha I)^{-1} X^T y$ is always well-defined.

---

## 4. Vector Calculus / Matrix Gradients

### 4.1 Why Vector Derivatives?

The loss function $L(\beta) = \|y - X\beta\|^2$ takes a vector $\beta \in \mathbb{R}^p$ and outputs a scalar. To minimize it, we need to differentiate with respect to the **entire vector** $\beta$ at once. The result is a **gradient vector**:

$$
\frac{\partial L}{\partial \beta} = \begin{pmatrix}
\partial L / \partial \beta_1 \\
\partial L / \partial \beta_2 \\
\vdots \\
\partial L / \partial \beta_p
\end{pmatrix}
$$

### 4.2 Derivative of a Linear Form: $\beta^T a$

Let $a \in \mathbb{R}^p$ be a constant vector. Then $\beta^T a = \sum_{i=1}^p \beta_i a_i$ is a linear function of $\beta$.

$$
\frac{\partial}{\partial \beta} (\beta^T a) = a
$$

**Why**: $\frac{\partial}{\partial \beta_i} (\sum_j \beta_j a_j) = a_i$, so the vector of partial derivatives is just $a$.

In regression, $\beta^T X^T y$ is a linear form in $\beta$ (with $a = X^T y$), so:

$$
\frac{\partial}{\partial \beta} (\beta^T X^T y) = X^T y
$$

### 4.3 Derivative of a Quadratic Form: $\beta^T A \beta$

Let $A \in \mathbb{R}^{p \times p}$ be a **symmetric** constant matrix. Then $\beta^T A \beta = \sum_i \sum_j \beta_i A_{ij} \beta_j$ is a quadratic function of $\beta$.

$$
\frac{\partial}{\partial \beta} (\beta^T A \beta) = 2 A \beta
$$

**Why (sketch)**: Expanding $\beta^T A \beta = \sum_i \sum_j A_{ij} \beta_i \beta_j$. For a given $k$, $\frac{\partial}{\partial \beta_k} \beta^T A \beta = \sum_j A_{kj} \beta_j + \sum_i A_{ik} \beta_i = 2 \sum_j A_{kj} \beta_j$ when $A$ is symmetric, since $A_{kj} = A_{jk}$. The $k$-th entry of $2A\beta$ is exactly $2 \sum_j A_{kj} \beta_j$.

In regression, $X^T X$ is symmetric, so:

$$
\frac{\partial}{\partial \beta} (\beta^T X^T X \beta) = 2 X^T X \beta
$$

### 4.4 The Key Identity: Gradient of $\|y - X\beta\|^2$

Expand the squared norm:

$$
\|y - X\beta\|^2 = (y - X\beta)^T (y - X\beta)
= y^T y - 2\beta^T X^T y + \beta^T X^T X \beta
$$

Now take the gradient term by term:

1. $\frac{\partial}{\partial \beta} (y^T y) = 0$ (constant)
2. $\frac{\partial}{\partial \beta} (-2\beta^T X^T y) = -2 X^T y$ (linear form)
3. $\frac{\partial}{\partial \beta} (\beta^T X^T X \beta) = 2 X^T X \beta$ (quadratic form with symmetric $A = X^T X$)

Putting it together:

$$
\frac{\partial}{\partial \beta} \|y - X\beta\|^2 = -2 X^T y + 2 X^T X \beta = -2 X^T (y - X\beta)
$$

This is the single most important calculus identity in all of linear regression.

**Check with a small example**:

Let $X = \begin{pmatrix} 1 \\ 2 \end{pmatrix}$ (so $n=2, p=1$), $y = \begin{pmatrix} 3 \\ 5 \end{pmatrix}$, $\beta$ is a scalar.

$$
\|y - X\beta\|^2 = (3 - \beta)^2 + (5 - 2\beta)^2
$$

$$
\frac{d}{d\beta} \left[ (3 - \beta)^2 + (5 - 2\beta)^2 \right] = -2(3 - \beta) - 4(5 - 2\beta) = -6 + 2\beta - 20 + 8\beta = 10\beta - 26
$$

Using the matrix identity: $-2X^T(y - X\beta) = -2\begin{pmatrix} 1 & 2 \end{pmatrix} \left( \begin{pmatrix} 3 \\ 5 \end{pmatrix} - \begin{pmatrix} \beta \\ 2\beta \end{pmatrix} \right) = -2( (3-\beta) + 2(5-2\beta) ) = -2(3 - \beta + 10 - 4\beta) = -2(13 - 5\beta) = 10\beta - 26$ ✓

Note that we are **only verifying the derivative formula** here. Setting $10\beta - 26 = 0$ gives $\beta = 2.6$, which happens to be the OLS solution for this tiny dataset — but the general formula $\beta = (X^T X)^{-1} X^T y$ and its full justification require the matrix tools introduced in Sections 6–9.

### 4.5 Connection to Ridge Regression

The ridge loss adds a quadratic penalty:

$$
L_\text{ridge}(\beta) = \|y - X\beta\|^2 + \alpha \|\beta\|^2
$$

Its gradient is:

$$
\frac{\partial L_\text{ridge}}{\partial \beta} = -2X^T(y - X\beta) + 2\alpha \beta
$$

Setting this to zero gives the ridge solution — but we need Section 9 for the full derivation.

---

## 5. Eigenvalues and Eigenvectors

### 5.1 Intuition

An **eigenvector** $v$ of a matrix $A$ is a special direction: when $A$ acts on $v$, it only **stretches or shrinks** $v$ without rotating it. The amount of stretching is the **eigenvalue** $\lambda$.

Think of a rubber sheet: if you grab it and pull along one direction (eigenvector direction), points along that direction move by a fixed multiplier (eigenvalue).

### 5.2 Formal Definition

For a square matrix $A \in \mathbb{R}^{p \times p}$, a scalar $\lambda$ and non-zero vector $v$ satisfying:

$$
A v = \lambda v
$$

are called an **eigenvalue** and **eigenvector** pair. $v$ is always defined up to scale — if $v$ is an eigenvector, so is $c v$ for any scalar $c \neq 0$.

To find eigenvalues, solve the **characteristic equation**:

$$
\det(A - \lambda I) = 0
$$

This is a degree-$p$ polynomial in $\lambda$, so a $p \times p$ matrix has $p$ eigenvalues (counting multiplicities, possibly complex).

**Example**: $A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$

$$
\det(A - \lambda I) = \det \begin{pmatrix} 2-\lambda & 1 \\ 1 & 2-\lambda \end{pmatrix}
= (2-\lambda)^2 - 1 = \lambda^2 - 4\lambda + 3 = (\lambda - 3)(\lambda - 1)
$$

So $\lambda_1 = 3$, $\lambda_2 = 1$.

For $\lambda_1 = 3$:

$$
(A - 3I)v = \begin{pmatrix} -1 & 1 \\ 1 & -1 \end{pmatrix} v = 0 \implies v_1 = \begin{pmatrix} 1 \\ 1 \end{pmatrix}
$$

For $\lambda_2 = 1$:

$$
(A - I)v = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix} v = 0 \implies v_2 = \begin{pmatrix} 1 \\ -1 \end{pmatrix}
$$

### 5.3 Spectral Decomposition

If $A$ is **symmetric** ($A^T = A$), its eigenvectors are orthogonal and can be chosen to be orthonormal (unit length and mutually perpendicular). This lets us write:

$$
A = U \Lambda U^T
$$

where:
- $\Lambda = \text{diag}(\lambda_1, \dots, \lambda_p)$ is a diagonal matrix of eigenvalues
- $U$ is an **orthogonal matrix** ($U^T U = U U^T = I$) whose columns are the eigenvectors

This is the **spectral decomposition** (or eigendecomposition).

For our example:

$$
U = \frac{1}{\sqrt{2}} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix},\quad
\Lambda = \begin{pmatrix} 3 & 0 \\ 0 & 1 \end{pmatrix}
$$

Verify: $U \Lambda U^T = \frac{1}{2} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix} \begin{pmatrix} 3 & 0 \\ 0 & 1 \end{pmatrix} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix} = \frac{1}{2} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix} \begin{pmatrix} 3 & 3 \\ 1 & -1 \end{pmatrix} = \frac{1}{2} \begin{pmatrix} 4 & 2 \\ 2 & 4 \end{pmatrix} = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$ ✓

### 5.4 Why Eigenvalues Determine Matrix Properties

- **Determinant**: $\det(A) = \prod_{i=1}^p \lambda_i$
- **Trace**: $\text{tr}(A) = \sum_{i=1}^p \lambda_i$
- **Invertibility**: $A$ is invertible $\iff$ all $\lambda_i \neq 0$
- **Positive definiteness**: $A$ is positive definite $\iff$ all $\lambda_i > 0$

### 5.5 Connection to Ridge Regression

The matrix $X^T X$ is symmetric, so it has a spectral decomposition $X^T X = U \Lambda U^T$. Its inverse is $(X^T X)^{-1} = U \Lambda^{-1} U^T$. If any eigenvalue $\lambda_i$ is near zero, $\lambda_i^{-1}$ is huge, causing instability. Ridge adds $\alpha I$ to get $X^T X + \alpha I = U(\Lambda + \alpha I)U^T$, so every eigenvalue becomes $\lambda_i + \alpha \geq \alpha > 0$ — no more zero eigenvalues.

---

## 6. The Gram Matrix $X^T X$

### 6.1 Definition and Symmetry

The **Gram matrix** (also called the **cross-product matrix**) is:

$$
G = X^T X \in \mathbb{R}^{p \times p}
$$

where $X$ is the $n \times p$ design matrix. Entry $(j, k)$ is:

$$
G_{jk} = \sum_{i=1}^n X_{ij} X_{ik}
$$

If the columns are centered (mean zero), $G_{jk} / (n-1)$ is the sample covariance between predictors $j$ and $k$.

$G$ is always symmetric:

$$
G^T = (X^T X)^T = X^T (X^T)^T = X^T X = G
$$

### 6.2 Positive (Semi-)Definiteness

A symmetric matrix $G$ is **positive semi-definite (PSD)** if for any vector $v \in \mathbb{R}^p$:

$$
v^T G v \geq 0
$$

If $v^T G v > 0$ for all $v \neq 0$, $G$ is **positive definite**.

The Gram matrix is always PSD because:

$$
v^T (X^T X) v = (X v)^T (X v) = \|X v\|^2 \geq 0
$$

The squared norm $\|X v\|^2$ is zero exactly when $X v = 0$, which happens when $v$ is in the nullspace of $X$. If the columns of $X$ are linearly independent, the nullspace is $\{0\}$ and $G$ is positive definite.

**Example**: $X = \begin{pmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{pmatrix}$

$$
X^T X = \begin{pmatrix} 3 & 3 \\ 3 & 5 \end{pmatrix}
$$

Check positive definiteness: for any $v = (a, b)^T$,

$$
v^T (X^T X) v = 3a^2 + 6ab + 5b^2 = 3(a+b)^2 + 2b^2 \geq 0
$$

and equals 0 only when $a=b=0$.

### 6.3 Eigenvalues of $X^T X$

Because $X^T X$ is symmetric and PSD, all its eigenvalues are **real and non-negative**. This is a crucial property — it guarantees that we can take square roots, define norms, and (in ridge regression) stabilize the inverse.

### 6.4 Connection to Variance

Under the standard linear model assumptions ($y = X\beta + \varepsilon$, $\text{Var}(\varepsilon) = \sigma^2 I$), the covariance matrix of the OLS estimator is:

$$
\text{Var}(\hat{\beta}_{OLS}) = \sigma^2 (X^T X)^{-1}
$$

The variance of $\hat{\beta}_j$ is proportional to the $j$-th diagonal entry of $(X^T X)^{-1}$. When predictors are correlated (making $X^T X$ nearly singular), these diagonal entries become large — the estimates become unstable.

### 6.5 Connection to Ridge Regression

Ridge replaces $X^T X$ with $X^T X + \alpha I$. The covariance becomes:

$$
\text{Var}(\hat{\beta}_\text{ridge}) = \sigma^2 (X^T X + \alpha I)^{-1} (X^T X) (X^T X + \alpha I)^{-1}
$$

The penalty $\alpha$ shrinks all eigenvalues of $X^T X$ upward by $\alpha$, reducing variance at the cost of introducing some bias.

---

## 7. Singular Value Decomposition (SVD)

### 7.1 Intuition

The SVD is the **most general** matrix factorization: it works for any matrix (not just square, not just symmetric). It says:

*Any matrix $X$ can be decomposed as a rotation, a scaling, and another rotation.*

This is like saying any linear transformation can be described by: rotate the input space, stretch/compress along the coordinate axes, then rotate the output space.

### 7.2 Definition

For $X \in \mathbb{R}^{n \times p}$ (assume $n \geq p$), the SVD is:

$$
X = U D V^T
$$

where:
- $U \in \mathbb{R}^{n \times p}$ has **orthonormal columns**: $U^T U = I_p$ (the left singular vectors)
- $D \in \mathbb{R}^{p \times p}$ is **diagonal** with entries $\sigma_1 \geq \sigma_2 \geq \dots \geq \sigma_p \geq 0$ (the **singular values**)
- $V \in \mathbb{R}^{p \times p}$ is **orthogonal**: $V^T V = V V^T = I_p$ (the right singular vectors)

If $n < p$, the "thin" SVD is $X = U D V^T$ with $U \in \mathbb{R}^{n \times n}$, $D \in \mathbb{R}^{n \times n}$, $V \in \mathbb{R}^{p \times n}$.

**Example**: $X = \begin{pmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 0 \end{pmatrix}_{3 \times 2}$

First compute $X^T X = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$. Its eigenvalues are $\lambda_1 = 3$, $\lambda_2 = 1$.

The singular values of $X$ are $\sigma_1 = \sqrt{3}$, $\sigma_2 = 1$.

The right singular vectors $V$ are the eigenvectors of $X^T X$:

$$
V = \frac{1}{\sqrt{2}} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}, \quad
D = \begin{pmatrix} \sqrt{3} & 0 \\ 0 & 1 \end{pmatrix}
$$

The left singular vectors are $U = X V D^{-1}$:

$$
U = \begin{pmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 0 \end{pmatrix}
\frac{1}{\sqrt{2}} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}
\begin{pmatrix} 1/\sqrt{3} & 0 \\ 0 & 1 \end{pmatrix}
= \begin{pmatrix}
\frac{2}{\sqrt{6}} & 0 \\
\frac{1}{\sqrt{6}} & -\frac{1}{\sqrt{2}} \\
\frac{1}{\sqrt{6}} & \frac{1}{\sqrt{2}}
\end{pmatrix}
$$

Verify: $U^T U = I_2$ (columns are orthonormal).

Full reconstruction:

$$
X = U D V^T = \begin{pmatrix}
\frac{2}{\sqrt{6}} & 0 \\
\frac{1}{\sqrt{6}} & -\frac{1}{\sqrt{2}} \\
\frac{1}{\sqrt{6}} & \frac{1}{\sqrt{2}}
\end{pmatrix}
\begin{pmatrix} \sqrt{3} & 0 \\ 0 & 1 \end{pmatrix}
\frac{1}{\sqrt{2}} \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}
= \begin{pmatrix} 1 & 1 \\ 0 & 1 \\ 1 & 0 \end{pmatrix} \quad \checkmark
$$

### 7.3 Relationship Between SVD and $X^T X$

This is one of the most important connections in linear algebra:

$$
X^T X = (U D V^T)^T (U D V^T) = V D U^T U D V^T = V D^2 V^T
$$

Since $U^T U = I$, we get $X^T X = V D^2 V^T$.

This is exactly the **spectral decomposition** of $X^T X$:
- The eigenvectors of $X^T X$ are the columns of $V$ (right singular vectors)
- The eigenvalues of $X^T X$ are the **squared singular values**: $\lambda_i = \sigma_i^2$

Similarly, $X X^T = U D^2 U^T$, so the left singular vectors are the eigenvectors of $X X^T$.

### 7.4 SVD of a Tall/Thin Matrix

When $n > p$ (more rows than columns — the typical regression setting), $X$ is "tall and thin." The SVD gives us a geometric interpretation:

- The $p$ columns of $U$ form an orthonormal basis for the **column space** of $X$
- The columns of $V$ form an orthonormal basis for the **row space** of $X$
- The singular values tell us how much $X$ stretches space in each direction

### 7.5 Connection to Ridge Regression

Using the SVD, we can express the OLS solution as:

$$
\hat{\beta}_{OLS} = V D^{-1} U^T y = \sum_{i=1}^p \frac{u_i^T y}{\sigma_i} v_i
$$

where $u_i$ and $v_i$ are the columns of $U$ and $V$.

The ridge solution becomes:

$$
\hat{\beta}_\text{ridge} = \sum_{i=1}^p \frac{\sigma_i}{\sigma_i^2 + \alpha} (u_i^T y) \, v_i
$$

Compare: OLS divides by $\sigma_i$; ridge divides by $\sigma_i + \alpha / \sigma_i$. For small $\sigma_i$, OLS amplifies noise (division by near-zero), while ridge attenuates it by adding $\alpha$ in the denominator.

---

## 8. Condition Number

### 8.1 Definition

The **condition number** of a matrix $A$ measures how sensitive its inverse is to small perturbations. For a symmetric positive definite matrix (like $X^T X$), it is:

$$
\kappa(A) = \frac{\lambda_{\max}(A)}{\lambda_{\min}(A)}
$$

More generally (for any matrix, using SVD):

$$
\kappa(X) = \frac{\sigma_{\max}(X)}{\sigma_{\min}(X)}
$$

A condition number of 1 means the matrix is perfectly well-conditioned (all directions stretched equally). Large values signal trouble.

### 8.2 Ill-Conditioning

A problem is **ill-conditioned** when small changes in the input produce large changes in the output. For linear systems $A\beta = b$:

$$
\frac{\|\Delta \beta\|}{\|\beta\|} \leq \kappa(A) \frac{\|\Delta b\|}{\|b\|}
$$

The condition number is an **amplification factor** — if $\kappa = 10^6$, a tiny measurement error in $b$ can be magnified a million-fold in the solution $\beta$.

**Example**: A nearly singular matrix:

Consider two nearly collinear predictors:

$$
X^T X = \begin{pmatrix} 1 & 0.999 \\ 0.999 & 1 \end{pmatrix}
$$

Eigenvalues:
$$
\lambda_1 = 1 + 0.999 = 1.999,\quad
\lambda_2 = 1 - 0.999 = 0.001
$$

Condition number:
$$
\kappa = \frac{1.999}{0.001} \approx 2000
$$

The inverse is:

$$
(X^T X)^{-1} = \frac{1}{\det} \begin{pmatrix} 1 & -0.999 \\ -0.999 & 1 \end{pmatrix}
= \frac{1}{0.001999} \begin{pmatrix} 1 & -0.999 \\ -0.999 & 1 \end{pmatrix}
\approx \begin{pmatrix} 500 & -500 \\ -500 & 500 \end{pmatrix}
$$

Tiny changes in $y$ (which affect $X^T y$) get multiplied by entries of order 500 — the estimates are highly unstable.

### 8.3 Small Eigenvalues and Instability

From the spectral decomposition:

$$
(X^T X)^{-1} = U \Lambda^{-1} U^T = \sum_{i=1}^p \frac{1}{\lambda_i} u_i u_i^T
$$

When $\lambda_{\min}$ is near zero, $1/\lambda_{\min}$ dominates the sum. The inverse is **dominated** by the direction of weakest information (the eigenvector corresponding to the smallest eigenvalue). Any noise in that direction is massively amplified.

### 8.4 Connection to Ridge Regression

Ridge replaces $\lambda_i$ with $\lambda_i + \alpha$. The condition number of $X^T X + \alpha I$ is:

$$
\kappa_\text{ridge} = \frac{\lambda_{\max} + \alpha}{\lambda_{\min} + \alpha}
$$

For $\alpha > 0$, this is always smaller than $\kappa$ of $X^T X$. If $\lambda_{\min} \approx 0$, $\kappa_\text{ridge} \approx (\lambda_{\max} + \alpha)/\alpha$, which can be made arbitrarily close to 1 by choosing $\alpha$ large enough.

This is the core numerical benefit of ridge regression: **it fixes the ill-conditioning of $X^T X$**.

---

## 9. The Normal Equations

### 9.1 Setting Up the Optimization

We want the $\beta$ that minimizes the residual sum of squares:

$$
\hat{\beta}_{OLS} = \arg\min_\beta \; \|y - X\beta\|^2
$$

where $X \in \mathbb{R}^{n \times p}$ (with $n > p$) and $y \in \mathbb{R}^n$.

Write the loss function:

$$
L(\beta) = \|y - X\beta\|^2 = (y - X\beta)^T (y - X\beta)
$$

Expand:

$$
L(\beta) = y^T y - 2\beta^T X^T y + \beta^T X^T X \beta
$$

### 9.2 Taking the Gradient

Using the identities from Section 4:

$$
\frac{\partial L}{\partial \beta} = -2 X^T y + 2 X^T X \beta
$$

We can also write this as:

$$
\frac{\partial L}{\partial \beta} = -2 X^T (y - X\beta)
$$

### 9.3 Setting to Zero and Solving

Set the gradient to zero:

$$
-2 X^T y + 2 X^T X \beta = 0
$$

Divide by 2:

$$
-X^T y + X^T X \beta = 0
$$

Rearrange:

$$
X^T X \beta = X^T y
$$

These are the **normal equations**.

### 9.4 The OLS Solution

If $X^T X$ is invertible (which requires $X$ to have full column rank $p$), multiply both sides by $(X^T X)^{-1}$:

$$
\hat{\beta}_{OLS} = (X^T X)^{-1} X^T y
$$

**Geometric interpretation**: $X \hat{\beta}_{OLS}$ is the **orthogonal projection** of $y$ onto the column space of $X$. The residual vector $y - X\hat{\beta}_{OLS}$ is orthogonal to every column of $X$:

$$
X^T (y - X \hat{\beta}_{OLS}) = 0
$$

This orthogonality condition is exactly the normal equations.

**Derivation summary**:

| Step | Expression |
|------|-----------|
| Loss | $L(\beta) = y^T y - 2\beta^T X^T y + \beta^T X^T X \beta$ |
| Gradient | $\frac{\partial L}{\partial \beta} = -2X^T y + 2X^T X \beta$ |
| Set to zero | $X^T X \beta = X^T y$ |
| Solve | $\hat{\beta}_{OLS} = (X^T X)^{-1} X^T y$ |

### 9.5 Connection to Ridge Regression

Ridge modifies the loss function by adding an $\ell_2$ penalty:

$$
L_\text{ridge}(\beta) = \|y - X\beta\|^2 + \alpha \|\beta\|^2
$$

Expanding and taking the gradient:

$$
L_\text{ridge}(\beta) = y^T y - 2\beta^T X^T y + \beta^T X^T X \beta + \alpha \beta^T \beta
$$

$$
\frac{\partial L_\text{ridge}}{\partial \beta} = -2X^T y + 2X^T X \beta + 2\alpha \beta = -2X^T y + 2(X^T X + \alpha I)\beta
$$

Setting to zero:

$$
(X^T X + \alpha I) \beta = X^T y
$$

$$
\hat{\beta}_\text{ridge} = (X^T X + \alpha I)^{-1} X^T y
$$

Compare the two:

| Method | Normal equations | Solution |
|--------|-----------------|----------|
| OLS | $X^T X \beta = X^T y$ | $\hat{\beta} = (X^T X)^{-1} X^T y$ |
| Ridge | $(X^T X + \alpha I) \beta = X^T y$ | $\hat{\beta} = (X^T X + \alpha I)^{-1} X^T y$ |

The only difference is the $\alpha I$ term added to $X^T X$ before inversion. This single modification:
- Guarantees invertibility (even if $X^T X$ is singular)
- Reduces the condition number (stabilizes the solution)
- Shrinks coefficients toward zero (introduces bias, reduces variance)

---

## Summary and What's Next

You now have the mathematical foundation needed for the theory documents. Here is how the pieces fit together:

| Concept | Role in Ridge Regression |
|---------|------------------------|
| Matrix multiplication | $X\beta$ computes predictions; $X^T X$ builds the Gram matrix |
| Matrix inverse | $(X^T X + \alpha I)^{-1}$ is the core computation |
| Linear systems | The normal equations $(X^T X + \alpha I)\beta = X^T y$ |
| Vector calculus | The gradient $ -2X^T(y - X\beta) + 2\alpha\beta$ guides optimization |
| Eigenvalues / SVD | Ridge stabilizes small eigenvalues by adding $\alpha$ |
| Gram matrix $X^T X$ | Its eigenvalues = squared singular values of $X$ |
| Condition number | Ridge reduces $\kappa$ from $\lambda_{\max} / \lambda_{\min}$ to $(\lambda_{\max} + \alpha) / (\lambda_{\min} + \alpha)$ |
| Normal equations | Ridge = normal equations with $X^T X + \alpha I$ instead of $X^T X$ |

**Next**: Open `01_THEORY.md` for the full derivation of ridge regression, bias-variance tradeoff, and the geometry of regularization.

> **Exercise**: Work through the pencil-and-paper exercises scattered above. Then take a small dataset (e.g., the `mtcars` dataset in R or the `diabetes` dataset in Python), compute $X^T X$ and its condition number, add a small $\alpha$, and observe how the inverse stabilizes.

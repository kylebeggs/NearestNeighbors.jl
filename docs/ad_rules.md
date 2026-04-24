# Reverse-Mode AD Rules for NearestNeighbors.jl

This document derives the reverse-mode automatic differentiation (AD) rules
implemented in the [Mooncake.jl](https://github.com/compintell/Mooncake.jl)
extension (`ext/NearestNeighborsMooncakeExt.jl`).

## Notation

| Symbol | Meaning |
|--------|---------|
| $x_i \in \mathbb{R}^N$ | The $i$-th data point (an $N$-dimensional vector) |
| $q_i$ | The $i$-th query point |
| $d(a,b) = \lVert a - b \rVert_2$ | Euclidean distance |
| $\bar{v}$ | Adjoint (cotangent) of variable $v$, i.e. $\partial \mathcal{L}/\partial v$ for some downstream scalar loss $\mathcal{L}$ |
| $\mathrel{+}=$ | Accumulate into (since a variable may appear in multiple terms) |

In reverse-mode AD the **pullback** of a function $y = f(x)$ receives the
adjoint $\bar{y}$ and returns $\bar{x}$.

---

## Core Result: Gradient of Euclidean Distance

Everything rests on one identity. Given two points $a, b \in \mathbb{R}^N$:

$$
d(a, b) = \lVert a - b \rVert_2 = \sqrt{\sum_{m=1}^{N}(a^{(m)} - b^{(m)})^2}
$$

Differentiating component-wise:

$$
\frac{\partial\, d}{\partial\, a^{(m)}}
= \frac{a^{(m)} - b^{(m)}}{\lVert a - b \rVert_2}
= \frac{a^{(m)} - b^{(m)}}{d(a,b)}
$$

$$
\frac{\partial\, d}{\partial\, b^{(m)}}
= -\frac{a^{(m)} - b^{(m)}}{d(a,b)}
$$

In vector form:

$$
\boxed{
\nabla_a\, d = \frac{a - b}{d(a,b)}, \qquad
\nabla_b\, d = -\frac{a - b}{d(a,b)}
}
$$

Given an upstream adjoint $\bar{d}$, the pullback contributions are:

$$
\bar{a} \mathrel{+}= \bar{d}\;\frac{a - b}{d(a,b)}, \qquad
\bar{b} \mathrel{+}= -\bar{d}\;\frac{a - b}{d(a,b)}
$$

> **Note on $d = 0$:** When $a = b$ the gradient is undefined (division by
> zero). The implementation guards against this with `d == 0 && continue`,
> skipping pairs at zero distance. This is mathematically justified because the
> distance function is not differentiable at the origin, and physically
> reasonable because coincident points contribute no directional information.

---

## Rule 1: KDTree Constructor

**Signature:** `KDTree(data, Euclidean())`

### Forward pass

The constructor copies the data points into an internal array and (typically)
**reorders** them for cache-efficient spatial queries. It stores a permutation
vector `tree.indices` such that:

$$
\texttt{tree.data}[i] = \texttt{data}[\texttt{indices}[i]]
$$

### Pullback

The tree itself is an intermediate value — downstream operations (knn, allknn)
accumulate gradients into `tree.data` in **tree-internal order**. The
constructor's pullback maps these back to **original data order**:

$$
\overline{\texttt{data}}[\texttt{indices}[i]] \mathrel{+}= \overline{\texttt{tree.data}}[i]
\qquad \forall\; i
$$

No calculus here — just an inverse permutation scatter.

If the tree was not reordered (`tree.reordered == false`), the identity
permutation applies and the copy is direct:

$$
\overline{\texttt{data}}[i] \mathrel{+}= \overline{\texttt{tree.data}}[i]
$$

---

## Rule 2: allknn

**Signature:** `allknn(tree, k) -> (idxs, dists)`

Each point $x_i$ in the tree finds its $k$ nearest neighbors among the
*other* points in the same dataset. The outputs are:

- `idxs[i][l]` — the original index $j$ of the $l$-th neighbor of point $i$
- `dists[i][l]` — the distance $d_{i,l} = \lVert x_i - x_j \rVert_2$

### Forward pass

Run the standard all-knn search and cache the results.

### Pullback

Downstream code provides adjoints $\bar{d}_{i,l}$ for each distance. Indices
are discrete (no gradient). For each pair $(i, j_l)$:

$$
\bar{x}_i \mathrel{+}= \bar{d}_{i,l}\;\frac{x_i - x_{j_l}}{d_{i,l}}, \qquad
\bar{x}_{j_l} \mathrel{+}= -\bar{d}_{i,l}\;\frac{x_i - x_{j_l}}{d_{i,l}}
$$

Since `tree.data` is in reordered layout, the implementation uses an inverse
permutation to translate original indices to tree positions:

$$
\texttt{pos}(i) =
\begin{cases}
\texttt{inv\_perm}[i] & \text{if reordered} \\
i & \text{otherwise}
\end{cases}
$$

and accumulates into `tree_data_tangents[pos(i)]` and
`tree_data_tangents[pos(j)]`.

### Code-to-math mapping

| Code | Math |
|------|------|
| `diff = Tuple(pt_i - pt_j)` | $x_i - x_j$ |
| `scale = T(ddist / d)` | $\bar{d}_{i,l}\, /\, d_{i,l}$ |
| `_add_scaled_sv_tangent(..., scale, diff)` | $\bar{x} \mathrel{+}= \text{scale} \cdot \text{diff}$ |
| `_add_scaled_sv_tangent(..., neg_scale, diff)` | $\bar{x} \mathrel{+}= (-\text{scale}) \cdot \text{diff}$ |

---

## Rule 3: knn (batch)

**Signature:** `knn(tree, points, k) -> (idxs, dists)`

A set of query points $\{q_i\}$ searches against the tree's data points
$\{x_j\}$. Unlike allknn, the query set and data set are separate, so
gradients flow to **both**.

### Forward pass

Run the standard batch knn search and cache the results.

### Pullback

For each query point $q_i$ and its $l$-th neighbor $x_j$ at distance
$d_{i,l} = \lVert q_i - x_j \rVert_2$:

$$
\bar{q}_i \mathrel{+}= \bar{d}_{i,l}\;\frac{q_i - x_j}{d_{i,l}}
$$

$$
\bar{x}_j \mathrel{+}= -\bar{d}_{i,l}\;\frac{q_i - x_j}{d_{i,l}}
$$

The query-point gradient accumulates into `points_fdata[i]`, while the
tree-data gradient accumulates into `tree_data_tangents[pos(j)]` using the
same inverse permutation as Rule 2.

### Why four return values?

The pullback returns `(NoRData(), zero_rdata(tree), NoRData(), NoRData())`
— one per argument of the rrule (`f`, `tree`, `points`, `k`). The function
itself and the integer `k` have no meaningful gradient. The tree and query
points receive their gradients through the fdata (forward-data) tangent
accumulators rather than rdata, which is why the rdata slots are
`zero_rdata`/`NoRData`.

---

## Summary

All three rules rest on one derivative — the gradient of Euclidean distance —
applied once per neighbor pair. The rest is index bookkeeping to handle the
KDTree's internal reordering. The pattern in each pullback is:

1. For each (point, neighbor) pair with upstream adjoint $\bar{d}$ and
   distance $d$:
   - Compute the direction: $\Delta = x_{\text{point}} - x_{\text{neighbor}}$
   - Compute the scale: $s = \bar{d}\, /\, d$
   - Accumulate: $+s\,\Delta$ to the point, $-s\,\Delta$ to the neighbor
2. Map tree-internal indices back to original ordering.

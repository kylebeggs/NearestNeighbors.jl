# Differentiating through KNN with Mooncake.jl

using Pkg
Pkg.activate(@__DIR__)

using NearestNeighbors
using DifferentiationInterface
using Mooncake
using StaticArrays

##

function loss(points::Vector{SVector{2,Float64}})
    tree = KDTree(points)
    _, dists = allknn(tree, 3)
    return -sum(sum, dists)
end

backend = AutoMooncake(; config=nothing)

# Mooncake returns Tangent types; unwrap to plain SVectors
to_svec(g) = [SVector{2,Float64}(t.fields.data...) for t in g]

N = 25
points = [SVector{2,Float64}(rand(), rand()) for _ in 1:N]

# ── AD gradient ─────────────────────────────────────────────────────
ad_grad = to_svec(gradient(loss, backend, points))

# ── finite-difference sanity check ──────────────────────────────────
function fd_gradient(f, pts, i, dim; ε=1e-7)
    p = copy(pts)
    v = collect(pts[i]); v[dim] += ε; p[i] = SVector{2,Float64}(v...)
    fp = f(p)
    v = collect(pts[i]); v[dim] -= ε; p[i] = SVector{2,Float64}(v...)
    fm = f(p)
    return (fp - fm) / (2ε)
end

println("AD vs finite-difference check:")
for d in 1:2
    ad = map(i -> ad_grad[i][d], 1:N)
    fd = map(i -> fd_gradient(loss, points, i, d), 1:N)
    display(hcat(ad, fd, abs.(ad .- fd)))
end

## ── benchmark: custom rules vs Mooncake tracing through KDTree ─────
#
# The extension auto-loads, so to compare we temporarily delete the
# ext file, run a fresh Julia process without it, then restore it.
# Run `examples/bench_no_rules.jl` in a separate process for the
# "without rules" timing; this script measures "with rules".

# warmup
gradient(loss, backend, points)

@b gradient(loss, backend, points)
@btime gradient($loss, $backend, $points)

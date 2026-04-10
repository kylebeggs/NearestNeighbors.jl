module TestMooncakeExt

using NearestNeighbors
using Mooncake
using Mooncake: zero_fcodual, primal, tangent, build_rrule
using StaticArrays
using StableRNGs
using Test

const rng = StableRNG(42)

function fd_gradient(f, points::Vector{SVector{N,T}}, idx, dim; eps_val=1e-6) where {N,T}
    sv_p = collect(points[idx]); sv_p[dim] += eps_val
    sv_m = collect(points[idx]); sv_m[dim] -= eps_val
    p_plus = copy(points); p_plus[idx] = SVector{N,T}(sv_p...)
    p_minus = copy(points); p_minus[idx] = SVector{N,T}(sv_m...)
    return (f(p_plus) - f(p_minus)) / (2 * eps_val)
end

function ad_gradient(f, points::Vector{SVector{N,T}}) where {N,T}
    rule = build_rrule(f, points)
    f_cd = zero_fcodual(f)
    pts_cd = zero_fcodual(points)
    _, pb = rule(f_cd, pts_cd)
    pb(1.0)
    return tangent(pts_cd)
end

function max_rel_error(f, points::Vector{SVector{N,T}}) where {N,T}
    fdata = ad_gradient(f, points)
    max_err = 0.0
    for i in eachindex(points), d in 1:N
        fd = fd_gradient(f, points, i, d)
        ad = fdata[i].fields.data[d]
        rel_err = abs(ad - fd) / max(abs(fd), 1e-10)
        max_err = max(max_err, rel_err)
    end
    return max_err
end

function allknn_sum(pts)
    tree = KDTree(pts)
    _, d = allknn(tree, 3)
    return sum(sum, d)
end

function allknn_sum_sq_3d(pts)
    tree = KDTree(pts)
    _, d = allknn(tree, 4)
    return sum(x -> sum(x .^ 2), d)
end

function allknn_k1(pts)
    tree = KDTree(pts)
    _, d = allknn(tree, 1)
    return sum(sum, d)
end

function allknn_kmax(pts)
    tree = KDTree(pts)
    _, d = allknn(tree, length(pts) - 1)
    return sum(sum, d)
end

function dual_path_pipeline(pts)
    tree = KDTree(pts)
    idxs, dists = allknn(tree, 3)
    loss = 0.0
    for i in eachindex(pts)
        loss += sum(dists[i])
        for l in 1:3
            loss += sum(pts[idxs[i][l]])
        end
    end
    return loss
end

@testset "Mooncake Extension" begin
    @testset "allknn — 2D" begin
        pts = [SVector{2,Float64}(randn(rng, 2)) for _ in 1:20]
        @test max_rel_error(allknn_sum, pts) < 1e-4
    end

    @testset "allknn — 3D" begin
        pts = [SVector{3,Float64}(randn(rng, 3)) for _ in 1:25]
        @test max_rel_error(allknn_sum_sq_3d, pts) < 1e-4
    end

    @testset "allknn — k=1" begin
        pts = [SVector{2,Float64}(randn(rng, 2)) for _ in 1:10]
        @test max_rel_error(allknn_k1, pts) < 1e-4
    end

    @testset "allknn — k=n-1" begin
        pts = [SVector{2,Float64}(randn(rng, 2)) for _ in 1:8]
        @test max_rel_error(allknn_kmax, pts) < 1e-4
    end

    @testset "knn — query point gradients" begin
        tree_pts = [SVector{2,Float64}(randn(rng, 2)) for _ in 1:15]
        query_pts = [SVector{2,Float64}(randn(rng, 2)) for _ in 1:8]

        f_q(qp) = begin
            tree = KDTree(tree_pts)
            _, dists = knn(tree, qp, 3)
            sum(sum, dists)
        end
        @test max_rel_error(f_q, query_pts) < 1e-4
    end

    @testset "knn — tree point gradients" begin
        tree_pts = [SVector{2,Float64}(randn(rng, 2)) for _ in 1:15]
        query_pts = [SVector{2,Float64}(randn(rng, 2)) for _ in 1:8]

        f_t(tp) = begin
            tree = KDTree(tp)
            _, dists = knn(tree, query_pts, 3)
            sum(sum, dists)
        end
        @test max_rel_error(f_t, tree_pts) < 1e-4
    end

    @testset "dual gradient path — dists + points[idxs]" begin
        pts = [SVector{2,Float64}(randn(rng, 2)) for _ in 1:15]
        @test max_rel_error(dual_path_pipeline, pts) < 1e-4
    end

    @testset "coincident points — d=0 edge case" begin
        pts = [SVector{2,Float64}(1.0, 2.0),
               SVector{2,Float64}(1.0, 2.0),
               SVector{2,Float64}(3.0, 4.0)]

        fdata = ad_gradient(allknn_k1, pts)
        for i in 1:3
            @test all(isfinite, fdata[i].fields.data)
        end
    end
end

end # module

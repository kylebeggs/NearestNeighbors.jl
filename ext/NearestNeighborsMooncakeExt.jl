module NearestNeighborsMooncakeExt

using NearestNeighbors
using Mooncake
using Mooncake: @is_primitive, MinimalCtx, CoDual, primal, tangent,
    zero_fcodual, zero_tangent, zero_rdata, NoRData, NoFData, NoTangent,
    fdata, increment!!, Tangent, FData, NoPullback

using Distances: Euclidean
using StaticArrays: SVector

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Build the inverse permutation: inv_perm[original_idx] = tree_position
function _inverse_perm(indices::Vector{Int}, n::Int)
    inv = Vector{Int}(undef, n)
    for i in eachindex(indices)
        inv[indices[i]] = i
    end
    return inv
end

# Add a scaled direction to an SVector tangent (returns new tangent)
@inline function _add_scaled_sv_tangent(t::Tangent, scale::T, diff::NTuple{N,T}) where {N,T}
    old = t.fields.data
    Tangent((data=ntuple(i -> old[i] + scale * diff[i], Val(N)),))
end

# ---------------------------------------------------------------------------
# Rule 1: KDTree constructor
# ---------------------------------------------------------------------------

@is_primitive MinimalCtx Tuple{Type{KDTree}, AbstractVector{<:AbstractVector}, Euclidean}

function Mooncake.rrule!!(
    ::CoDual{Type{KDTree}},
    data_cd::CoDual{D},
    metric_cd::CoDual{Euclidean},
) where {D<:AbstractVector}
    data = primal(data_cd)
    metric = primal(metric_cd)
    data_fdata = tangent(data_cd)

    tree = KDTree(data, metric)
    tree_fdata = fdata(zero_tangent(tree))

    function kdtree_pb(rdata_tree)
        # tree_fdata.data is FData's NamedTuple; .data is KDTree's :data field tangent
        tree_data_tangents = tree_fdata.data.data
        if tree.reordered
            for i in eachindex(tree.indices)
                orig_idx = tree.indices[i]
                data_fdata[orig_idx] = increment!!(data_fdata[orig_idx], tree_data_tangents[i])
            end
        else
            for i in eachindex(tree_data_tangents)
                data_fdata[i] = increment!!(data_fdata[i], tree_data_tangents[i])
            end
        end
        return NoRData(), NoRData(), NoRData()
    end

    return CoDual(tree, tree_fdata), kdtree_pb
end

# ---------------------------------------------------------------------------
# Rule 2: allknn
# ---------------------------------------------------------------------------

@is_primitive MinimalCtx Tuple{typeof(allknn), KDTree, Int}

function Mooncake.rrule!!(
    ::CoDual{typeof(allknn)},
    tree_cd::CoDual{<:KDTree{V}},
    k_cd::CoDual{Int},
) where {V}
    tree = primal(tree_cd)
    tree_fdata = tangent(tree_cd)
    k = primal(k_cd)

    idxs, dists = allknn(tree, k)

    T = eltype(eltype(V))
    n = length(dists)

    idxs_fdata = [fill(NoTangent(), k) for _ in 1:n]
    dists_fdata = [zeros(T, k) for _ in 1:n]
    output_fdata = (idxs_fdata, dists_fdata)

    inv_perm = tree.reordered ? _inverse_perm(tree.indices, n) : nothing

    function allknn_pb(::NoRData)
        tree_data_tangents = tree_fdata.data.data

        for i in 1:n
            # tree position for point i
            pos_i = inv_perm === nothing ? i : inv_perm[i]

            for l in 1:k
                ddist = dists_fdata[i][l]
                iszero(ddist) && continue

                j = idxs[i][l]
                d = dists[i][l]
                iszero(d) && continue

                pos_j = isnothing(inv_perm) ? j : inv_perm[j]

                pt_i = tree.data[pos_i]
                pt_j = tree.data[pos_j]
                diff = Tuple(pt_i - pt_j)

                scale = T(ddist / d)

                tree_data_tangents[pos_i] = _add_scaled_sv_tangent(
                    tree_data_tangents[pos_i], scale, diff,
                )
                neg_scale = -scale
                tree_data_tangents[pos_j] = _add_scaled_sv_tangent(
                    tree_data_tangents[pos_j], neg_scale, diff,
                )
            end
        end

        return NoRData(), zero_rdata(tree), NoRData()
    end

    return CoDual((idxs, dists), output_fdata), allknn_pb
end

# ---------------------------------------------------------------------------
# Rule 3: knn (batch — vector of query points)
# ---------------------------------------------------------------------------

@is_primitive MinimalCtx Tuple{typeof(knn), KDTree, AbstractVector{<:AbstractVector}, Int}

function Mooncake.rrule!!(
    ::CoDual{typeof(knn)},
    tree_cd::CoDual{<:KDTree{V}},
    points_cd::CoDual{P},
    k_cd::CoDual{Int},
) where {V, P<:AbstractVector}
    tree = primal(tree_cd)
    tree_fdata = tangent(tree_cd)
    points = primal(points_cd)
    points_fdata = tangent(points_cd)
    k = primal(k_cd)

    idxs, dists = knn(tree, points, k)

    T = eltype(eltype(V))
    n_query = length(points)
    n_tree = length(tree.data)

    idxs_fdata = [fill(NoTangent(), k) for _ in 1:n_query]
    dists_fdata = [zeros(T, k) for _ in 1:n_query]
    output_fdata = (idxs_fdata, dists_fdata)

    inv_perm = tree.reordered ? _inverse_perm(tree.indices, n_tree) : nothing

    function knn_pb(::NoRData)
        tree_data_tangents = tree_fdata.data.data

        for i in 1:n_query
            for l in 1:k
                ddist = dists_fdata[i][l]
                ddist == 0 && continue

                j = idxs[i][l]
                d = dists[i][l]
                d == 0 && continue

                pos_j = inv_perm === nothing ? j : inv_perm[j]
                pt_q = points[i]
                pt_j = tree.data[pos_j]
                diff = Tuple(pt_q - pt_j)

                scale = T(ddist / d)

                # Gradient w.r.t. query point
                points_fdata[i] = _add_scaled_sv_tangent(
                    points_fdata[i], scale, diff,
                )
                # Gradient w.r.t. tree data point
                neg_scale = -scale
                tree_data_tangents[pos_j] = _add_scaled_sv_tangent(
                    tree_data_tangents[pos_j], neg_scale, diff,
                )
            end
        end

        return NoRData(), zero_rdata(tree), NoRData(), NoRData()
    end

    return CoDual((idxs, dists), output_fdata), knn_pb
end

end # module

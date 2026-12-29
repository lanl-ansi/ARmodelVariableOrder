# using GraphicalModelLearning
using DelimitedFiles
using JuMP
using Ipopt

include("Graph Topology.jl")
include("Generate_Test_Samples_Sampling_Error.jl")


function learn_known_graph(samples, neighbors)

    num_conf = size(samples, 1)
    N = size(samples, 2) - 1

    # First column contains multiplicities
    counts = samples[:, 1]
    M = sum(counts)
    weights = counts ./ M

    Jhat = zeros(Float64, N, N)

    for i in 1:N

        nbrs = neighbors[i]
        d = length(nbrs)

        # σ_i σ_j for j ∈ N(i)
        stats = [
            samples[k, 1+i] * samples[k, 1+j]
            for k in 1:num_conf, j in nbrs
        ]

        model = Model(Ipopt.Optimizer)
        set_silent(model)

        @variable(model, x[1:d])

        @NLobjective(
            model,
            Min,
            sum(
                weights[k] * exp(-sum(x[q] * stats[k,q] for q in 1:d))
                for k in 1:num_conf
            )
        )

        optimize!(model)

        xhat = value.(x)

        for (q, j) in enumerate(nbrs)
            Jhat[i,j] = xhat[q]
        end
    end

    # Each edge is estimated once from each endpoint
    Jhat = 0.5 .* (Jhat .+ Jhat')

    return Jhat
end

# --- Number of vertices ---
N = 25
L = Int(sqrt(N))
T = 10
beta = 1.0
beta_tag = replace(string(beta), ".0" => "")

# --- Define graph topology ---
edges = generate_lattice_graph(L, L)
num_edges = length(edges)

edge_weights_all = zeros(Int, T, num_edges)

neighbors = [Int[] for _ in 1:N]

for (i, j) in edges
    push!(neighbors[i], j)
    push!(neighbors[j], i)
end

# --- Load set of training samples ---
fname2 = "AR sampling/Data/Samples_5x5_M=200K_SpinGlass_beta=$(beta_tag).csv"
samples = Int64.(readdlm(fname2, ','))

for t in 1:T

    samples_t = samples[20_000*(t-1)+1 : 20_000*t, :]
    compressed_t = compress_samples(samples_t)

    Jhat = learn_known_graph(compressed_t, neighbors)
    println([maximum(Jhat), minimum(Jhat)])

    edge_weights = [sign(Jhat[i,j]) for (i,j) in edges]
    edge_weights_all[t, :] .= edge_weights
end

writedlm("edge_weights_5x5_SpinGlass_beta_$(beta_tag).csv", edge_weights_all, ',')
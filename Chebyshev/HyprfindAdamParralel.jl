using Distributed
using CSV, DataFrames, IterTools, Random, Dates

@everywhere begin
    using CSV, DataFrames, Random
    include("MainAdam.jl")
end

function AdamHyperfind_parallel(train, test; topk=10)

    # -----------------------------
    # Hyperparameter space
    # -----------------------------
    eta = [0.05, 0.005]
    layers = [3,6]
    k = [18,24,27,30,33,36,39,42]
    batch_sizes = [4,8,16]
    hidden = [32,64,128]

    combos = collect(IterTools.product(hidden, eta, layers, k, batch_sizes))

    println("Total combinations: ", length(combos))

    # -----------------------------
    # Parallel map
    # -----------------------------
    results = pmap(combos) do (h, e, l, k_val, b)
        try
            final_loss, mse, mae, predf =
                main(train, l, h, k_val, e, b, test)

            return (
                hidden=h,
                eta=e,
                layers=l,
                k=k_val,
                batch_size=b,
                final_loss=final_loss,
                mse=mse,
                mae=mae,
                predfile=predf
            )
        catch err
            @warn "Failed combo" h e l k_val b err
            return nothing
        end
    end

    # -----------------------------
    # Clean + rank
    # -----------------------------
    results = filter(!isnothing, results)
    df = DataFrame(results)

    df.mse_clean = replace(df.mse, NaN => Inf)
    sort!(df, :mse_clean)

    return first(df, min(topk, nrow(df)))
end

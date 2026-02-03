# getstuff.jl  ───────────────────────────────────────────────────────────────
using CSV, DataFrames

"""
    filter_csvs(files; filters, out_file="filtered.csv", atol=0)

Read one or more CSVs, keep only rows that match *all* `filters`
(a `Dict{Symbol,Any}` that maps column names to desired values),
and write the result to `out_file`.

`atol` lets you specify a tolerance for floating-point columns.
"""
function filter_csvs(files::Vector{String};
                     filters::AbstractDict{Symbol},
                     out_file::String = "filtered.csv",
                     atol::Real = 0.0)

    # 1. load & concatenate
    df = vcat([CSV.read(f, DataFrame) for f in files]...)

    # 2. apply each (column => value) filter
    for (col, want) in filters
        @assert hasproperty(df, col) "column $(col) not found."

        df = want isa AbstractFloat && atol > 0 ?
             filter(r -> abs(r[col] - want) <= atol, df) :
             filter(r -> r[col] == want,        df)
    end

    # 3. save & report
    CSV.write(out_file, df)
    @info "saved $(nrow(df)) rows → $(out_file)"
    return df
end

# ── demo when you run this file directly ────────────────────────────────────
if abspath(PROGRAM_FILE) == @__FILE__
    files   = ["Adam_hyperparameter_results_2025-04-19_04-35-00.csv",
               "Adam_hyperparameter_results_2025-04-19_03-13-10.csv",
               "Adam_hyperparameter_results_2025-04-19_01-44-59.csv"]

    filters = Dict(:eta => 0.05,
                   :layers => 3)

    filter_csvs(files; filters = filters,
                        out_file = "lr0_.05_layers_3.csv",
                        atol = 1e-6)        # tolerance optional
end

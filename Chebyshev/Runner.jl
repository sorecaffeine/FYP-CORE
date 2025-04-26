include("HyperfinderAdam.jl")
include("DescentFinder.jl")
include("Dualfinder.jl")
include("FileOrganiser.jl")

train = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/trainsplit"
test  = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/testsplit"

all_best = []
seed = 19

for i in 1:3
    println("Iteration: $(i) - Adam")
    best = AdamHyperfind(test, train)
    clean()
    if best !== nothing
        push!(all_best, merge(best, (Optimiser = "Adam",)))
    end  
end
#=
for i in 1:3
    println("Iteration: $(i) - Descent")
    best = DescentHyperfind(test, train)
    clean()
    if best !== nothing
        push!(all_best, merge(best, (Optimiser = "Descent",)))
    end
end
=#
for i in 1:3
    println("Iteration: $(i) - Dual")
    best = DualHyperfind(test, train)
    clean()
    if best !== nothing
        push!(all_best, merge(best, (Optimiser = "DualOP",)))
    end
end

# Find all possible keys
all_keys = Set()
for entry in all_best
    union!(all_keys, keys(entry))
end
all_keys = collect(all_keys)

# Construct a DataFrame
best_results = DataFrame()
for key in all_keys
    best_results[!, Symbol(key)] = Any[]  # Allow any type, flexible
end

# Fill the DataFrame
for entry in all_best
    row = NamedTuple{Tuple(Symbol(k) for k in all_keys)}(get(entry, k, missing) for k in all_keys)
    push!(best_results, row)
end

# Handle NaNs if `mse` exists
if :mse in propertynames(best_results)
    best_results.mse_no_nan = replace(coalesce.(best_results.mse, NaN), NaN => Inf)
    overall_best = best_results[argmin(best_results.mse_no_nan), :]
else
    println("Warning: mse column not found, cannot find best by MSE.")
    overall_best = nothing
end

# Display
println("\n🔍 Best of all runs:")
println(overall_best)

# Save
CSV.write("Chebyshev_all_results.csv", best_results)
if overall_best !== nothing
    CSV.write("Chebyshev_overall_best_hyperparameter.csv", DataFrame(overall_best))
end

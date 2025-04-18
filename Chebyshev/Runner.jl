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

for i in 1:3
    println("Iteration: $(i) - Descent")
    best = DescentHyperfind(test, train)
    clean()
    if best !== nothing
        push!(all_best, merge(best, (Optimiser = "Descent",)))
    end
end

for i in 1:3
    println("Iteration: $(i) - Dual")
    best = DualHyperfind(test, train)
    clean()
    if best !== nothing
        push!(all_best, merge(best, (Optimiser = "DualOP",)))
    end
end

# Combine results
best_results = DataFrame(vcat(all_best...))

# Handle NaNs
best_results.mse_no_nan = replace(best_results.mse, NaN => Inf)

# Best by MSE
overall_best = best_results[argmin(best_results.mse_no_nan), :]

println("\n🔍 Best of all runs:")
println(overall_best)

# Save
CSV.write("Chebyshev_all_results.csv", best_results)
CSV.write("Chebyshev_overall_best_hyperparameter.csv", DataFrame(overall_best))

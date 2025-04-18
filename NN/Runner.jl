include("HyperfinderNNSilu.jl")

# Dataset paths
train = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/trainsplit"
test = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/testsplit"

BO3=[]
seed=19 #look at the training file 
for i in 1:3
    println("First iteration")
    best=hyperparameterNN(test,train)
    if best !== nothing
        push!(all_best,best)
    end
end

# Convert to DataFrame
best_results = vcat(all_best...)

# Again, choose the one with the lowest MSE
best_results.mse_no_nan = replace(best_results.mse, NaN => Inf)
overall_best = best_results[argmin(best_results.mse_no_nan), :]

println("Best of all runs:")
println(overall_best)

# Optional:ov Save this to a CSV
CSV.write("NNSILU_overall_best_result.csv", DataFrame(overall_best))
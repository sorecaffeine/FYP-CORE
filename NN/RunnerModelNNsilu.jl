include("MainNN.jl")

# Hyperparameters
#layers = 2
#hidden = 64
#output = 170
#epoch = 1000
#epochsave = 1000
#eta=0.001

# File paths
#traind = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/trainsplit"
#testd = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/testsplit"   # Ensure file exists

traindir="/home/sorecaffeine/Desktop/FYP/DATA/108 all/TRAIN"


test="/home/sorecaffeine/Desktop/FYP/DATA/108 all/TEST"

using DataFrames, CSV, Dates

results = DataFrame(
    Run = Int[],
    FinalLoss = Float64[],
    MSE = Float64[],
    MAE = Float64[],
    PredFile = String[],
    ObsFile = String[],
    TimeTakenSeconds = Float64[]
)
for i in 1:10
    start_time = now()
    
    finaloss, mse, mae, predfile, obsfile = mainNN(traindir, 6, 0.005, 64,16,1000,  test)
    
    duration = now() - start_time
    push!(results, (
        i, finaloss, mse, mae, 
        string(predfile), 
        string(obsfile),
        Millisecond(duration).value / 1000.0
    ))
    
    println("Run $i: MSE = $mse")
end

CSV.write("10experiment108all_results.csv", results)



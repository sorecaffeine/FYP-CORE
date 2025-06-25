
include("AdamMain.jl")
traindir="/home/sorecaffeine/Desktop/FYP/DATA/108 all/TRAIN"
#"/home/sorecaffeine/Desktop/FYP/DATA/108 inc 114andall/TRAIN"
#"/home/sorecaffeine/Desktop/FYP/DATA/108 all/TRAIN" 
#"/home/sorecaffeine/Desktop/FYP/DATA/HALEIMTESTRAIN/TRAIN"   
#traindir="/home/sorecaffeine/Desktop/FYP/DATA/NEWTESTTRAINANAP/TRAIN"
test="/home/sorecaffeine/Desktop/FYP/DATA/108 all/TEST" 
#"/home/sorecaffeine/Desktop/FYP/DATA/108 inc 114andall/TEST"
#"/home/sorecaffeine/Desktop/FYP/DATA/108 all/TEST" 
#"/home/sorecaffeine/Desktop/FYP/DATA/HALEIMTESTRAIN/TEST"
#test="/home/sorecaffeine/Desktop/FYP/DATA/NEWTESTTRAINANAP/TEST"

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
    
    finaloss, mse, mae, predfile, obsfile = main(traindir, 6, 32, 39, 0.05, 16, test)
    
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

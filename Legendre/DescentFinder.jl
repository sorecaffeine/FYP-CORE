using CSV, DataFrames, IterTools, Random, Dates
include("DescentMain.jl")  # Ensure main function is loaded

function DescentHyperfind(train,test)
    # Define possible values for each hyperparameter
    eta = [0.05, 0.005, 0.0005, 0.01, 0.001, 0.0001]

    #eta=[0.001]
    layers = [2,3,6] #6]
    #k = [3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 24, 28]
    #k=[18,22,24]
    #k=[18,22,24,28]
    k=[18,21,24,27,30,33,36,39,42]
    #[18]
    batch_sizes = [16]
    hidden=[32]#86
    # Generate all combinations of hyperparameters
    combinations = collect(IterTools.product(hidden, eta, layers, k, batch_sizes))


    # Results storage
    results_list = []
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    # Create CSV file with headers before starting iterations
    CSV.write("Descent_hyperparameter_results_$(timestamp).csv", DataFrame(
        hidden       = String[],
        eta          = Float64[],
        layers       = Int[],
        k            = Int[],
        batch_size   = Int[],
        final_loss   = Float64[],
        mse          = Float64[],
        mae          = Float64[],
        elapsed_time = Float64[],
        predfile     = String[]
    ))

    # Iterate over all hyperparameter combinations
    for (h, e, l, k_val, b) in combinations
        start_time = time()
        
        try
            final_loss, mse, mae,predf = Descentmain(train, l, h, k_val, e, b, test)
            elapsed_time = time() - start_time
            push!(results_list, (h, e, l, k_val, b, final_loss, mse, mae, elapsed_time,predf))
            
            # Write results to CSV file after each iteration (append mode)
            current_result = DataFrame(
                hidden       = [h], 
                eta          = [e], 
                layers       = [l], 
                k            = [k_val], 
                batch_size   = [b], 
                final_loss   = [final_loss],
                mse          = [mse],
                mae          = [mae],
                elapsed_time = [elapsed_time],
                predfile     = [predf]
            )
            
            CSV.write("Descent_hyperparameter_results_$(timestamp).csv", current_result, append=true)
            
        catch err
            println("Error with params: hidden=$h, eta=$e, layers=$l, k=$k_val, batch_size=$b")
            println("Error Message: ", err)
        end
    end

    # After all iterations, find and print best combination
    if !isempty(results_list)
        results = DataFrame(
            hidden       = [r[1] for r in results_list], 
            eta          = [r[2] for r in results_list], 
            layers       = [r[3] for r in results_list], 
            k            = [r[4] for r in results_list], 
            batch_size   = [r[5] for r in results_list], 
            final_loss   = [r[6] for r in results_list],
            mse          = [r[7] for r in results_list],
            mae          = [r[8] for r in results_list],
            elapsed_time = [r[9] for r in results_list],
            predfile     = [r[10] for r in results_list]
        )
        
        best_combination = results[argmin(results.mse), :]
        println("Best combination with lowest MSE: ")
        println(best_combination)
    else
        println("No valid results found.")
    end
end
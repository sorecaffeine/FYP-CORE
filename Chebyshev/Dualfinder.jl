using CSV, DataFrames, IterTools, Random, Dates
include("Dual.jl")  # Ensure main function is loaded


function DualHyperfind(train,test)
    # Define possible values for each hyperparameter
    etaAdam = [0.05,0.01,0.005,0.001]
    #[0.05,0.01,0.005,0.001]#[0.05, 0.005, 0.0005,0.00005, 0.01, 0.001, 0.0001, 0.00001]
    etaDescent=[0.05, 0.005, 0.0005, 0.01, 0.001, 0.0001]
    #[0.01,0.001,0.005,0.05,0.00005,0.00001]#[0.0001,0.005,0.05,0.01,0.00005,0.00001]#[0.01,0.001,0.0001,0.00001,0.05,0.005,0.0005,0.00005]
    layers = [2,3,6]#,2,3,4,6
    #k = [3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 24, 28]
    k=[18,21,24,27,30,33,36,39,42]
    #[18]

    batch_sizes = [16]
    hidden=[32]#86
    # Generate all combinations of hyperparameters
    combinations = collect(IterTools.product(hidden, etaAdam,etaDescent, layers, k, batch_sizes))


    # Results storage
    results_list = []
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    # Create CSV file with headers before starting iterations
    CSV.write("DualOP_hyperparameter_results_$(timestamp).csv", DataFrame(
        hidden       = Int[],
        etaAdam      = Float64[],
        etaDescent   = Float64[],
        layers       = Int[],
        k            = Int[],
        batch_size   = Int[],
        final_loss   = Float64[],
        mse          = Float64[],
        mae          = Float64[],
        elapsed_time = Float64[],
        predfile     = String[],
    ))

    # Iterate over all hyperparameter combinations
    for (h, etaAdam,etaDescent, l, k_val, b) in combinations
        start_time = time()
        
        try
            final_loss, mse, mae,predf = Dualmain(train, l, h, k_val,etaAdam,etaDescent, b, test)
            elapsed_time = time() - start_time
            push!(results_list, (h, etaAdam,etaDescent, l, k_val, b, final_loss, mse, mae, elapsed_time,predf))
            
            # Write results to CSV file after each iteration (append mode)
            current_result = DataFrame(
                hidden       = [h], 
                etaAdam      = [etaAdam], 
                etaDescent   = [etaDescent],
                layers       = [l], 
                k            = [k_val], 
                batch_size   = [b], 
                final_loss   = [final_loss],
                mse          = [mse],
                mae          = [mae],
                elapsed_time = [elapsed_time],
                predfile     = [predf]
            )
            
            CSV.write("DualOP_hyperparameter_results_$(timestamp).csv", current_result, append=true)
            
        catch err
            println("Error with params: hidden=$h, eta=$etaAdam,etaD=$etaDescent, layers=$l, k=$k_val, batch_size=$b")
            println("Error Message: ", err)
        end
    end

    # After all iterations, find and print best combination
    if !isempty(results_list)
        results = DataFrame(
            hidden       = [r[1] for r in results_list], 
            etaAdam      = [r[2] for r in results_list], 
            etaDescent   = [r[3] for r in results_list],
            layers       = [r[4] for r in results_list], 
            k            = [r[5] for r in results_list], 
            batch_size   = [r[6] for r in results_list], 
            final_loss   = [r[7] for r in results_list],
            mse          = [r[8] for r in results_list],
            mae          = [r[9] for r in results_list],
            elapsed_time = [r[10] for r in results_list],
            predfile     = [r[11] for r in results_list]
        )
        
        best_combination = results[argmin(results.mse), :]
        println("Best combination with lowest MSE: ")
        println(best_combination)
    else
        println("No valid results found.")
    end
end
using CSV, DataFrames, IterTools, Random, Dates
include("MainNN.jl")  # Ensure main function is loaded
include("FileOrganiser.jl")
    

function hyperparameterNN(test,train)

# Define possible values for each hyperparameter
    eta=[0.005, 0.001, 0.0001, 0.0005]
    layers = [2, 3, 4, 6]
    batch_sizes = [16]
    hidden = [64, 128, 256, 512]
    epoch = [100, 300, 500, 700, 1000]

    # Generate all combinations of hyperparameters
    combinations = collect(IterTools.product(hidden, eta, layers, batch_sizes, epoch))

    






    # Results storage
    results_list = []
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    # Create CSV file with headers before starting iterations
    CSV.write("hyperparameter_results_$(timestamp).csv", DataFrame(
        hidden       = String[],
        eta          = Float64[],
        layers       = Int[],
        batch_size   = Int[],
        epoch        = Int[],
        final_loss   = Float64[],
        mse          = Float64[],
        mae          = Float64[],
        elapsed_time = Float64[],
        predictedfile= String[]
    ))

    # Iterate over all hyperparameter combinations
    for (h, e, l, b, ep) in combinations
        start_time = time()
        
        try
            final_loss, mse, mae, predf = mainNN(train, l, e, h, b,ep, test)  # Pass `ep` for the epoch
            elapsed_time = time() - start_time
            push!(results_list, (h, e, l, b, ep, final_loss, mse, mae, elapsed_time, predf))
            
            # Write results to CSV file after each iteration (append mode)
            current_result = DataFrame(
                hidden       = [h], 
                eta          = [e], 
                layers       = [l], 
                batch_size   = [b],
                epoch        = [ep],   # Added epoch to the results
                final_loss   = [final_loss],
                mse          = [mse],
                mae          = [mae],
                elapsed_time = [elapsed_time],
                predictedfile = [predf]
            )
            
            CSV.write("hyperparameter_results_$(timestamp).csv", current_result,append=true)  # Use append instead of overwrite
            
        catch err
            println("Error with params: hidden=$h, eta=$e, layers=$l, batch_size=$b, epoch=$ep")
            println("Error Message: ", err)
        end
    end

    # After all iterations, find and print best combination
    if !isempty(results_list)
        results = DataFrame(
            hidden       = [r[1] for r in results_list], 
            eta          = [r[2] for r in results_list], 
            layers       = [r[3] for r in results_list], 
            batch_size   = [r[4] for r in results_list], 
            epoch        = [r[5] for r in results_list],  # Added epoch
            final_loss   = [r[6] for r in results_list],
            mse          = [r[7] for r in results_list],
            mae          = [r[8] for r in results_list],
            elapsed_time = [r[9] for r in results_list],
            predictedfile = [r[10] for r in results_list]
        )
        
    # Replace NaN values in mse with Inf to treat them as larger than any valid MSE
    results.mse_no_nan = replace(results.mse, NaN => Inf)

    # Now find the best combination based on the minimum (ignoring NaN by treating them as Inf)
    best_combination = results[argmin(results.mse_no_nan), :]


        println("Best combination with lowest MSE: ")
        println(best_combination)
    else
        println("No valid results found.")
    end
    return(best_combination)
    clean()

end
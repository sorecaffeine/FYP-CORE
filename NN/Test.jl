using Flux
using JLD2
using Plots
using CUDA
using Dates
using Statistics


function Testmodel(filename::String,testdir::String, layers::Int, hidden::Int, output::Int)

                    
    function load_trained_model(filename::String, layers::Int, hidden::Int, output::Int)
        silu(x) = x ./ (1 .+ exp.(-x))

        model = Chain(
            Dense(2, hidden, silu),
            [Dense(hidden, hidden, silu) for _ in 1:layers]...,
            Dense(hidden, output)
        ) |> cpu
        jldopen(filename, "r") do file
            Flux.loadmodel!(model, file["model_state"])
        end
        return model
    end
    
# Load and predict
model = load_trained_model(filename,layers,hidden,output)
x1s, x2s, x1_arrays, y1_arrays = load_csv(testdir, 170)
    # Ensure x1s and x2s match shape (#Files, 1)
    x1s_expanded = reshape(x1s, :, 1)  # Shape (#Files, 1)
    x2s_expanded = reshape(x2s, :, 1)  # Shape (#Files, 1)                                                           

    # Create feature matrix X (#Files, 172)
    X = hcat(x1s_expanded, x2s_expanded)    
    # Convert to GPU tensors with correct formatting
    # Ensure labels have shape (#Files, 170)
    Y = reduce(hcat, y1_arrays)'  # Shape (#Files, 170)
    X,Y=X',Y'
    # Convert to GPU tensors
    X, Y = Float32.(X), Float32.(Y)  # Convert to Float32 before moving to GPU we doing this to save memory and faster
    #X, Y = maybe_gpu(X), maybe_gpu(Y)


# Debug dimensions
println("X ", size(X)) 
println("Y ", size(Y)) 
timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
predicted=model(X)
predicted=predicted |> cpu
observed=reduce(hcat,y1_arrays)
    x_axis = x1_arrays[1]  
    df_predicted = DataFrame(Wavelength=x_axis)  # Initialize with x-axis
    df_observed = DataFrame(Wavelength=x_axis)  # Initialize with x-axis
    
    for i in 1:length(x1s)
        col_header = "$(x1s[i])W_$(x2s[i])MM"  # Unique column for each feature
        df_predicted[!, Symbol(col_header)] = predicted[:, i]  # Store predictions dynamically
        df_observed[!, Symbol(col_header)] = observed[:, i]  # Store observed values dynamically
    end
        # Remove the .jld2 extension from the filename before saving to CSV
        base_filename = splitext(filename)[1]  # Get the filename without extension
        predictfile = "predicted_$(timestamp)_$(base_filename).csv"
        observefile = "observed_$(timestamp)_$(base_filename).csv"
        CSV.write(predictfile, df_predicted)
        CSV.write(observefile, df_observed)
    
        # Error metrics
        Y_true = Y |> cpu
        mse = mean((Y_true .- predicted).^2)
        mae = mean(abs.(Y_true .- predicted))
        println("Test MSE: $mse")
        println("Test MAE: $mae")

        return  mse, mae,predictfile,observefile

        
        
        
        



end
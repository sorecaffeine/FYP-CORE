using Flux
using JLD2
using Plots
using CUDA
using FluxKAN
using Dates
using CSV
using FileIO

function Testmodel(filename::String, testdir::String)
    function load_trained_model(filename)
        @info "Loading model from $filename..."
        model = jldopen(filename, "r") do file
            file["model"]
        end |> gpu  # Move back to GPU
        return model
    end

    # Load and predict
    model = load_trained_model(filename)
    x1s, x2s, x1_arrays, y1_arrays = load_csv(testdir, 170)
    
    # Ensure x1s and x2s match shape (#Files, 1)
    x1s_expanded = reshape(x1s, :, 1)  # Shape (#Files, 1)
    x2s_expanded = reshape(x2s, :, 1)  # Shape (#Files, 1)

    # Create feature matrix X (#Files, 172)
    X = hcat(x1s_expanded, x2s_expanded)        
    
    # Convert to GPU tensors with correct formatting
    Y = reduce(hcat, y1_arrays)'  # Shape (#Files, 170)
    X, Y = X', Y'
    
    # Convert to GPU tensors
    X, Y = Float32.(X), Float32.(Y)  # Convert to Float32 before moving to GPU to save memory and faster
    CUDA.@sync X, Y = gpu(X), gpu(Y)

    # Debug dimensions
    println("X ", size(X)) 
    println("Y ", size(Y)) 
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    predicted = model(X)
    predicted = predicted |> cpu
    observed = reduce(hcat, y1_arrays)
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

    # Export to CSV
    CSV.write(predictfile, df_predicted)
    CSV.write(observefile, df_observed)
    
    println("Saved predicted values to $predictfile")
    println("Saved observed values to $observefile")
    
    # Error metrics
    Y_true = Y |> cpu
    mse = mean((Y_true .- predicted).^2)
    mae = mean(abs.(Y_true .- predicted))
    println("Test MSE: $mse")
    println("Test MAE: $mae")

    return predictfile, observefile, mse, mae
end

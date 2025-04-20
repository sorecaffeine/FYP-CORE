using Flux
using JLD2
using Plots
using CUDA
using FluxKAN
using Dates
using DataFrames
using CSV

function save_predictions_to_csv(x_axis::Vector{Float32}, predictions::Matrix{Float32}, infer::Matrix{Float32})
    # Generate timestamp for unique filename
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    filename = "inference_results_$timestamp.csv"

    # Generate dynamic column headers based on `infer`
    infer_labels = ["$(infer[i, 1])W_$(infer[i, 2])MM" for i in 1:size(infer, 1)]  

    # Create DataFrame with X-Axis as first column
    df = DataFrame("Wavelength" => x_axis)

    # Add `infer` columns
    for i in 1:size(infer, 2)
        df[!, infer_labels[i]] = infer[:, i]  # Store infer values
    end

    # Add Prediction Columns
    for i in 1:size(predictions, 2)
        df[!, "Prediction_$i"] = predictions[:, i]  # Store predictions
    end

    # Save to CSV
    CSV.write(filename, df)
    println("Predictions saved to: ", filename)
    return filename 
end
function load_trained_model(filename)
    @info "Loading model from $filename..."
    model = jldopen(filename, "r") do file
        file["model"]
    end |> gpu  # Move back to GPU
    return model
    end
   
    function InferKALN(filename::String, infer_input::Vector{Vector{Int64}}, x_start::Float64=850.0, x_end::Float64=1695.0, step_size::Int64=5)
        model = load_trained_model(filename)
    
        # Convert `Vector{Vector{Int64}}` to `Matrix{Float32}`
        infer = reduce(hcat, [Float32.(vec) for vec in infer_input])  
    
        # Extract `x1s` and `x2s` from `infer`
        x1s = infer[:, 1]  # First column of `infer`
        x2s = infer[:, 2]  # Second column of `infer`
    
        # Convert `x_start` and `x_end` to `Float32`
        x_start = Float32(x_start)
        x_end = Float32(x_end)
    
        # Generate `x_array` for full wavelength values (size 170,1)
        x_array = collect(x_start:step_size:x_end)  # Generate full wavelength set
        x_array = reshape(Float32.(x_array), :, 1)  # Shape (170, 1)
    
        # Initialize storage for final X values
        X_list = []
    
        # Process each (`x1s`, `x2s`) pair separately
        for i in 1:length(x1s)
            # Create single-entry rows for `x1s` and `x2s`
            x1_col = reshape(x1s[i], 1, 1)  # (1,1)
            x2_col = reshape(x2s[i], 1, 1)  # (1,1)
    
            # ✅ Correct Fix: Stack (`x1s`, `x2s`) ONCE with `x_array`
            X_matrix = vcat(x1_col, x2_col, x_array)  # Now (172,1)
    
            # Store the transformed matrix
            push!(X_list, X_matrix)
        end
    
        # ✅ Stack all processed (`x1s`, `x2s`, `x_array`) groups into a final matrix
        X = hcat(X_list...)  # Stack them horizontally for model input
    
        # ✅ Ensure `X` is explicitly `CuArray{Float32}`
        X = Float32.(X) |> cu  
    
        # Perform inference
        predicted = model(X) |> cpu  
    
        # Save Predictions to CSV
        Inferencefile = save_predictions_to_csv(X[:,1], predicted, X[:,1])  # Save wavelength separately
    
        println("Inference done, results saved in: $Inferencefile")
        return Inferencefile
    end
    



using Flux
using JLD2
using CUDA
using Dates
include("Infersave.jl")
# Function to load the trained model from a file
function load_trained_model(filename)
    @info "Loading model from $filename..."
    
    # Load the model from the JLD2 file
    model = jldopen(filename, "r") do file
        file["model"]  # Assuming the model is stored under the key 'model'
    end
    
    # Move the model to the GPU
    return model |> gpu
end

function infermodel(WW::Int64, MM::Int64, modelfile::String)
    # Reshape and convert to Float32
    X = reshape([WW; MM], 2, 1)
    X = Float32.(X)  # Ensure the input is of type Float32
    
    # Transfer data to GPU (this creates a CuArray)
    X = CuArray(X)  # Convert to CuArray directly
    
    @show X
    @show size(X)
    
    # Load model (ensure it's on GPU)
    model = load_trained_model(modelfile)
    
    # Perform inference using the model
    predicted = model(X)
    
    # Move the prediction back to the CPU if needed
    predicted = predicted |> cpu
    observed="/home/sorecaffeine/Desktop/FYP/CODE/ALL TRAIN/OBSERVEDDATA"
    inferfile,allfile=InferSave(predicted,observed,WW,MM,modelfile)
    return inferfile,allfile





    return predicted
end


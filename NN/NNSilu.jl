using Flux
using FluxKAN
using JLD2
using ProgressMeter
using Flux.Losses  
using CUDA
CUDA.allowscalar(false)  # Avoid scalar operations on the GPU
using Statistics
using Dates
using CSV
using DataFrames
using Random
#Random seed is 19
rng=MersenneTwister(19)
# Activation Function: SiLU (Sigmoid Linear Unit)
silu(x) = x ./ (1 .+ exp.(-x))

# Accuracy function for regression (MAE)
accuracy(y_pred, y_true) = mean(abs.(y_pred .- y_true))  # MAE for regression accuracy

# Main training function
function TrainNN(
    data::String,
    layers::Int64,
    eta::Float64 = 0.001,
    batchsize::Int64 = 16,
    hidden::Int64 = 64,
    epoch ::Int64=1000,
    epochsave = 100,
    output = 170
)
    # Load and prepare data
    x1s, x2s, x_arrays, y_arrays = load_csv(data, output)
    println("x1s: ", size(x1s))
    println("x2s: ", size(x2s))
    println("x_arrays: ", size(x_arrays))

    # Prepare features and labels
    x1s_expanded = reshape(x1s, :, 1)
    x2s_expanded = reshape(x2s, :, 1)
    X = hcat(x1s_expanded, x2s_expanded)
    Y = reduce(hcat, y_arrays)'
    println("X size: ", size(X))
    println("Y size: ", size(Y))

    X, Y = X', Y'  # Transpose for Flux
    X, Y = Float32.(X), Float32.(Y)  # Convert to Float32 for GPU compatibility
    CUDA.@sync X, Y = gpu(X), gpu(Y)  # Move data to GPU

    # Create the DataLoader for batching
    train_loader = Flux.DataLoader((X, Y), batchsize=batchsize, shuffle=true,rng=rng)

    # Define the model and move it to the GPU
    model = Chain(
        Dense(2, hidden, silu),
        [Dense(hidden, hidden, silu) for _ in 1:layers]...,
        Dense(hidden, output)
    ) |> gpu

    # Optimizer setup
    opt_state = Flux.setup(Adam(eta), model)

    # Loss function
    loss(y_hat, y) = Flux.Losses.mse(y_hat, y)

    # Initialize last loss and average accuracy
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    lastloss = 0.0 
    avg_accuracy = 0.0
    avg_loss = 0.0

    # Track results
    results = DataFrame(epoch=Int[], loss=Float32[], accuracy=Float32[])

    # Model save path
    modelfile = "model_$(epoch)_layers_$(layers)_hidden_$(hidden)_eta_$(eta)_batchsize_$(batchsize)_$(timestamp).jld2"
    println("Training...")

    # Training loop
    @showprogress for ep = 1:epoch
        epoch_time = @timed begin
            epoch_loss = 0.0
            batch_count = 0
            epoch_accuracy = 0
            for (x, y) in train_loader
                # Move data to GPU each time (inside the loop)
                x, y = gpu(x), gpu(y)

                # Compute loss and gradients
                loss_val, grads = Flux.withgradient(m -> loss(m(x), y), model)

                # Update the model weights
                Flux.update!(opt_state, model, grads[1])

                # Track accuracy and loss
                epoch_accuracy += accuracy(model(x), y)
                epoch_loss += loss_val
                batch_count += 1 
            end
        end

        # Calculate averages for this epoch
        avg_loss = epoch_loss / batch_count
        lastloss = avg_loss
        avg_accuracy = epoch_accuracy / batch_count

        # Log results
        push!(results, (; epoch=ep, loss=avg_loss, accuracy=avg_accuracy))
        print("\rEpoch $ep: Loss = $avg_loss, Accuracy = $avg_accuracy, Time = $(epoch_time[2])s    ")
        flush(stdout) 
        
        # Save the model periodically
        if ep % epochsave == 0 || ep == epoch
            model_cpu = model |> cpu
            jldsave(modelfile; model=model_cpu, model_state=Flux.state(model_cpu))
            println("✅ Model saved at epoch: ", ep)
        end
    end

    # Save training results to CSV file after training
    results_filename = "training_results_$(timestamp).csv"
    CSV.write(results_filename, results)
    println("✅ Results saved to CSV file: ", results_filename)

    return modelfile, lastloss
end

using Flux
using FluxKAN
using JLD2
using ProgressMeter
using Flux.Losses  
using CUDA
using Statistics
using Dates
using Random
#Random seed is 19
rng=MersenneTwister(19)
function KACNDualOptimiser(
    traindir::String,
    layers::Int64,
    hidden::Int64,
    k::Int64 = 3,
    etaAdam::Float64 = 0.00001,
    etaDescent::Float64 =0.00001,
    batchsize::Int64 = 8
)
    # Optional arguments
    epoch = 1000
    save_epoch = 100
    input = 2
    output = 170
    x1s, x2s, x1_arrays, y1_arrays = load_csv(traindir, output)

    # Ensure x1s and x2s match shape (#Files, 1)
    x1s_expanded = reshape(x1s, :, 1)  # Shape (#Files, 1)
    x2s_expanded = reshape(x2s, :, 1)  # Shape (#Files, 1)                                                           
    X = hcat(x1s_expanded, x2s_expanded)  # Create feature matrix
    Y = reduce(hcat, y1_arrays)'  # Ensure labels have shape (#Files, 170)
    X, Y = X', Y'  # Convert to correct shapes
    X, Y = Float32.(X), Float32.(Y)  # Convert to Float32 before moving to GPU
    loadgpu_result = @timed begin
        CUDA.@sync X, Y = gpu(X), gpu(Y)
    end
    println("Time taken to load data into GPU: ", loadgpu_result.time, " seconds")
    
    

    println("X ", size(X))
    println("Y ", size(Y))

    train_loader = Flux.DataLoader((X, Y), batchsize=batchsize, shuffle=true,rng=rng)

    # Define layers
    input_layer = KACnet(input, hidden, polynomial_order=k) |> gpu
    hidden_layers = [KACnet(hidden, hidden, polynomial_order=k) |> gpu for _ in 1:layers]
    output_layer = KACnet(hidden, output, polynomial_order=k) |> gpu

    # Combine layers into a model
    model = Chain(input_layer, hidden_layers..., output_layer)

    # Define loss function and accuracy
    loss(y_hat, y) = Flux.Losses.mse(y_hat, y)
    function accuracy(y_pred, y_true)
        return mean(abs.(y_pred .- y_true))  # MAE for regression accuracy
    end
    lastloss = 0.0 
    avg_accuracy =0.0
      avg_loss=0.0
    # Track training results
    results = DataFrame(epoch=Int[], loss=Float32[], accuracy=Float32[])
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    modelfile = "DualOP_model_layers_$(layers)_hidden_$(hidden)_K_$(k)_etaAdam_$(etaAdam)_etaDescent$(etaDescent)_batchsize_$(batchsize)_$(timestamp).jld2"
    println("Training...")

    # Set initial optimizer (Adam)
    opt_state = Flux.setup(Adam(etaAdam), model) # we lock this so we can see best for Descent
    
    @showprogress for it = 1:epoch
        epoch_time = @timed begin
            epoch_loss = 0.0
            batch_count = 0
            epoch_accuracy = 0

            # Switch optimizer at halfway point of training
            if it > epoch ÷ 2
                opt_state = Flux.setup(Descent(etaDescent), model)  # Switch to SGD after half epochs
            end

            # Loop over training data
            for (x, y) in train_loader
                loss_val, grads = Flux.withgradient(m -> loss(m(x), y), model)
                Flux.update!(opt_state, model, grads[1])  # Update model weights
                
                # Track accuracy and loss
                epoch_accuracy += accuracy(model(x), y)
                epoch_loss += loss_val
                batch_count += 1
            end
        end

        # Calculate average loss and accuracy for this epoch
        avg_loss = epoch_loss / batch_count
        avg_accuracy = epoch_accuracy / batch_count
        push!(results, (; epoch=it, loss=avg_loss, accuracy=avg_accuracy))

        # Print progress
        print("\rEpoch $it: Loss = $avg_loss, Accuracy = $avg_accuracy, Time = $(epoch_time[2])s    ")
        
        #@info "Epoch $it" loss=avg_loss accuracy=avg_accuracy time=epoch_time[2]
        flush(stdout)
        # Save model every `save_epoch` epochs
        if it % save_epoch == 0 || it == epoch
            model_cpu = model |> cpu
            jldsave(modelfile; model=model |> cpu)
            println("Model saved at epoch: ", it)
        end
    end

    # Save results to CSV
    csv_filename = "DualOP_loss_tracking_layers_$(layers)_hidden_$(hidden)_K_$(k)_etaAdam_$(etaAdam)_etaDescent$(etaDescent)_batchsize_$(batchsize)_$(timestamp).csv"
    CSV.write(csv_filename, results)
    println("Loss and accuracy tracking results saved to: ", csv_filename)

    return modelfile, avg_loss
end

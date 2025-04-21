using Flux
using FluxKAN
using JLD2
using ProgressMeter
using Flux.Losses  
using CUDA
CUDA.allowscalar(false)  # Avoid scalar operations on the GPU
using Statistics
using Dates
using Random
#Random seed is 19
rng=MersenneTwister(19)
function KACNDescent(
    traindir::String,
    layers::Int64,
    hidden::Int64,
    k::Int64 = 3,
    eta::Float64 = 0.00001,
    batchsize::Int64 = 8
)#optional arguments come last,
epoch =1000
save_epoch=100
input::Int64 = 2
output::Int64 = 170
x1s, x2s, x1_arrays, y1_arrays = load_csv(traindir, output)


    # Ensure x1s and x2s match shape (#Files, 1)
    x1s_expanded = reshape(x1s, :, 1)  # Shape (#Files, 1)
    x2s_expanded = reshape(x2s, :, 1)  # Shape (#Files, 1)                                                           

    # Create feature matrix X (#Files, 172)
    X = hcat(x1s_expanded, x2s_expanded )       
    # Convert to GPU tensors with correct formatting
    # Ensure labels have shape (#Files, 170)
    Y = reduce(hcat, y1_arrays)'  # Shape (#Files, 170)
    X,Y=X',Y'
    # Convert to GPU tensors
    X, Y = Float32.(X), Float32.(Y)  # Convert to Float32 before moving to GPU we doing this to save memory and faster
    CUDA.@sync X, Y = gpu(X), gpu(Y) 

# Debug dimensions
println("X ", size(X)) 
println("Y ", size(Y)) 

train_loader = Flux.DataLoader((X,Y), batchsize=batchsize, shuffle=true,rng=rng)
        # Define input layer
input_layer = KACnet(input, hidden, polynomial_order=k) |> gpu

# Define hidden layers
hidden_layers = [KACnet(hidden, hidden, polynomial_order=k) |> gpu for _ in 1:layers]

# Define output layer
output_layer = KACnet(hidden, output, polynomial_order=k) |> gpu

# Combine all layers into a sequential model
model = Chain(input_layer, hidden_layers..., output_layer)
opt_state = Flux.setup(Descent(eta), model)
function accuracy(y_pred, y_true)
    return mean(abs.(y_pred .- y_true))  # MAE for regression accuracy
end
 # Initialize last loss
 timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
loss(y_hat, y) = Flux.Losses.mse(y_hat, y)
lastloss = 0.0 
avg_accuracy =0.0
avg_loss=0.0
    # Track loss and accuracy
    results = DataFrame(epoch=Int[], loss=Float32[],accuracy=Float32[])
    modelfile="Descent_model_layers_$(layers)_hidden_$(hidden)_K_$(k)_eta_$(eta)_batchsize_$(batchsize)_$(timestamp).jld2"
    println("Training...")
    @showprogress for it = 1:epoch
        epoch_time = @timed begin
        
        epoch_loss = 0.0
        batch_count = 0
        epoch_accuracy=0
        for (x, y) in train_loader
            loss_val, grads = Flux.withgradient(m -> loss(m(x), y), model)
            Flux.update!(opt_state, model, grads[1])
            epoch_accuracy += accuracy(model(x), y)
            epoch_loss += loss_val
            batch_count += 1 
        end
    end
        avg_loss = epoch_loss / batch_count
        lastloss = avg_loss  # Store last computed loss
        avg_accuracy = epoch_accuracy / batch_count  #
        push!(results, (; epoch=it, loss=avg_loss, accuracy=avg_accuracy))
        print("\rEpoch $it: Loss = $avg_loss, Accuracy = $avg_accuracy, Time = $(epoch_time[2])s    ")
        flush(stdout) 

        if it % save_epoch == 0 || it == epoch
            model_cpu=model |> cpu
            jldsave(modelfile; model=model |> cpu)
            println("Model saved at epoch: ", it)
        end
    end
   
    

    csv_filename = "Descent_loss_tracking_layers_$(layers)_hidden_$(hidden)_K_$(k)_eta_$(eta)_batchsize_$(batchsize)_$(timestamp).csv"
    CSV.write(csv_filename, results)
    println("Loss and accuracy tracking results saved to: ", csv_filename)
    lastloss = avg_loss  # Store the last computed loss

return modelfile,lastloss
end
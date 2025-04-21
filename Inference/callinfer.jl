include("infer.jl")

modelfile="model_layers_3_hidden_86_K_18_eta_0.05_batchsize_16_2025-03-28_23-46-11.jld2"

pred=infermodel(110,2,modelfile)
print(pred)
include("infer.jl")
include("Runners/KachebyDescent.jl")#ChebyDescent
include("Runners/KaChebyshev.jl")#ChebyAdam
include("Runners/CKANDUALoptimiser.jl")#ChebyDual
include("Runners/KALegendre.jl")#LegendreAdam
include("Runners/KALNETDescent.jl")#LegendreDescent
include("Runners/DE.jl")#File reader and extractor
include("Infersave.jl")
include("InferVisual.jl")
function train( Runner::String,train::String,
    hidden::Int32,layers::Int32,
    k::Int32,
    etaAdam::Float32=0.05,
    etaDescent::Float32=0.001,
    batchsize::Int32=16,
    )
    modelfile= nothing
    if Runner == "ChebyAdam"
        modelfile=KACNAdam(train,layers,hidden,k,etaAdam,batchsize)
    elseif Runner == "ChebyDescent"
        modelfile=KACNDescent(train,layers,hidden,k,etaDescent,batchsize)
    elseif Runner == "ChebyDual"
        modelfile=KACNDualOptimiser(train,layers,hidden,k,etaAdam,etaDescent,batchsize)
    elseif Runner =="LegendreAdam"
        modelfile=KALNAdam(train,layers,hidden,k,etaAdam,batchsize)
    elseif Runner =="LegendreDescent"
        modelfile=KALNDescent(train,layers,hidden,k,etaDescent,batchsize)
    else
        println("Invalid Runner $(Runner)")
        
    end
    if modelfile == nothing
        println("No modelfile generated")
    else
    return modelfile
    end
end

#Infer model
#modelfile=train(Runner,train,hidden,layers,k,etaAdam,etaDescent,batchsize)
modelfile="Adam_model_layers_6_hidden_32_K_36_eta_0.05_batchsize_16_2025-04-19_05-27-25.jld2"
WW=110
MM=0
inferfile,allfile=infermodel(WW,MM,modelfile)
InferVisual(allfile,inferfile,WW,MM)
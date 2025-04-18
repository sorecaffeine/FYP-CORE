include("CKANDUALoptimiser.jl")
include("DE.jl")
include("Testmodel.jl")
#include("Inference.jl")

#havent added inference.jl still got error
#based on the  hyperparamet tuning the best valus with least loss are
#hidden 86, eta adam is 0.05, layers 3, k=18,batch size 16.

function Dualmain(train::String,layers::Int64,hidden::Int64,k::Int64,etaAdam::Float64,etaDescent::Float64,batchsize::Int64,test::String)
    print("Running Main.jl")
    modelfile,finaloss=KACNDualOptimiser(train,layers,hidden,k,etaAdam,etaDescent,batchsize)
   predfile,obsfile,mse,mae= Testmodel(modelfile,test)
    return finaloss, mse,mae,predfile,obsfile
end

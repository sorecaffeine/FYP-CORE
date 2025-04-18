include("KaChebyshev.jl")
include("DE.jl")
include("Testmodel.jl")
#include("Inference.jl")

#havent added inference.jl still got error
#based on the  hyperparamet tuning the best valus with least loss are
#hidden 86, eta adam is 0.05, layers 3, k=18,batch size 16.

function main(train::String,layers::Int64,hidden::Int64,k::Int64,eta::Float64,batchsize::Int64,test::String)
    print("Running Main.jl")
    modelfile,finaloss=KACNAdam(train,layers,hidden,k,eta,batchsize)
   predfile,obsfile,mse,mae= Testmodel(modelfile,test)
    println(mse)
    return finaloss, mse,mae,predfile,obsfile
end

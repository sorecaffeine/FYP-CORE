include("KALNETDescent.jl")
include("DE.jl")
include("Testmodel.jl")
#include("Inference.jl")


#havent added inference.jl still got error

function Descentmain(train::String,layers::Int64,hidden::Int64,k::Int64,eta::Float64,batchsize::Int64,test::String)
    modelfile,finaloss=KALNDescent(train,layers,hidden,k,eta,batchsize)
    predfile,obsfile,mse,mae=Testmodel(modelfile,test)
    return finaloss,mse,mae,predfile,obsfile
end

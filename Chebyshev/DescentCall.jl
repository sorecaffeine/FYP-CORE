include("KachebyDescent.jl")
include("DE.jl")
include("Testmodel.jl")


function Descentmain(train::String,layers::Int64,hidden::Int64,k::Int64,eta::Float64,batchsize::Int64,test::String)
    print("Running Main.jl")
    modelfile,finaloss=KACNDescent(train,layers,hidden,k,eta,batchsize)
   predfile,obsfile,mse,mae= Testmodel(modelfile,test)
    println(mse)
    return finaloss, mse,mae,predfile,obsfile
end


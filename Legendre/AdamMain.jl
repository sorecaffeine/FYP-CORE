include("KALegendre.jl")
include("DE.jl")
include("Testmodel.jl")



function main(train::String,layers::Int64,hidden::Int64,k::Int64,eta::Float64,batchsize::Int64,test::String)
    modelfile,finaloss=KALNAdam(train,layers,hidden,k,eta,batchsize)
    predfile,obsfile,mse,mae=Testmodel(modelfile,test)
    return finaloss,mse,mae,predfile,obsfile
end

#batchsize=16
#hidden=86
#eta=0.05
#layers=2
#k=24


#traisn = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/trainsplit"
#tests = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/testsplit"
#finaloss=main(traisn,layers,hidden,k,eta,batchsize,tests)
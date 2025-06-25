include("NNSilu.jl")
include("Test.jl")
include("ExtractData.jl")

# Hyperparameters
#layers = 2
#hidden = 64
#output = 170
#epoch = 1000
#epochsave = 1000
#eta=0.001
# File paths
#traind = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/trainsplit"
#testd = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/testsplit"   # Ensure file exists
function mainNN(traindata,layers,eta,neurons,batchsize,epoch,testdata)
    # Train the model and get the saved model file
    output=170
    modelfile,finaloss = TrainNN(traindata,layers,eta,batchsize,neurons,epoch)
   mse,mae,predfile,obsfile =Testmodel(modelfile,testdata,layers,neurons,output)
   return finaloss,mse,mae,predfile,obsfile
end
# Generate and save visualizations
#finaloss,mse,mae=main(traind,3,0.005,64,16,testd)
#println("Finaloss is $(finaloss),Test MSE:$(mse), MAE:$(mae)")
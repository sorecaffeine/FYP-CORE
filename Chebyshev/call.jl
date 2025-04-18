include("Main.jl")

#best is layers 2,k 28
layers=3#2
k=18#18
batchsize=16
hidden=86
eta=0.05
traisn = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/trainsplit"
tests = "/home/sorecaffeine/Desktop/FYP/CODE/KAN1.5/testsplit"
loss=main(traisn,layers,hidden,k,eta,batchsize,tests) 

using Distributed
using CUDA
# 🔧 choose number of workers
addprocs(3)   # or Sys.CPU_THREADS ÷ 2

@info "Workers:" workers()

include("HyprfindAdamParralel.jl")


# -----------------------------
# Load data
# -----------------------------
using CSV, DataFrames
train_data = "/home/sorecaffeine/Desktop/FYP/DATA/HyprParam/TRAIN"
test_data  = "/home/sorecaffeine/Desktop/FYP/DATA/HyprParam/TEST"


# -----------------------------
# Run parallel hypersearch
# -----------------------------
top10 = AdamHyperfind_parallel(train_data, test_data; topk=10)

println("\n====== TOP 10 HYPERPARAMETERS (by MSE) ======")
show(top10, allrows=true, allcols=true)

CSV.write("Adam_top10_1_parallel.csv", top10)

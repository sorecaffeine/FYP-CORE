using CSV, DataFrames
using PyCall
using Dates
using FilePathsBase  # Optional, but good for future compatibility

@pyimport seaborn as sns
@pyimport matplotlib.pyplot as plt

function visualise(observed, NN, KACNET,KALNET, name)
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    sns.set_theme(style="whitegrid")

    # Load CSVs
    NN = CSV.read(NN, DataFrame)   
    KACNET = CSV.read(KACNET, DataFrame)
    KALNET = CSV.read(KALNET, DataFrame)
    observed = CSV.read(observed, DataFrame)

    # Extract wavelength and labels
    wavelength = observed.Wavelength
    labels = names(observed)[2:end]
    nlabels = length(labels)

    # Auto-calculate grid size
    ncols = 4
    nrows = ceil(Int, nlabels / ncols)

    # Set up subplots
    fig, axs = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows), constrained_layout=true)
    axs = axs[:]  # Flatten axes array

    for (i, label) in enumerate(labels)
        ax = axs[i]
        ax.scatter(wavelength, KACNET[!, label], color="#d62728", label="KACNET", s=20, marker="x")
        ax.scatter(wavelength, KALNET[!, label], color="orange", label="KALNET", s=20, marker="1")
        ax.scatter(wavelength, observed[!, label], color="blue", label="Observed", s=20, marker="+")
        ax.scatter(wavelength, NN[!, label], color="#2ca02c", label="MLP", s=20, marker="o")
        ax.set_title("Observed vs Predictions for $label")
        ax.set_xlabel("Wavelength")
        ax.set_ylabel("Value")
        ax.legend()
        ax.grid(true, which="both", linestyle="--", linewidth=1)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
        ax.tick_params(axis="y", which="both", direction="inout", length=6)
    end

    # Hide unused subplots
    for j in (length(labels)+1):length(axs)
        axs[j].axis("off")
    end

    # Output directories
    svg_dir = "Plots svg"
    png_dir = "Plots png"
    pdf_dir = "Plots pdf"

    # Create directories
    mkpath(svg_dir)
    mkpath(png_dir)
    mkpath(pdf_dir)

    # File paths
    svg_path = joinpath(svg_dir, "Observed_vs_Predictions_$(name)_$(timestamp).svg")
    png_path = joinpath(png_dir, "Observed_vs_Predictions_$(name)_$(timestamp).png")
    pdf_path = joinpath(pdf_dir, "Observed_vs_Predictions_$(name)_$(timestamp).pdf")

    # Save figures
    plt.savefig(svg_path)
    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path)
end

# Call function
Observed = "/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data84/observed_2025-07-02_20-02-01_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-07-02_19-51-15.jld2.csv"
#/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataHaleim/observed_2025-06-25_17-51-17_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_17-51-04.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/observed_2025-06-25_16-23-00_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_16-15-52.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/observed_2025-06-25_13-43-55_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_13-43-41.csv"
NN ="/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data84/NNpredicted_2025-07-02_18-50-00_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-07-02_18-49-42.csv"
# "/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataHaleim/NNpredicted_2025-06-25_17-51-17_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_17-51-04.csv"  
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/NNpredicted_2025-06-25_16-00-09_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_15-59-54.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/NNpredicted_2025-06-25_13-43-55_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_13-43-41.csv"
KACNET   = "/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data84/predicted_2025-07-02_19-00-05_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-07-02_18-56-22CH.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataHaleim/CHpredicted_2025-06-25_18-10-16_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_18-08-08.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/CHpredicted_2025-06-25_16-11-39_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_16-09-21.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/CHpredicted_2025-06-25_13-45-02_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_13-41-02.csv"
KALNET="/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data84/LGpredicted_2025-07-02_20-02-01_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-07-02_19-51-15.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataHaleim/LGpredicted_2025-06-25_17-58-08_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_17-48-41.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/LGpredicted_2025-06-25_16-23-00_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_16-15-52.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/LGpredicted_2025-06-25_14-38-54_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_14-32-18.jld2.csv"
visualise(Observed, NN, KACNET,KALNET ,"84")



#observed="/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-06-25_00-07-50_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_00-05-22.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/NN/observed_2025-06-25_00-15-30_model_1000_layers_2_hidden_64_eta_0.001_batchsize_16_2025-06-25_00-15-22.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-06-24_23-38-44_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-24_23-36-16.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-06-02_02-11-40_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-02_02-08-55.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-05-05_01-24-19_DualOP_model_layers_6_hidden_32_K_39_etaAdam_0.05_etaDescent0.001_batchsize_16_2025-05-05_01-20-05.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-05-05_01-26-27_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-05-05_01-24-21.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-04-30_14-35-55_DualOP_model_layers_6_hidden_32_K_39_etaAdam_0.05_etaDescent0.01_batchsize_16_2025-04-30_14-31-47.csv"#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-04-30_13-51-26_DualOP_model_layers_6_hidden_32_K_39_etaAdam_0.05_etaDescent0.01_batchsize_16_2025-04-30_13-46-22.csv"
#Pred=
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/predicted_2025-06-25_00-07-50_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_00-05-22.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/NN/predicted_2025-06-25_00-15-30_model_1000_layers_2_hidden_64_eta_0.001_batchsize_16_2025-06-25_00-15-22.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/predicted_2025-06-24_23-38-44_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-24_23-36-16.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/predicted_2025-06-02_02-11-40_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-02_02-08-55.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/predicted_2025-05-05_01-24-19_DualOP_model_layers_6_hidden_32_K_39_etaAdam_0.05_etaDescent0.001_batchsize_16_2025-05-05_01-20-05.csv"
#/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/predicted_2025-05-05_01-26-27_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-05-05_01-24-21.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/predicted_2025-04-30_14-35-55_DualOP_model_layers_6_hidden_32_K_39_etaAdam_0.05_etaDescent0.01_batchsize_16_2025-04-30_14-31-47.csv"#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/predicted_2025-04-30_13-51-26_DualOP_model_layers_6_hidden_32_K_39_etaAdam_0.05_etaDescent0.01_batchsize_16_2025-04-30_13-46-22.csv"

using CSV, DataFrames
using PyCall
using Dates

@pyimport seaborn as sns
@pyimport matplotlib.pyplot as plt

function visualise(pred, obs, optimiser, name)
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    sns.set_theme(style="whitegrid")

    # Load CSVs
    predicted = CSV.read(pred, DataFrame)
    observed = CSV.read(obs, DataFrame)

    # Extract wavelength and labels
    wavelength = observed.Wavelength
    labels = names(observed)[2:end]
    nlabels = length(labels)

    # Auto-calculate grid size (e.g. 4 columns)
    ncols = 4
    nrows = ceil(Int, nlabels / ncols)

    # Set up subplots dynamically
    fig, axs = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), constrained_layout=true)
    axs = axs[:]  # Flatten axes array (works for any grid size)

    for (i, label) in enumerate(labels)
        ax = axs[i]
        ax.scatter(wavelength, predicted[!, label], color="red", label=optimiser, s=20, marker="x")
        ax.scatter(wavelength, observed[!, label], color="blue", label="Observed", s=20, marker="+")

        ax.set_title("Observed vs Predictions for $label")
        ax.set_xlabel("Wavelength")
        ax.set_ylabel("Value")
        ax.legend()
        ax.grid(true, which="both", linestyle="--", linewidth=1)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.1))
        ax.tick_params(axis="y", which="both", direction="inout", length=6)
    end

    # Hide any unused subplots
    for j in (length(labels)+1):length(axs)
        axs[j].axis("off")
    end
svg_dir = "Plots svg"
png_dir = "Plots png"
pdf_dir = "Plots pdf"
pdf_path = joinpath(pdf_dir, "Observed_vs_Predictions_$(name)_$(timestamp).pdf")
    # Create output directory if needed
    # Build file paths safely
svg_path = joinpath(svg_dir, "$(optimiser)_Observed_vs_Predictions_$(name)_$(timestamp).svg")
png_path = joinpath(png_dir, "$(optimiser)_Observed_vs_Predictions_$(name)_$(timestamp).png")
# Save figures
plt.savefig(svg_path)
plt.savefig(png_path, dpi=300)
plt.savefig(pdf_path)
end
pred="/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108all/NNpredicted_2025-06-25_12-08-25_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_12-08-14.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108all/CHpredicted_2025-06-24_23-38-44_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-24_23-36-16.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108all/LGpredicted_2025-06-25_11-53-12_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_11-44-47.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/NNpredicted_2025-06-25_13-43-55_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_13-43-41.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/NNpredicted_2025-06-25_13-43-55_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_13-43-41.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/LGpredicted_2025-06-25_14-38-54_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_14-32-18.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/CHpredicted_2025-06-25_13-45-02_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_13-41-02.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/NNpredicted_2025-06-25_16-00-09_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_15-59-54.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/CHpredicted_2025-06-25_16-11-39_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_16-09-21.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/LGpredicted_2025-06-25_16-23-00_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_16-15-52.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataHaleim/NNpredicted_2025-06-25_17-51-17_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_17-51-04.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataHaleim/LGpredicted_2025-06-25_17-58-08_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_17-48-41.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataHaleim/CHpredicted_2025-06-25_18-10-16_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_18-08-08.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/CHpredicted_2025-06-25_16-11-39_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_16-09-21.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataHaleim/LGpredicted_2025-06-25_17-58-08_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_17-48-41.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataHaleim/CHpredicted_2025-06-25_18-10-16_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_18-08-08.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataHaleim/NNpredicted_2025-06-25_17-51-17_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_17-51-04.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/LGpredicted_2025-06-25_16-23-00_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_16-15-52.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/CHpredicted_2025-06-25_16-11-39_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_16-09-21.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/NNpredicted_2025-06-25_16-00-09_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_15-59-54.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/observed_2025-06-25_16-23-00_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_16-15-52.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/NNpredicted_2025-06-25_13-43-55_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_13-43-41.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/LGpredicted_2025-06-25_14-38-54_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_14-32-18.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/CHpredicted_2025-06-25_13-45-02_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_13-41-02.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108all/LGpredicted_2025-06-25_11-53-12_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_11-44-47.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108all/CHpredicted_2025-06-24_23-38-44_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-24_23-36-16.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108all/NNpredicted_2025-06-25_12-08-25_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_12-08-14.csv"
obs="/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108all/observed_2025-06-24_23-38-44_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-24_23-36-16.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/observed_2025-06-25_13-43-55_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_13-43-41.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/observed_2025-06-25_16-23-00_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_16-15-52.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataHaleim/observed_2025-06-25_17-51-17_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_17-51-04.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/DataAnap/observed_2025-06-25_16-23-00_model_layers_6_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_16-15-52.jld2.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108allincl114/observed_2025-06-25_13-43-55_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_13-43-41.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108all/observed_2025-06-24_23-38-44_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-24_23-36-16.csv"
optimizer="NN"
name="108"
visualise(pred,obs,optimizer,name)
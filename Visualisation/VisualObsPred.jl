

observed="/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-06-25_00-07-50_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_00-05-22.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/NN/observed_2025-06-25_00-15-30_model_1000_layers_2_hidden_64_eta_0.001_batchsize_16_2025-06-25_00-15-22.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-06-24_23-38-44_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-24_23-36-16.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-06-02_02-11-40_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-02_02-08-55.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-05-05_01-24-19_DualOP_model_layers_6_hidden_32_K_39_etaAdam_0.05_etaDescent0.001_batchsize_16_2025-05-05_01-20-05.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-05-05_01-26-27_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-05-05_01-24-21.csv"
#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-04-30_14-35-55_DualOP_model_layers_6_hidden_32_K_39_etaAdam_0.05_etaDescent0.01_batchsize_16_2025-04-30_14-31-47.csv"#"/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/observed_2025-04-30_13-51-26_DualOP_model_layers_6_hidden_32_K_39_etaAdam_0.05_etaDescent0.01_batchsize_16_2025-04-30_13-46-22.csv"
Pred="/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Chebyshev/predicted_2025-06-25_00-07-50_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-25_00-05-22.csv"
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
    sns.set_theme(style="darkgrid")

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
    # Create output directory if needed
    # Build file paths safely
svg_path = joinpath(svg_dir, "$(optimiser)_Observed_vs_Predictions_$(name)_$(timestamp).svg")
png_path = joinpath(png_dir, "$(optimiser)_Observed_vs_Predictions_$(name)_$(timestamp).png")
# Save figures
plt.savefig(svg_path)
plt.savefig(png_path, dpi=300)
    #plt.show()
end
pred=Pred
obs=observed
visualise(pred,obs,"Adam","108ALL")
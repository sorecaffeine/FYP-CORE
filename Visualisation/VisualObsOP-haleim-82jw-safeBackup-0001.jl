using CSV, DataFrames
using PyCall
using Dates
using FilePathsBase  # Optional, but good for future compatibility

@pyimport seaborn as sns
@pyimport matplotlib.pyplot as plt

function visualise(observed, NN, KACNET, name)
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    sns.set_theme(style="whitegrid")

    # Load CSVs
    NN = CSV.read(NN, DataFrame)   
    KACNET = CSV.read(KACNET, DataFrame)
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
Observed = "/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108all/observed_2025-06-24_23-38-44_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-24_23-36-16.csv"
NN =   "/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108all/NNpredicted_2025-06-25_12-08-25_model_1000_layers_6_hidden_64_eta_0.005_batchsize_16_2025-06-25_12-08-14.csv"
KACNET   = "/home/sorecaffeine/Desktop/FYP/CODE/FYPCORE/Visualisation/Data108all/CHpredicted_2025-06-24_23-38-44_Adam_model_layers_3_hidden_32_K_39_eta_0.05_batchsize_16_2025-06-24_23-36-16.csv"
visualise(Observed, NN, KACNET, "108WW")

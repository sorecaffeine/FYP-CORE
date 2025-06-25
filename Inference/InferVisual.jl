using CSV, DataFrames
using PyCall
using Dates

@pyimport seaborn as sns
@pyimport matplotlib.pyplot as plt
using CSV, DataFrames
using PyCall
using Dates

@pyimport seaborn as sns
@pyimport matplotlib.pyplot as plt

function InferVisual(allfile::String, inferfile::String,WW,MM)
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    sns.set_theme(style="darkgrid",palette="muted")

    # Load CSVs
    df_all = CSV.read(allfile, DataFrame)
    df_infer = CSV.read(inferfile, DataFrame)

    # Extract wavelength
    wavelength_all = df_all.Wavelength
    wavelength_infer = df_infer.Wavelength

    # --- Plot all columns from `df_all` into a single plot ---
    plt.figure(figsize=(10, 6))
    for label in names(df_all)[2:end]  # Skip Wavelength
        plt.plot(wavelength_all, df_all[!, label], label=label)
    end
    plt.title("Inferred and Real Data")
    plt.xlabel("WAVELENGTH")
    plt.ylabel("IR TRANSMISSION")
    plt.legend(fontsize="small", ncol=2)
    plt.grid(true, which="both", linestyle="--", linewidth=1)
    isdir("plots") || mkpath("plots")
    plt.savefig("plots/allfile_combined_plot_$(timestamp)_$(WW)WW_$(MM)MM.png", dpi=300)
    plt.savefig("plots/allfile_combined_plot_$(timestamp)_$(WW)WW_$(MM)MM.svg")
    plt.close()

    # --- Plot infer separately (only one label expected) ---
    plt.figure(figsize=(8, 5))
    infer_labels = names(df_infer)[2:end]
    for label in infer_labels
        plt.plot(wavelength_infer, df_infer[!, label], label="Inference Curve", color="blue", linestyle="--", marker="o")
    end
    plt.title("Inference File Plot")
    plt.xlabel("Wavelength")
    plt.ylabel("IR TRANSMISSION")
    plt.legend()
    plt.grid(true, which="both", linestyle="--", linewidth=1)
    plt.savefig("plots/inferfile_plot_$(timestamp)_$(WW)WW_$(MM)MM.png", dpi=300)
    plt.savefig("plots/inferfile_plot_$(timestamp)_$(WW)WW_$(MM)MM.svg")
    plt.close()
end


include("Runners/DE.jl")

using CSV, DataFrames

function InferSave(inferdata, observeddir, para, modelfile)
    # Load data
    x1s, x2s, x1_arrays, y1_arrays = load_csv(observeddir, 170)
        
    # Ensure x1s and x2s match shape (#Files, 1)
    x1s_expanded = reshape(x1s, :, 1)  # Shape (#Files, 1)
    x2s_expanded = reshape(x2s, :, 1)  # Shape (#Files, 1)

    # Convert to GPU tensors with correct formatting
    Y = reduce(hcat, y1_arrays)'  # Shape (#Files, 170)
    Y =  Y'

    # Use original observed
    observed = reduce(hcat, y1_arrays)
    x_axis = x1_arrays[1]

    # Store predicted and observed values
    df_inferred = DataFrame(Wavelength = x_axis)  # Only predictions
    df_all = DataFrame(Wavelength = x_axis)       # Both observed and predicted
    println("inferdata size: ", size(inferdata))
    println("observed size: ", size(observed))
    println("looping over ", length(x1s), " features")
    #change this naming scheme
    for i in 1:length(x1s)
        col_header = "$(x1s[i])W_$(x2s[i])MM"  # Base name for this feature

        # 1. Store only predicted values in df_inferred
        df_inferred[!, Symbol(col_header)] = inferdata[:, i]

        # 2. Store both observed and predicted in df_all with suffixes
        df_all[!, Symbol(col_header * "_obs")] = observed[:, i]
        df_all[!, Symbol(col_header * "_pred")] = inferdata[:, i]
    end

    # Save filenames
    base_filename = splitext(modelfile)[1]
    infer = "inferred_$(para)_$(base_filename).csv"
    all = "all_$(para)_$(base_filename).csv"

    # Export to CSV
    CSV.write(infer, df_inferred)
    CSV.write(all, df_all)

    println("Saved predicted values to $infer")
    println("Saved observed and predicted values to $all")
end

using FilePathsBase
using FilePathsBase: Path, isfile, mkpath, move

function clean()
    # Define working directory and convert to Path
    base_dir = Path(pwd())

    # Define destination folders
    results_dir = joinpath(base_dir, "Results")
    model_dir = joinpath(base_dir, "Models")
    hyperparameter_dir = joinpath(base_dir, "Hyperparameters")

    # Create directories if they don't exist
    mkpath(results_dir)
    mkpath(model_dir)
    mkpath(hyperparameter_dir)

    # Loop through all files in the current directory
    for entry in readdir(base_dir)
        filepath = joinpath(base_dir, entry)

        # Skip directories
        if !isfile(filepath)
            continue
        end

        # Skip files containing "hyperparameter" in their name
        if occursin("hyperparameter", entry)
            # Move .csv files containing "hyperparameter" to Hyperparameters folder
            if endswith(entry, ".csv")
                move(filepath, joinpath(hyperparameter_dir, entry); force=true)
            end
        elseif endswith(entry, ".csv")
            # Move other .csv files to Results folder
            move(filepath, joinpath(results_dir, entry); force=true)
        elseif endswith(entry, ".jld2")
            # Move .jld2 files (models) to Model folder
            move(filepath, joinpath(model_dir, entry); force=true)
        end
    end

    println("✅ File organization complete.")
end

using CSV
using DataFrames
using Glob
using ProgressMeter

# LOADS CSV FILES AND PARSES THEM
# FORMAT: "89W_0MM", FIRST COLUMN (X AXIS), SECOND COLUMN (Y AXIS)
function load_csv(directory, n_points)
    csv_files = glob("*.csv", directory)
    
    x1s = Float64[]
    x2s = Float64[]
    x_arrays = Vector{Vector{Float64}}()
    y_arrays = Vector{Vector{Float64}}() # Changed to flat array

    println("Reading data in '", directory, "'...")

    @showprogress for file in csv_files
        try
            match_ = match(r"(\d+)W__(\d+)MM\.csv", basename(file))
            if match_ !== nothing
                push!(x1s, parse(Float64, match_.captures[1]))
                push!(x2s, parse(Float64, match_.captures[2]))

                csv_object = CSV.read(file, DataFrame; header=false)

                if size(csv_object, 1) >= n_points
                    push!(x_arrays, csv_object[:, 1][1:n_points])  # Each file remains a separate array
                    push!(y_arrays, csv_object[:, 2][1:n_points])

                else
                    println("Skipping file $(basename(file)): Less than $n_points rows available.")
                end
            else
                println("Skipping file $(basename(file)): Filename does not match expected pattern.")
            end
        catch e
            println("Error processing file $(basename(file)): ", e)
        end
    end
    println("Total x_arrays data points:", length(x_arrays))
    println("Total y_arrays data points:", length(y_arrays))

    return x1s, x2s, x_arrays, y_arrays  # Flattened arrays
end

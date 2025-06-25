using CSV, DataFrames, Glob

function compare_csvs_ignore_headers(folderpath::String)
    files = Glob.glob("*.csv", folderpath)
    n = length(files)
    println("Found $n CSV files.")

    identical_pairs = []

    for i in 1:n
        for j in i+1:n
            file1 = files[i]
            file2 = files[j]

            # Load
            df1 = CSV.read(file1, DataFrame)
            df2 = CSV.read(file2, DataFrame)

            # Take first 170 rows (even if file smaller, take whatever available)
            df1_sub = df1[1:min(170, nrow(df1)), :]
            df2_sub = df2[1:min(170, nrow(df2)), :]

            # Convert to Matrix to ignore header names
            mat1 = Matrix(df1_sub)
            mat2 = Matrix(df2_sub)

            # Match size manually by minimum
            min_rows = min(size(mat1,1), size(mat2,1))
            min_cols = min(size(mat1,2), size(mat2,2))
            mat1 = mat1[1:min_rows, 1:min_cols]
            mat2 = mat2[1:min_rows, 1:min_cols]

            # Replace missing values with something so comparison is safe
            replace_missing(x) = ifelse(ismissing(x), NaN, x)
            mat1 = map(replace_missing, mat1)
            mat2 = map(replace_missing, mat2)

            # Now safe compare
            identical = all(isapprox.(mat1, mat2; atol=1e-10))

            if identical
                push!(identical_pairs, (basename(file1), basename(file2)))
            end
        end
    end

    if isempty(identical_pairs)
        println("No identical CSV files found.")
    else
        println("Identical CSV pairs (first 170 rows compared):")
        for (f1, f2) in identical_pairs
            println("- $f1 == $f2")
        end
    end
end

# Example usage:
compare_csvs_ignore_headers("/home/sorecaffeine/Desktop/FYP/CODE/ALL TRAIN/OBSERVEDDATA/data/ir_transmission")

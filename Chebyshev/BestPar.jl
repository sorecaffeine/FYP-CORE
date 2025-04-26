folder="Hyperparameters"


using CSV
using DataFrames
using Glob

function split_csvs_into_three(folder_path::String)
    files = Glob.glob("*.csv", folder_path)

    df_adam = DataFrame()
    df_descent = DataFrame()
    df_dualop = DataFrame()

    for file_path in files
        println("Processing: ", file_path)
        df = CSV.read(file_path, DataFrame)

        lower_name = lowercase(basename(file_path))
        if occursin("adam", lower_name)
            append!(df_adam, df)
        elseif occursin("descent", lower_name)
            append!(df_descent, df)
        elseif occursin("dualop", lower_name)
            append!(df_dualop, df)
        else
            println("Skipping file (unknown type): ", file_path)
        end
    end

    return df_adam, df_descent, df_dualop
end


df_adam, df_descent, df_dualop = split_csvs_into_three(folder)
rename!(df_adam, :eta => :etaAdam)
rename!(df_descent, :eta => :etaDescent)

# Step 1: Align columns
dfs = [df_adam, df_descent, df_dualop]

# Step 2: Union all columns across the 3 dataframes
combined_df = vcat(dfs...; cols = :union)
sorted_df = sort(combined_df, :mse)
top50_df = first(sorted_df, 50)
select!(top50_df, Not([:batch_size, :predfile,:hidden]))
top50_df = top50_df[:, [:etaAdam, :etaDescent, :layers,:k,:mse,:mae,:final_loss,:elapsed_time]]

CSV.write("Top50Hyperparameters.csv", top50_df)

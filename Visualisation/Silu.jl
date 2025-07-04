using PyCall
using Dates
using FilePathsBase  # Optional, but good for future compatibility
using Plots

@pyimport seaborn as sns
@pyimport matplotlib.pyplot as plt

# Define SiLU function
silu(x) = x ./ (1 .+ exp.(-x))

function legendre(n, x)
    if n == 0
        return ones(size(x))  # P0 = 1 for all x
    elseif n == 1
        return x  # P1 = x
    else
        Pn_minus_2 = ones(size(x))  # P0 = 1 for all x
        Pn_minus_1 = x  # P1 = x
        Pn = zeros(size(x))  # Initialize Pn here to prevent the undefined variable error
        for i in 2:n
            Pn = ((2 * i - 1) * x .* Pn_minus_1 .- (i - 1) * Pn_minus_2) / i  # Recurrence relation
            Pn_minus_2, Pn_minus_1 = Pn_minus_1, Pn  # Update for next iteration
        end
        return Pn  # Return the nth Legendre polynomial
    end
end


function chebyshev(n, x)
    if n == 0
        return ones(size(x))  # T0 = 1 for all x
    elseif n == 1
        return x  # T1 = x
    else
        Tn_minus_2 = ones(size(x))  # T0 = 1 for all x
        Tn_minus_1 = x  # T1 = x
        Tn = zeros(size(x))  # Initialize Tn here to prevent undefined variable error
        for i in 2:n
            Tn = 2 * x .* Tn_minus_1 .- Tn_minus_2  # Recurrence relation
            Tn_minus_2, Tn_minus_1 = Tn_minus_1, Tn  # Update for next iteration
        end
        return Tn  # Return the nth Chebyshev polynomial
    end
end

# Visualize and save the SiLU, Legendre, and Chebyshev functions
function visualise_silu_legendre_chebyshev(name)
    timestamp = Dates.format(now(), "yyyy-mm-dd_HH-MM-SS")
    sns.set_theme(style="whitegrid")

    # Generate x values for plotting
    x = -1:0.01:1

    # Generate values for SiLU, Legendre, and Chebyshev functions
    silu_vals = silu.(x)
    
    # Set up directories for saving plots
    svg_dir = "Plots/svg"
    png_dir = "Plots/png"
    pdf_dir = "Plots/pdf"

    mkpath(svg_dir)
    mkpath(png_dir)
    mkpath(pdf_dir)

    # SiLU plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(x, silu_vals, label="SiLU", color="blue", linewidth=2)
    ax.set_title("SiLU Function")
    ax.set_xlabel("x")
    ax.set_ylabel("SiLU(x)")
    ax.grid(true, which="both", linestyle="--", linewidth=1)
    ax.legend()

    svg_path = joinpath(svg_dir, "SiLU_$(name)_$(timestamp).svg")
    png_path = joinpath(png_dir, "SiLU_$(name)_$(timestamp).png")
    pdf_path = joinpath(pdf_dir, "SiLU_$(name)_$(timestamp).pdf")
    plt.savefig(svg_path)
    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path)
    plt.clf()  # Clear the figure after saving

    # Legendre plot (up to degree 5)
    fig, ax = plt.subplots(figsize=(6, 4))
    for i in 0:6
        ax.plot(x, legendre(i, x), label="Legendre P$i", linewidth=2)
    end
    ax.set_title("Legendre Polynomials")
    ax.set_xlabel("x")
    ax.set_ylabel("P_n(x)")
    ax.legend(fontsize=8)
    ax.grid(true, which="both", linestyle="--", linewidth=1)

    svg_path = joinpath(svg_dir, "Legendre_$(name)_$(timestamp).svg")
    png_path = joinpath(png_dir, "Legendre_$(name)_$(timestamp).png")
    pdf_path = joinpath(pdf_dir, "Legendre_$(name)_$(timestamp).pdf")
    plt.savefig(svg_path)
    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path)
    plt.clf()  # Clear the figure after saving

    # Chebyshev plot (up to degree 5)
    fig, ax = plt.subplots(figsize=(6, 4))
    for i in 0:6
        ax.plot(x, chebyshev(i, x), label="Chebyshev T$i", linewidth=2)
    end
    ax.set_title("Chebyshev Polynomials")
    ax.set_xlabel("x")
    ax.set_ylabel("T_n(x)")
    ax.legend(fontsize=8)
    ax.grid(true, which="both", linestyle="--", linewidth=1)

    svg_path = joinpath(svg_dir, "Chebyshev_$(name)_$(timestamp).svg")
    png_path = joinpath(png_dir, "Chebyshev_$(name)_$(timestamp).png")
    pdf_path = joinpath(pdf_dir, "Chebyshev_$(name)_$(timestamp).pdf")
    plt.savefig(svg_path)
    plt.savefig(png_path, dpi=300)
    plt.savefig(pdf_path)
    plt.clf()  # Clear the figure after saving
end

# Call function to visualize
visualise_silu_legendre_chebyshev("Test")

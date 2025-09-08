import matplotlib.pyplot as plt
import pandas as pd

def plot_water_rattle(data: pd.DataFrame):
    plt.figure(figsize=(10, 6))
    for col in data.columns:
        plt.plot(data.index, data[col], label=col)
    plt.xlabel("Rattle Size")
    plt.ylabel("Unique Structures")
    plt.title("Water Rattle Benchmark Results")
    plt.legend()
    plt.show()
    plt.savefig("water_rattle_benchmark_results.png")

def plot_lj38(data: pd.DataFrame):
    plt.figure(figsize=(10, 6))
    for col in data.columns:
        plt.plot(data.index, data[col], label=col)
    plt.axhline(y=100, color='r', linestyle='--', label='Actual Unique Structures')
    plt.xlabel("Relative Tolerance")
    plt.ylabel("Unique Structures")
    plt.title("LJ38 Benchmark Results")
    plt.legend()
    plt.show()
    plt.savefig("lj38_benchmark_results.png")
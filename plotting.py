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
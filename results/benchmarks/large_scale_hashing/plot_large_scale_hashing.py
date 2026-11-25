"""Plot for the large-scale hashing benchmark: ``output/large_scale_hashing.png`` (time to add a vector, average time per
vector within / beyond MH's RAM limit, and memory, against the number of vectors, with where in-memory MH ran out of
memory)."""

from pathlib import Path

from run_large_scale_hashing import MEMORY_MAX_GB, OUTPUT_DIR

from soft_hashing_benchmarking.plotting.large_scale_hashing import plot_large_scale_hashing


def main(output_dir: Path = OUTPUT_DIR, memory_max_gb: float | None = MEMORY_MAX_GB) -> None:
    print(f"Wrote {plot_large_scale_hashing(output_dir, memory_max_gb)}")


if __name__ == "__main__":
    main()

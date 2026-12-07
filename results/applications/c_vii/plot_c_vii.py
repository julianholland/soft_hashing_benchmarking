"""C-VII tolerance probes: one panel per DDA (Single Hashing, Multi Hashing, Distance Matrix; lines in the SH/MH/DM
palette colours), one line per global descriptor (line style, one shared key), structures removed per sweep step
against relative tolerance (tolerance / the pair's sweep maximum, where under 5% of structures are unique). Reads
``output/tolerances.csv`` and the sweep CSVs it lists; writes ``output/c_vii_tolerance_probe.png``."""

from pathlib import Path

from run_c_vii import OUTPUT_DIR

from soft_hashing_benchmarking.plotting.c_vii import plot_c_vii


def main(output_dir: Path = OUTPUT_DIR) -> Path:
    return plot_c_vii(output_dir)


if __name__ == "__main__":
    print(main())

"""Bundle the paper into a self-contained zip: soft_hashing_paper_<YYYY-MM-DD>.zip (next to this script).

The zip holds main.tex, SI.tex, references.bib, the achemso class/style, only the figures the two documents use
(``../results/...`` figures are copied into ``images/`` and their paths rewritten in the zipped .tex copies), and
main.pdf / SI.pdf compiled from exactly those files. The build runs in a temporary folder, so it never races
LaTeX Workshop's auto-build or touches the files here. A zip from the same date is overwritten.

Usage:  python3 make_paper_zip.py [--no-pdf]
"""

import argparse
import datetime
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = ["main.tex", "SI.tex"]
EXTRA = ["references.bib"]
TEX_FILES = ["achemso.cls", "achemso.bst"]  # standard TeX Live files, shipped as a fallback
FOLDER = "soft_hashing_paper"
GRAPHIC = re.compile(r"(\\includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}")


def bundled_name(path: str) -> str:
    """Where a figure goes inside the bundle (``images/...``, results figures flattened to one unique name)."""
    if path.startswith("../results/"):
        return "images/" + path[len("../results/"):].replace("output/", "").replace("/", "_")
    return path if path.startswith("images/") else "images/" + path


def copy_document(name: str, dest: Path) -> None:
    """Copy one .tex file with its figures; commented lines are left as they are."""
    lines = []
    for line in (HERE / name).read_text().split("\n"):
        if not line.lstrip().startswith("%"):

            def rewrite(match):
                path = match.group(2)
                source = HERE / path if (HERE / path).exists() else HERE / "images" / path
                if not source.exists():
                    sys.exit(f"{name}: figure {path} not found")
                target = bundled_name(path)
                (dest / target).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest / target)
                return f"{match.group(1)}{{{target}}}"

            line = GRAPHIC.sub(rewrite, line)
        lines.append(line)
    (dest / name).write_text("\n".join(lines))


def kpsewhich(name: str) -> Path:
    out = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
    if not out:
        sys.exit(f"kpsewhich could not find {name}")
    return Path(out)


def build(folder: Path) -> None:
    """SI and main read each other's cross-references (xr), so build them in turns."""

    def run(*cmd):
        subprocess.run(cmd, cwd=folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for _ in range(2):
        for doc in ("SI", "main"):
            run("pdflatex", "-interaction=nonstopmode", f"{doc}.tex")
            run("bibtex", doc)
    for doc in ("SI", "main", "SI"):
        run("pdflatex", "-interaction=nonstopmode", f"{doc}.tex")
    problems = []
    for doc in ("main", "SI"):
        log = (folder / f"{doc}.log").read_text(errors="replace")
        problems += [f"{doc}: {line}" for line in log.splitlines()
                     if line.startswith("!") or "undefined" in line or "not found" in line]
        if not (folder / f"{doc}.pdf").exists():
            problems.append(f"{doc}.pdf was not produced")
    if problems:
        print("Build problems (zip still written):", *sorted(set(problems)), sep="\n  ")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-pdf", action="store_true", help="skip compiling and leave the PDFs out")
    args = parser.parse_args()

    zip_path = HERE / f"{FOLDER}_{datetime.date.today().isoformat()}.zip"
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / FOLDER
        (bundle / "images").mkdir(parents=True)
        for doc in DOCS:
            copy_document(doc, bundle)
        for name in EXTRA:
            shutil.copy2(HERE / name, bundle)
        for name in TEX_FILES:
            shutil.copy2(kpsewhich(name), bundle)
        files = sorted(p for p in bundle.rglob("*") if p.is_file())

        if not args.no_pdf:
            build_dir = Path(tmp) / "build"
            shutil.copytree(bundle, build_dir)
            build(build_dir)
            for doc in ("main.pdf", "SI.pdf"):
                if (build_dir / doc).exists():
                    shutil.copy2(build_dir / doc, bundle / doc)
                    files.append(bundle / doc)

        zip_path.unlink(missing_ok=True)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for path in files:
                zf.write(path, path.relative_to(bundle.parent))
    print(f"Wrote {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB, {len(files)} files)")


if __name__ == "__main__":
    main()

# List all available recipes
default:
    @just --list

# Run all quality gates (lint, format, types, import contracts, tests)
check-all: lint format-check type-check lint-imports test

# Run the pytest suite with coverage
test:
    pytest

# Lint with ruff, applying safe fixes
lint:
    ruff check . --fix

# Check formatting without changing files
format-check:
    ruff format --check .

# Format all files with ruff
format:
    ruff format .

# Type-check the package with mypy
type-check:
    mypy src/

# Check the package layering contracts in .importlinter
lint-imports:
    lint-imports

# Remove caches, build artefacts and coverage reports, repo-wide
clean:
    rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov dist build src/*.egg-info coverage.xml
    find . -name .git -prune -o -type d -name "__pycache__" -exec rm -rf {} +
    find . -name .git -prune -o -type d -name ".ipynb_checkpoints" -exec rm -rf {} +
    find . -name .git -prune -o -type f -name "*.py[co]" -exec rm -f {} +

# Build the manuscript in docs/write-up (local-only, gitignored)
latex-build:
    cd docs/write-up && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
    just latex-clean

# Remove LaTeX build artefacts from docs/write-up
latex-clean:
    cd docs/write-up && rm -f *.aux *.log *.bbl *.blg *.out *.toc *.fls *.fdb_latexmk texput.pdf

# Delete local branches already merged into main (never main or dev)
git-clean-merged:
    git branch --merged main --format='%(refname:short)' | grep -vxE 'main|dev' | xargs -r -n1 git branch -d

# Drop remote-tracking refs for branches deleted on origin
git-prune:
    git fetch --prune

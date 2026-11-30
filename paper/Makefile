# Build and verify the Computers & Security submission manuscript.
# `make verify` runs the full Python validation suite (no TeX required).
# `make pdf` additionally compiles main.pdf when a TeX toolchain exists.

PYTHON ?= ../venv/bin/python
ifeq ($(wildcard $(PYTHON)),)
PYTHON := python3
endif

.PHONY: verify pdf clean

verify:
	$(PYTHON) ../scripts/verify_paper_build.py

pdf: verify
	@if command -v pdflatex >/dev/null 2>&1; then \
		pdflatex -interaction=nonstopmode main.tex && \
		bibtex main && \
		pdflatex -interaction=nonstopmode main.tex && \
		pdflatex -interaction=nonstopmode main.tex; \
	elif command -v tectonic >/dev/null 2>&1; then \
		tectonic main.tex; \
	else \
		echo "No TeX toolchain (pdflatex/tectonic) found: Python validation only."; \
	fi

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf

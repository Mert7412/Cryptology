.PHONY: test benchmark experiment figures report serve clean all

PYTHON := python3

test:
	$(PYTHON) -m unittest discover -s tests -v

benchmark:
	$(PYTHON) -m entropylab benchmark

experiment:
	$(PYTHON) -m entropylab experiment --streams 100 --bits 1048576 --out results

figures:
	$(PYTHON) -m entropylab figures --results results/experiment_results.json --report-dir report

report:
	cd report && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

serve:
	$(PYTHON) -m entropylab serve --host 127.0.0.1 --port 8080

all: test experiment figures report

clean:
	rm -f report/*.aux report/*.bbl report/*.blg report/*.log report/*.out report/*.toc

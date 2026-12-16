PYTHON ?= python3

.PHONY: run validate test clean all

all: run validate test

run:
	$(PYTHON) main.py

validate:
	$(PYTHON) validate.py

test:
	$(PYTHON) -m unittest -v

clean:
	rm -f retrieval_results.json answers_draft.json answers.json validation_report.json final_responses.json run_summary.md

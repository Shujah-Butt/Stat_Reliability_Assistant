# Stat Reliability Assistant (`MSDS26057`)

A reliability-aware statistical analysis engine for tabular data built for the **Tools & Techniques** term project at **Information Technology University (ITU), Lahore** (Option 2: AI-Based Data Science Tool).

Rather than relying on fluent natural-language guesses alone, the project pairs schema and data-quality profiling, study-design clarification gates, statistical assumption checks, effect sizes and confidence intervals, sandboxed Python code verification, and causal-language guardrails.

- **Repository:** [https://github.com/Shujah-Butt/Stat_Reliability_Assistant](https://github.com/Shujah-Butt/Stat_Reliability_Assistant)[cite: 4]
- **Status:** Core engine, unit tests, sample dataset generator, and CLI sample runner implemented, verified (`pytest -v`), and published to `main`.

## Project Structure

```text
Stat_Reliability_Assistant/
├── .gitignore
├── README.md
├── pyproject.toml
├── requirements.txt
├── run_sample.py
├── sample_data/
│   ├── generate_sample.py
│   └── sample_tabular_data.csv
├── src/
│   ├── __init__.py
│   ├── profiler.py
│   ├── clarifier.py
│   ├── assumptions.py
│   ├── stats_engine.py
│   ├── verifier.py
│   ├── reporter.py
│   └── pipeline.py
└── tests/
    └── test_core_engine.py

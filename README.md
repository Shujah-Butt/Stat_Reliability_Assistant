# Stat Reliability Assistant (`MSDS26057`)

A reliability-aware statistical analysis engine for tabular data built for the **Tools & Techniques** term project at **Information Technology University (ITU), Lahore** (Option 2: AI-Based Data Science Tool).

Rather than relying on fluent natural-language guesses alone, the project pairs schema and data-quality profiling, study-design clarification gates, statistical assumption checks, effect sizes and confidence intervals, sandboxed Python code verification, and causal-language guardrails.

- **Repository:** [https://github.com/Shujah-Butt/Stat_Reliability_Assistant](https://github.com/Shujah-Butt/Stat_Reliability_Assistant)[cite: 4]
- **Status:** Core engine, unit tests, sample dataset generator, and CLI sample runner implemented, verified (`pytest -v`), and published to `main`.

## Project Structure

```text
Stat_Reliability_Assistant/
├── .vscode/
│   ├── settings.json
├── sample_data/
│   ├── generate_sample.py
│   └── sample_tabular_data.csv
├── src/
│   ├── __init__.py
│   ├── assumptions.py
│   ├── clarifier.py
│   ├── pipeline.py
│   ├── profiler.py
│   ├── reporter.py
│   ├── stats_engine.py
│   └── verifier.py
├── tests/
    └── test_core_engine.py
├── .gitignore
├── app.py
├── README.md
├── pyproject.toml
├── requirements.txt
├── run_sample.py
```

## Setup & Installation
Clone the repository, create a virtual environment, and install the required packages:
git clone [https://github.com/Shujah-Butt/Stat_Reliability_Assistant.git](https://github.com/Shujah-Butt/Stat_Reliability_Assistant.git)
cd Stat_Reliability_Assistant
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Running Tests & Samples
Run the unit test suite:
```bash
pytest -v
```

Run the standalone pipeline demo:

```bash
python -m src.pipeline
```


Generate the sample dataset (60 rows, 7 cols) and run all three sample analyses (`independent_t-test`,`paired`, and `chi_square`):
```bash
python sample_data/generate_sample.py
python run_sample.py
```

Launch the interactive localhost Streamlit app (http://localhost:8501):

```bash
python -m streamlit run app.py
```

### Push the Updated `README.md` to GitHub

After saving `README.md`, run these three commands in your VS Code terminal:

```bash
git add README.md
git commit -m "Update README with clone, setup, test, and sample run instructions"
git push
```


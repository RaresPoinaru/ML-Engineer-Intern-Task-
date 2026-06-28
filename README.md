# Veridion ML Internship Task - Company Qualification

This repository contains the solution for the ML engineer Intern challenge. 

## Structure
* `solution.py`: The main pipeline code.
* `WRITEUP.md`: Detailed architecture, tradeoffs, error analysis, and scaling thoughts.
* `requirements.txt`: Project dependencies.
* `companies.jsonl`: The raw company database used as the input dataset.

## How to run
1. Install the requirements:
   `pip install -r requirements.txt`
2. Set your Groq API key in your environment variables, or paste it directly in `solution.py` where indicated.
3. Run the script:
   `python solution.py`

The script will process the predefined queries and output the results into a file named `qualified_companies.json`.
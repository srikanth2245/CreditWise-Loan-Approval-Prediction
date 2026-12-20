# CreditWise

Explore historical loan approval labels with a logistic regression model and a Streamlit form. Use fictional inputs only. This educational project does not assess repayment risk or establish eligibility for credit.

## Run locally
Use Python 3.12 in the extracted project folder.
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
The app trains on first launch and caches the pipeline. Run model.py separately to print the metrics.

## Experiment
Of 1,000 rows, 50 lack a target. The remaining 652 No and 298 Yes labels are split by class proportion with seed 42. Nine financial inputs exclude identifiers and demographic fields. Median imputation and standard scaling are fitted on the 760 training rows only.

On 190 test rows the classifier got 167 correct versus 130 for always predicting No. It identified 45 of 60 Yes cases and incorrectly predicted Yes for 8 No cases. Precision 84.9%, recall 75.0%, F1 79.6%. These results describe one split. Fairness and calibration have not been validated.

## Files
- app.py runs the interactive demo.
- model.py contains the evaluated pipeline.
- original_analysis.ipynb preserves the original exploratory code with outputs cleared. It fills missing targets and preprocesses before splitting, so use model.py for reported results.
- loan_approval_data.csv is supplied for local use. Verify the source and permission before redistribution. It is excluded by .gitignore for local Git use. Browser uploads require manually omitting the CSV.

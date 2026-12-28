# Workflow

## Rebuild and verify

From the root, activate the environment described in the README.

```bash
python train.py
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

Training writes model/campaign.joblib and model/campaign.json. Review both together. The report includes the SHA-256 of Notebook/data/kickstarter_raw.csv, cohort sizes, validation results, confusion matrices and category accuracy. Rows in a matrix are actual failure then success. Columns are predicted failure then success.

The input is the repository's existing Kickstarter 2018 export covering 2009–2017 launches. Notebook 01 records the comparison with the earlier 2016 file. The original distribution license is not established here. Check provenance before further redistribution.

## Notebook route

Install `python -m pip install -r requirements-dev.txt`, then start `python -m jupyter lab`. Use the Notebook directory as the kernel working directory.

- 01–04 preserve the original exploratory random split, title analysis, structured preprocessing and fusion. The optional 2016 export belongs at raw_dataset/ks-projects-201612.csv. Re-executing these historical notebooks rewrites baseline plots and artifacts. Their duration and USD definitions differ from the app.
- 05 calls the production training code directly from the tracked raw export. You may start here. It replaces the model bundle.
- 06 reads the saved report, compares thresholds and shows learned coefficients.
- 07 scores a sample and compares goals using the app's prediction function.

## Release

Run the tests before pushing. The GitHub workflow repeats them on Ubuntu with Python 3.11. Streamlit Community Cloud uses abhi-7-7/Predictive-Sales-Analytics-Engine, branch main, file app.py and root requirements.txt. Local training uses Python 3.11. Cloud uses Python 3.14 and a separate NumPy wheel. CI checks both runtimes. No secrets are needed. Verify a country change, an empty title and the performance tab after deployment. To roll back, revert the relevant code and matching model together, rerun tests and push the revert.

# Predictive Sales Analytics Engine

[Open the live campaign planner](https://predicteranalyst.streamlit.app/)

**Kickstarter campaign success prediction** · Explore a campaign idea, compare three funding goals and see how the model performed on historical launches.

The prediction is whether a campaign reached its funding goal. The data contains no sales volume or revenue target.

## Project layout

| Location | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit planner and performance dashboard |
| [campaign.py](campaign.py) | Shared feature preparation and prediction |
| [train.py](train.py) | Chronological training, threshold selection and evaluation |
| [data/](data/) | Original Kickstarter CSV used for training |
| [notebooks/](notebooks/) | 01–04 explore the data. 05–07 train, evaluate and predict. |
| [model/](model/) | Deployed model bundle and evaluation report |
| [tests/](tests/) | Automated checks for the model and app |
| [docs/](docs/) | Architecture, decisions and workflow |

## Run locally

Use Python 3.11 from the project root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Enter a title, choose a category and country, then enter the goal in the displayed currency. The results update automatically. The three estimates vary only the goal.

## Results on 43,419 launches in 2017

| Model | Average precision | Success F1 |
|---|---:|---:|
| Majority baseline | 0.4252 | 0.0000 |
| Title only | 0.5974 | 0.6169 |
| Structured only | 0.6539 | 0.6577 |
| Combined | 0.6885 | 0.6715 |

The combined classifier flags scores of at least 0.2736 (rounded). It caught 83.1% of successful campaigns. Of those flagged, 56.3% actually succeeded. Accuracy was 65.4%. The score is uncalibrated. Canceled and unresolved projects are excluded, and recent campaigns may behave differently.

Read the [architecture and decisions](docs/ARCHITECTURE.md), [workflow](docs/WORKFLOW.md) and [machine-readable evaluation](model/campaign.json).

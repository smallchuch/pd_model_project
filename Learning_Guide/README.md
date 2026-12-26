# Learning Guide

A path to understanding this repo well enough to explain any modelling decision in it and find your way to the code behind it.

| File | Use it for |
|---|---|
| `README.md` | How to work, the running order, Copilot prompts, a starter snippet |
| [`questions_and_challenges.md`](questions_and_challenges.md) | 16 modules (0 to 15), each with concepts to learn, questions to answer and challenges to do, then capstones |
| [`answer_key.md`](answer_key.md) | Answers with the real numbers from this repo. Look after you have tried |

## How to work through a module

1. **Read** the files listed under "Where to look".
2. **Explain** each concept out loud or in writing, in one or two sentences, without notes. If you can't, ask Copilot about that one.
3. **Answer** the questions from the code and notebooks, not from memory.
4. **Do** the challenges. Predict the result before you run anything, the same habit as the notebooks' Explanation / Observation / Decision notes.
5. **Check** the answer key and tick the module off below.

Items marked ⭐ are the core. If time is short, do only those.

## Running order

| Session | Modules | You can then |
|---|---|---|
| 1 | 0 Orientation, 1 Credit risk and the target | Describe the project and find any file |
| 2 | 2 Data quality, 3 Splits and leakage | Defend how the data was prepared |
| 3 | 4 Binning, WOE and IV | Calculate WOE and IV by hand |
| 4 | 5 Feature selection, 6 Logistic regression | Score an applicant by hand |
| 5 | 7 Evaluation | Explain Gini, KS, rank ordering and calibration |
| 6 | 8 LightGBM, 9 Champion vs challenger | Defend keeping the scorecard |
| 7 | 10 Grades and cut-offs | Turn a PD into a lending discussion |
| 8 | 11 App code path, 12 Registry and deployment | Trace a click through every function |
| 9 | 13 Testing, 14 Shared library and decks | Change code safely |
| 10 | 15 Limitations and monitoring, capstones | Handle a model validator's questions |

In a hurry to navigate the code? Do modules 0, 11, 12 and 13 first, then come back to the modelling.

## Setup

Python 3.12, from the repo root:

```bash
pip install -r requirements.txt
cd 05_Applicant_PD_Dashboard
streamlit run pd_app/app.py
```

**What works without the Kaggle data.** The repo includes the WOE-encoded frames, the fitted bins and both models, so most challenges run on a fresh clone. The raw frames (`train_raw.parquet`, `test_raw.parquet`) are not included. Challenges that need them are marked **[raw data]**; see sections 2 and 9 of the main README to create them.

Run this from the repo root, in a scratch notebook or Python session. Later challenges assume it:

```python
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path.cwd()                       # must be the repo root
sys.path.insert(0, str(ROOT / "05_Applicant_PD_Dashboard" / "pd_app"))
sys.path.insert(0, str(ROOT / "lib"))
import registry, scorecard, shared_stage as ss

INPUTS = ROOT / "02_PD_Model_Development" / "inputs"
train = pd.read_parquet(INPUTS / "train_woe.parquet")
test = pd.read_parquet(INPUTS / "test_woe.parquet")

meta, bp, model = scorecard.load_model()
features = meta["features"]             # the 12 model features
pd_test = model.predict_proba(test[features])[:, 1]
print(2 * roc_auc_score(test["TARGET"], pd_test) - 1)   # 0.4926

personas = json.loads((ROOT / "04_Final_Results_and_Reccomendations" / "personas.json").read_text(encoding="utf-8"))["personas"]
form = personas[2]["form"]              # The Thin-Margin Earner, used in many challenges
print(scorecard.score(ss.engineer(form))["pd"])         # 0.0803
```

## Using Copilot as a tutor

Attach the files a module lists before you ask, so answers come from this repo rather than general knowledge. In VS Code chat, type `#` and pick the file. If your version has an Ask mode, use it while learning, so Copilot explains instead of editing.

**Tutor**

> Act as my tutor for module [N] in the attached questions_and_challenges.md. Ask me one question at a time and wait for my answer. Tell me what I got right, what is missing, and which file and function shows it. Don't give the answer until I have tried twice. Don't edit any files.

**Explain code**

> Explain the function [name] in the attached file to someone who knows basic Python. Cover what goes in, what comes out, what could go wrong, and who calls it. Then ask me to predict its output for one example.

**Explain a concept**

> Explain [concept] in three steps: plain English, a tiny worked example with numbers, then where this repo uses it. Quote the line you are relying on.

**Mock validator**

> You are a sceptical credit model validator. Using the attached notebook, challenge me on [module topic] with five questions, hardest last. Score each answer out of 5 and say what a stronger answer would include.

Two cautions:

- **Check numbers against the code or a saved output.** Copilot can be confidently wrong, and some written notes in notebook 02 are out of date (challenge C7.6).
- **Copilot may not see a notebook's saved outputs or images.** If an answer depends on one, paste it in.

## Progress

- [ ] 0 Orientation
- [ ] 1 Credit risk and the target
- [ ] 2 Data quality and EDA
- [ ] 3 Splits and leakage
- [ ] 4 Binning, WOE and IV
- [ ] 5 Feature selection and collinearity
- [ ] 6 Logistic regression
- [ ] 7 Evaluation
- [ ] 8 LightGBM
- [ ] 9 Champion vs challenger
- [ ] 10 Risk grades and cut-offs
- [ ] 11 App code path
- [ ] 12 Registry, saved models and deployment
- [ ] 13 Testing
- [ ] 14 Shared library, notebooks and decks
- [ ] 15 Limitations, fairness and monitoring
- [ ] Capstones

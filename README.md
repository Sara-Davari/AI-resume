# ResumeLens — AI Resume Screening

ResumeLens is a small machine-learning project I built to explore how resume-related information can be used in a classification task.

The idea is straightforward: enter a few structured details about a candidate, and the app uses a Support Vector Classifier (SVC) to predict whether a profile matches the **“shortlisted”** examples in the dataset. I also made a simple Streamlit interface so the model can be used without having to open and run the notebook.

This is a learning project, not a real recruitment product. The prediction only reflects patterns learned from the supplied dataset; it should not be treated as a judgement of someone's suitability for a job, however I plan to improve and expand it into a reliable app in the near future.

## What it includes

- A Jupyter notebook with the original data exploration and SVC experiment.
- A Streamlit app for entering candidate features and viewing the model output.
- A training script that builds the preprocessing and model pipeline, searches over SVC parameters, and saves the best fitted pipeline.
- A Windows batch file that sets up the environment and starts the app.

## Features used by the model

The dataset has 30,000 rows and seven columns. Six columns are used as model inputs:

| Feature | What it represents |
| --- | --- |
| `years_experience` | Years of experience |
| `skills_match_score` | Skills match score |
| `education_level` | Education category |
| `project_count` | Number of projects |
| `resume_length` | Resume length |
| `github_activity` | GitHub activity |

The target column is `shortlisted`, with `Yes` and `No` labels.

## How it works

The project uses a scikit-learn `Pipeline` and `ColumnTransformer` to keep preprocessing and model training together.

- Numerical features are scaled with `StandardScaler`.
- `education_level` is converted into numerical features with `OneHotEncoder`.
- The classifier is an SVC with probability estimates enabled.
- `GridSearchCV` tests different values of `C` and two kernels (`linear` and `rbf`) using five-fold cross-validation.

Keeping preprocessing inside the pipeline helps ensure that the transformations are fitted as part of each cross-validation training fold.

The probability shown in the app is the SVC's estimated probability for the `Yes` class. It is not a measure of certainty, and it has not been validated as a real-world hiring probability.

## Run it on Windows

You will need **Python 3.10 or newer** installed. During Python setup, make sure the option to add Python to PATH is enabled.

1. Download or clone this repository.
2. Extract the project if you downloaded it as a ZIP.
3. Open the project folder.
4. Double-click `RUN_RESUMELENS.bat`.

On the first run, the batch file will:

1. Create a local virtual environment in `.venv`.
2. Install the packages listed in `requirements.txt`.
3. Train the model and save it as `resume_screening_model.joblib`.
4. Start the Streamlit app.

An internet connection is needed on the first run so pip can install the dependencies. Once the environment and model have been created, the batch file reuses them on later launches.

The app normally opens at:

`http://localhost:8501`

Keep the terminal window open while using the app. To stop it, press `Ctrl+C` in that window.

### Run manually (optional)

If you prefer to use the terminal instead of the batch file:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Project structure

```text
AI_Resume_Screening/
├── app.py
├── train_model.py
├── RUN_RESUMELENS.bat
├── requirements.txt
├── README.md
├── START_HERE.txt
├── data/
│   └── ai_resume_screening.csv
└── notebooks/
    └── AI_resume.ipynb
```

The trained model file (`resume_screening_model.joblib`) is generated locally the first time the app is run. It is intentionally excluded from Git with `.gitignore`; the training script can recreate it from the dataset.

## A few limitations worth mentioning

- The model learns from the dataset provided with this project. Its predictions depend on the quality, balance, and representativeness of that data.
- The dataset's real-world provenance and representativeness have not been independently established here.
- Features such as education, experience, and GitHub activity can reflect unequal access to opportunities and may introduce unfair outcomes.
- The model has not been tested or validated for recruitment decisions.
- Please do not enter real applicants' personal or sensitive information.

For those reasons, ResumeLens is intended for experimentation and demonstration only. It should not be used to screen, rank, reject, or select real candidates.

## Tools and libraries

- Python
- Pandas
- scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

---

Thanks for taking a look at the project. Feel free to explore the notebook, run the app, or use it as a starting point for experimenting with other classification models.

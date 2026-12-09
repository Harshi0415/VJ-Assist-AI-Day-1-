# Day 1: Day 1 - Build the Foundation for Smart Support Ticket Classifier API

SOLUTION :
VJ Assist AI is a smart support ticket classifier API developed using python and FastAPI.It is designed to help support team manage customer support requests efficiently.
For Day-1 ,I developed the backend foundation of the application.The project uses a CSV dataset containing 25 realistic customer support tickets related to web applications,CRMsystems,
mobile applications and cloud platforms.
The aplications loads the tickets dataset using pandas and provides REST API endpoints to retieve ticket information.

Technologies Used : Python3,Fast API,Uvicorn,Pandas,Pydantic,CSV
Project Structure : VJ-Assist-AI/
                    |
                    |--app/main.py
                    |
                    |--data/tickets.CSV
                    |
                    |--requirements.tx
                    |
                    |--README.md

Features Implemented:
Created a FastAPI application named VJ Assist AI API.
Prepared a CSV dataset containing 25 realistic customer support tickets.
Loaded the dataset using Pandas.
Created a Pydantic model to validate ticket response fields.
Implemented a health check endpoint to verify API status and total loaded tickets.
Implemented an endpoint to retrieve all support tickets.
Implemented an endpoint to retrieve an individual ticket using its ticket ID.
Added HTTP 404 error handling when a ticket is not found.

Test Case1 :Health check
Endpoint :/health
Result : API returns a running status and confirms that 25 tickets are loaded.
status:passed

Test Case2:Retrieve All tickets
Endpoint:/tickets
Result : returns all 25 support tickets records in JSON format
status:passed

Test Case3:Retrieve a Single Ticket
Endpoint:/tickets/TKT001
Result : returns the corresponding ticket details.
status:passed

Test Case 4: Invalid Ticket ID
Endpoint: /tickets/TKT999
Result: Returns HTTP 404 with the message "Ticket not found".
status: passed.

All four test cases were executed successfully. The API returned the expected JSON responses and handled invalid ticket IDs correctly.
The Day 1 backend foundation is completed successfully and is ready for further development.

## Day 2 – Data Ingestion and Ticket Preprocessing Pipeline
### Overview
On Day 2, the VJ Assist AI project was extended with a data ingestion and preprocessing pipeline. The objective was to read raw customer support tickets, clean and standardize the text, handle missing values, extract useful features, and prepare structured data for machine learning.
### Objectives
- Load raw support ticket data from a CSV file using Pandas.
- Validate the dataset for required columns.
- Clean and normalize ticket subjects and descriptions.
- Handle missing and invalid values.
- Combine subject and description into a single `model_text` field.
- Generate additional features for machine learning.
- Save the processed dataset as a CSV file.
- Create a FastAPI endpoint to preview processed tickets.
### Project Structure
```text
VJ-Assist-AI/
│
├── app/
│   ├── __init__.py
│   └── main.py
│
├── data/
│   ├── tickets.csv
│   ├── raw_tickets.csv
│   └── processed_tickets.csv
│
├── models/
├── utils/
│
├── preprocess.py
├── app.py
├── test_raw_data.py
├── test_processed_data.py
├── requirements.txt
└── README.md
```

### Dataset Details
**Input:** `data/raw_tickets.csv`
The raw dataset contains 32 support ticket records with the following columns:
- `ticket_id`
- `subject`
- `description`
- `priority`
- `channel`
- `category`

### Data Preprocessing Steps
1. **Data Loading:** Loaded the raw CSV dataset using Pandas.
2. **Column Validation:** Checked whether all required columns were present.
3. **Text Cleaning:** Converted text to lowercase, removed special characters, trimmed whitespace, and normalized spaces.
4. **Missing Value Handling:**
   - Missing priority → `medium`
   - Missing channel → `portal`
   - Missing category → `uncategorized`
   - Missing subject and description → removed the record if both were empty.
5. **Text Combination:** Combined the cleaned subject and description into `model_text`.
6. **Feature Engineering:** Generated the following features:
   - `text_length`: Number of characters in the combined text.
   - `word_count`: Number of words in the combined text.
   - `has_urgent_words`: Identifies whether the ticket contains words such as urgent, asap, down, error, failed, or issue.
### Output Dataset
**Output:** `data/processed_tickets.csv`
The processed dataset contains 31 records and 10 columns.
| Metric | Result |
|---|---:|
| Original records | 32 |
| Processed records | 31 |
| Removed records | 1 |
| Total columns | 10 |
| Missing model_text values | 0 |
### FastAPI Endpoint
Created a GET endpoint:
`GET /tickets/preview`
**Purpose:** Returns the first 10 records from the processed ticket dataset in JSON format.
To run the Day 2 API:
```bash
python preprocess.py
uvicorn app:app --reload --port 8001
```
Open the API documentation:  http://127.0.0.1:8001/docs
### Testing
The following test scripts were used:
- `test_raw_data.py` – Validates the raw dataset and checks missing values.
- `test_processed_data.py` – Verifies the processed dataset, generated features, and missing values.
**Verified preprocessing results:**
- 32 raw records successfully loaded.
- 1 record removed because both subject and description were empty.
- 31 processed records generated.
- No missing values in `model_text` or the generated feature columns.
### Technologies Used
- Python
- Pandas
- Regular Expressions (Regex)
- FastAPI
- Pydantic
- Uvicorn
- CSV
### Day 2 Outcome
Successfully implemented a modular data ingestion and preprocessing pipeline that transforms raw support tickets into structured, machine-learning-ready data.
The processed dataset will serve as the input for the machine learning model development phase.
**Status:** Day 2 – Data Preprocessing Implementation Completed.


## Day 3 – Baseline ML Training and Prediction
### Overview
Implemented a baseline machine learning system to automatically classify customer support tickets using historical ticket data generated during Day 2.
### Machine Learning Approach
- **Feature extraction:** TF-IDF Vectorizer
- **Classification algorithm:** Logistic Regression
- **Target variable:** Ticket category
- **Input feature:** `model_text`
- **Evaluation:** Accuracy, Precision, Recall and F1-score
- **Model persistence:** Joblib
- 
### Training Results
| Metric | Result 
| Total processed tickets | 31 |
| Training records | 23 |
| Testing records | 8 |
| Baseline accuracy | 62.5% |

Note: The dataset is small, so the evaluation metrics are preliminary and should not be considered representative of production performance.

### Model Artifacts

- `artifacts/trained_model.pkl`
- `artifacts/vectorizer.pkl`

### Prediction API
**Endpoint:** `POST /predict`
Example request:
```json
{
  "text": "I was charged twice for my monthly subscription"
}
```
Example response structure:
```json
{
  "predicted_category": "billing",
  "confidence": 0.24,
  "probabilities": {
    "account": 0.15,
    "billing": 0.24,
    "bug": 0.16,
    "feature request": 0.16,
    "technical": 0.15,
    "uncategorized": 0.14
  }
}
```
### How to Run
Install dependencies:
```bash
pip install -r requirements.txt
```
Train the model:
```bash
python train_model.py
```
Test predictions:
```bash
python test_predict.py
```
Start the API:
```bash
uvicorn app:app --reload --port 8001
```
Open Swagger documentation:
http://127.0.0.1:8001/docs
### Error Handling
- Empty ticket text returns HTTP 400.
- Missing request fields return HTTP 422.
- Missing model artifacts return HTTP 503.
### Day 3 Outcome
Successfully implemented a local machine learning training and inference pipeline with reusable model artifacts and a FastAPI prediction endpoint.
**Status:** Day 3 – Baseline ML Training and Prediction Implemented.


## Day 4 – Model Evaluation, Experiment Tracking and Confidence-Aware Predictions

### 1. Model Evaluation

Evaluated the TF-IDF + Logistic Regression classification model using:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Per-class Precision, Recall and F1-score
- Confusion Matrix

**Evaluation Results**

| Metric | Score |
|---|---:|
| Accuracy | 0.625 |
| Macro Precision | 0.5833 |
| Macro Recall | 0.5000 |
| Macro F1-score | 0.5000 |

### 2. Evaluation Reports

Generated and saved:

- `reports/metrics_latest.json`
- `reports/confusion_matrix.json`

### 3. Experiment Tracking

Implemented experiment tracking using `experiment_tracker.py`.

Saved training history in:

- `reports/experiments.json`

Recorded model name, timestamp, dataset size, evaluation metrics and experiment notes.

Successfully recorded and compared two training runs using Macro F1-score.

### 4. Confidence-Aware Predictions

Implemented a confidence threshold of 0.60.

- Confidence below 0.60: Manual review required.
- Confidence equal to or above 0.60: Manual review not required.

Prediction responses include:

- `predicted_label`
- `predicted_category`
- `confidence`
- `manual_review`
- `probabilities`

### 5. API Integration

Integrated the ML prediction function with FastAPI.

**Endpoint:** `POST /predict`

**Request example:**

```json
{
  "text": "My payment was deducted twice"
}
```

### 6. API Testing Results

| Test Case | Predicted Category | Confidence | Manual Review |
|---|---|---:|---|
| Payment deducted twice | billing | 0.2522 | true |
| Application crashes on login | bug | 0.2333 | true |
| Something is not working properly | account | 0.2792 | true |

All three API requests returned HTTP 200 successfully.

### 7. Conclusion

Completed model evaluation, experiment tracking, experiment comparison and confidence-aware predictions.

Integrated the prediction functionality into the FastAPI application and successfully tested three support ticket examples, including vague input.

**Day 4 Status: Completed.**

## Day 5 - Explainable Inference and Error Analysis Dashboard

### Features Implemented

1. Explainable ML predictions with:
   - Predicted category
   - Confidence score
   - Top contributing text features
   - Class probability scores
   - Review-required flag

2. Configurable confidence threshold (default: 0.60).

3. Reviewer feedback logging using CSV.

4. Validation analysis:
   - Overall accuracy
   - Class-wise accuracy
   - Common misclassifications
   - Low-confidence prediction count

5. Interactive browser-viewable HTML error analysis dashboard.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/predict` | Predict ticket category |
| POST | `/feedback` | Save reviewer feedback |
| GET | `/analysis/summary` | Get validation analysis |
| GET | `/dashboard` | View error analysis dashboard |

### Validation Results

- Validation samples: 25
- Provisional accuracy: 28%
- Low-confidence cases: 25
- Feedback records: 3

Note: Validation category mapping is approximate. These results should not be treated as final production model performance.

### Run the Application

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Swagger documentation: http://127.0.0.1:8000/docs

## Day 6 – Human-in-the-Loop Review Queue, Model Versioning and Controlled Retraining

### 1. Overview

On Day 6, the VJ Assist AI Smart Support Ticket Classifier API was extended with a Human-in-the-Loop (HITL) review system, model version management, and controlled model retraining.

The objective was to improve prediction reliability by allowing human reviewers to verify low-confidence predictions, correct incorrect classifications, and use only approved feedback for future model training.

### 2. Human-in-the-Loop Review Queue

Implemented a persistent review queue to store tickets that require manual verification.

**Features:**
- Automatically adds low-confidence predictions to the review queue.
- Adds disputed feedback when the corrected label differs from the predicted label.
- Generates a unique review ticket ID.
- Stores prediction details, confidence score, source, and review status.
- Supports three reviewer actions:
  - Approve
  - Reject
  - Defer
- Records reviewer name, comments, and review timestamp.
- Requires a corrected label when approving a ticket.

**Review Queue Storage:**

`data/review_queue/review_queue.json`

**Review record fields:**
- `ticket_id`
- `text`
- `predicted_category`
- `confidence`
- `source`
- `suggested_label`
- `status`
- `reviewer`
- `review_comment`
- `created_at`
- `reviewed_at`

### 3. Feedback Integration

Extended the existing `/feedback` endpoint to identify disputed predictions.

When the corrected label differs from the predicted label, the feedback is automatically added to the human review queue.

**Endpoint:** `POST /feedback`

**Example request:**

```json
{
  "ticket_text": "I cannot access my employee account",
  "predicted_label": "billing",
  "confidence": 0.1919,
  "corrected_label": "account",
  "reviewer_notes": "The issue is related to account access"
}
```

The API successfully saved the feedback and generated review ticket `REV-E9BF8D74`.

The reviewer approved the ticket with the corrected label `account`.

### 4. Review Queue API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/review-queue` | Retrieve all review queue records |
| POST | `/review-queue/{ticket_id}/approve` | Approve a ticket with a corrected label |
| POST | `/review-queue/{ticket_id}/reject` | Reject a review ticket |
| POST | `/review-queue/{ticket_id}/defer` | Defer a ticket for further investigation |

### 5. Model Versioning and Registry

Implemented model version tracking to maintain multiple trained model versions without overwriting previous artifacts.

**Model registry:** `metadata/model_registry.json`

**Active model metadata:** `metadata/active_model.json`

The registry stores:
- Model version ID
- Training timestamp
- Dataset version
- Model artifact path
- Vectorizer artifact path
- Evaluation metrics
- Active or inactive status

Created separate model artifacts for each retraining version.

**Generated model artifacts:**
- `models/v2_model.pkl`
- `models/v2_vectorizer.pkl`
- `models/v3_model.pkl`
- `models/v3_vectorizer.pkl`

### 6. Controlled Model Retraining

Implemented a controlled retraining pipeline in `model/retraining.py`.

**Retraining workflow:**

1. Load the original processed ticket dataset.
2. Separate the training and validation datasets.
3. Retrieve only approved reviewer corrections.
4. Add approved feedback to the training dataset.
5. Evaluate the currently active model.
6. Train a new TF-IDF and Logistic Regression model.
7. Evaluate the new model using the same validation dataset.
8. Save the new model and vectorizer as separate versioned artifacts.
9. Update the model registry.
10. Generate a retraining report.

Rejected and deferred tickets are excluded from retraining.

**Retraining endpoint:** `POST /models/retrain`

### 7. Model Activation

Implemented an endpoint to activate a selected registered model version.

**Endpoint:** `POST /models/activate/{version_id}`

The activation process:
- Checks whether the requested model version exists.
- Verifies that its model and vectorizer artifacts are available.
- Updates active model metadata.
- Reloads the selected model for prediction.
- Updates model registry statuses.

Newly trained models are not activated automatically. Activation requires an explicit API request.

### 8. Retraining Results

Successfully completed two controlled retraining experiments.

**Version v2:**

| Metric | Result |
|---|---:|
| Original training samples | 23 |
| Approved feedback samples | 1 |
| Total training samples | 24 |
| Validation samples | 8 |
| Old model accuracy | 62.5% |
| New model accuracy | 50% |
| Old Macro F1 | 0.6000 |
| New Macro F1 | 0.4476 |

**Version v3:**

| Metric | Result |
|---|---:|
| Original training samples | 23 |
| Approved feedback samples | 2 |
| Total training samples | 25 |
| Validation samples | 8 |
| Old model accuracy | 62.5% |
| New model accuracy | 50% |
| Old Macro F1 | 0.6000 |
| New Macro F1 | 0.4476 |

### 9. Model Version Decision

The newly trained versions v2 and v3 achieved lower validation performance than the existing v1 model.

Therefore:
- v1 remains the active model.
- v2 remains inactive.
- v3 remains inactive.
- Previous model artifacts are preserved.
- The active model is not replaced automatically after retraining.

**Current active version:** `v1`

**Important:** The validation dataset contains only 8 samples. These evaluation results are preliminary and should not be considered representative of production performance. A larger and more diverse labelled dataset is required for reliable evaluation.

### 10. Retraining Reports

Generated retraining reports:

- `reports/retraining_report_v2.json`
- `reports/retraining_report_v3.json`

Each report records:
- Version ID
- Training timestamp
- Original training sample count
- Approved feedback sample count
- Total training sample count
- Validation sample count
- Old model metrics
- New model metrics
- Active model version
- Activation status

### 11. Technologies Used

- Python
- FastAPI
- Pydantic
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Joblib
- JSON
- CSV
- Uvicorn

### 12. Day 6 Outcome
Successfully implemented a Human-in-the-Loop review workflow, disputed feedback integration, model version registry, versioned model artifact storage, and controlled retraining using approved reviewer corrections.
The system now supports a reviewer-assisted machine learning workflow in which low-confidence predictions can be verified by humans and approved corrections can be used for future training experiments.
**Day 6 Status: Completed.**











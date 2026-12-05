# Explainable ML API for Risk Classification

## Overview

This project implements an **Explainable Machine Learning API** for loan risk classification.

The API predicts whether a loan is likely to default using a trained Random Forest classifier and provides model explanations using SHAP (SHapley Additive exPlanations). The service supports single predictions, batch predictions, feature-level explanations, and SHAP waterfall visualizations.

The system is built using FastAPI, scikit-learn, SHAP, Docker, and Kubernetes, demonstrating an end-to-end machine learning deployment workflow.

The application has been containerized using Docker and deployed to a local Kubernetes cluster using Docker Desktop, with multiple replicas, health probes, horizontal scaling, automatic pod recovery, and rolling updates.

---


## Live Demo

API Documentation:
https://explainable-ml-api.onrender.com/docs

---


## Features

- Loan risk prediction using a trained Random Forest classifier
- Model explainability using SHAP values
- SHAP waterfall plot generation for individual predictions
- Batch prediction using CSV uploads
- Batch explanation of predictions
- Consistent categorical feature preprocessing
- Input validation and API error handling
- Dockerized deployment for reproducibility
- Kubernetes deployment with multiple replicas
- Startup, readiness, and liveness probes
- Manual horizontal scaling
- Automatic pod recovery
- Rolling application updates
- Interactive API documentation using Swagger UI

---

## Tech Stack

| Category | Technologies |
|----------|--------------|
| Programming Language | Python 3.11 |
| Machine Learning | scikit-learn, Random Forest |
| Explainable AI | SHAP, TreeExplainer |
| API Development | FastAPI, Uvicorn, Pydantic |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib |
| Containerization | Docker |
| Container Orchestration | Kubernetes |
| Deployment Environment | Docker Desktop, Render |
| API Testing | Swagger UI |
| Version Control | Git, GitHub |

---

## System Architecture

```mermaid
flowchart TD
    C[Client / Swagger UI] --> PF[kubectl port-forward: localhost 8002]

    subgraph K[Local Kubernetes Cluster - Docker Desktop]
        S[ClusterIP Service: port 8000]
        D[Deployment: 2 replicas]
        P1[Pod 1: Docker image v2]
        P2[Pod 2: Docker image v2]

        S --> P1
        S --> P2
        D -. manages .-> P1
        D -. manages .-> P2
    end

    PF --> S

    subgraph A[Inference Pipeline Inside Each Pod]
        F[FastAPI / Input Validation] --> E[One-hot Encoding and Feature Alignment]
        E --> R[Random Forest Classifier]
        E --> X[SHAP TreeExplainer]
        R --> O[Risk Prediction]
        X --> Y[Feature Contributions]
        X --> W[Waterfall Visualization]
    end

    P1 -. runs .-> F
    P2 -. runs .-> F
```

Each Kubernetes pod contains an independent instance of the FastAPI
application, trained Random Forest model, saved feature names, and
SHAP TreeExplainer.

The model and explainer are initialized during application startup.
Kubernetes manages the application replicas and monitors their
availability through startup, readiness, and liveness probes.

The diagram represents the logical Service architecture.
Local port forwarding selects one backing pod per session and
does not demonstrate load balancing across replicas.

---

## Project Structure

```text
explainable-ml-api/
│
├── main.py                  # FastAPI application
├── model_train_test.py      # Model training and evaluation
├── test_preprocessing.py    # Preprocessing validation
├── risk_model.pkl           # Trained Random Forest model
├── feature_names.pkl        # Saved training feature names
├── requirements.txt         # Python dependencies
├── Dockerfile               # Docker container configuration
├── test.http                # API test requests
├── .dockerignore            # Docker build exclusions
├── .gitignore               # Git exclusions
│
├── k8s/
│   ├── deployment.yaml      # Kubernetes Deployment
│   └── service.yaml         # Kubernetes ClusterIP Service
│
├── screenshots/             # Deployment and API testing evidence
│
└── README.md                # Project documentation
```

The original training dataset (`credit_risk_dataset.csv`) is
required locally for model training and preprocessing validation.
It is not required for serving the saved model.

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API welcome message |
| `/health` | GET | Application health check |
| `/ready` | GET | Model and SHAP explainer readiness check |
| `/features` | GET | Returns trained model feature names |
| `/predict` | POST | Single loan risk prediction |
| `/explain` | POST | Explain individual prediction using SHAP |
| `/batch_predict` | POST | Batch prediction using CSV |
| `/batch_explain` | POST | Batch prediction explanations |
| `/explain_waterfall_png` | POST | Generate SHAP waterfall visualization |

---

## Example Prediction Request

### Endpoint

`POST /predict`

### Request Body

```json
{
  "person_age": 30,
  "person_income": 65000,
  "person_emp_length": 5,
  "loan_amnt": 10000,
  "loan_int_rate": 11.5,
  "loan_percent_income": 0.154,
  "cb_person_cred_hist_length": 7,
  "person_home_ownership": "RENT",
  "loan_intent": "PERSONAL",
  "loan_grade": "B",
  "cb_person_default_on_file": "N"
}
```

### Response

```json
{
  "prediction": 0,
  "probability_class_1": 0.06
}
```

The model predicts class 0 (non-default) with an estimated
class-1 probability of 0.06.

This response was verified during local and Kubernetes API testing.
The probability represents a model output, not a calibrated
guarantee of loan default risk.

---

## Running the Project Locally

### Prerequisites

- Python 3.11
- pip
- Saved model and feature files

### 1. Create a Virtual Environment

```cmd
python -m venv venv
venv\Scripts\activate.bat
```

### 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Start the FastAPI Server

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8001
```

### 4. Open API Documentation

http://127.0.0.1:8001/docs

FastAPI provides interactive Swagger documentation where
all API endpoints can be tested.

---

## Running with Docker

### 1. Build the Docker Image

```bash
docker build -t explainable-ml-api:v2 .
```

### 2. Run the Container

```bash
docker run --rm --name explainable-ml-test -e PORT=8000 -p 8000:8000 explainable-ml-api:v2
```

### 3. Access the API

http://localhost:8000/docs

### 4. Stop the Container

```bash
docker stop explainable-ml-test
```

The Docker image contains the FastAPI application, trained
Random Forest model, saved feature names, and all required
Python dependencies.


---

## Kubernetes Deployment

The application was deployed and tested on a local Kubernetes
cluster using Docker Desktop.

### Prerequisites

- Docker Desktop
- Kubernetes enabled in Docker Desktop
- kubectl CLI
- Locally available Docker image

### 1. Verify the Kubernetes Cluster

```bash
kubectl config use-context docker-desktop
kubectl get nodes
```

### 2. Build the Docker Image

```bash
docker build -t explainable-ml-api:v2 .
```

### 3. Deploy the Application

```bash
kubectl apply -f k8s/
```

The Kubernetes manifests create:

- A Deployment managing two application replicas
- A ClusterIP Service exposing the application internally
- CPU and memory resource requests and limits
- Startup, readiness, and liveness probes

The deployment uses `imagePullPolicy: Never` because the
Docker image is available locally.

### 4. Verify the Deployment

```bash
kubectl rollout status deployment/explainable-ml-api
kubectl get deployments
kubectl get pods -o wide
kubectl get services
```

### 5. Access the Application

```bash
kubectl port-forward service/explainable-ml-service 8002:8000
```

Open the Swagger documentation:

http://localhost:8002/docs

Keep the port-forwarding terminal running while accessing the API.

### Deployment Configuration

| Parameter | Configuration |
|-----------|---------------|
| Kubernetes Environment | Docker Desktop |
| Kubernetes Version | v1.34.1 |
| Deployment Name | explainable-ml-api |
| Docker Image | explainable-ml-api:v2 |
| Replicas | 2 |
| Service Name | explainable-ml-service |
| Service Type | ClusterIP |
| Container Port | 8000 |
| Service Port | 8000 |
| Local Forwarded Port | 8002 |
| CPU Request | 250m |
| CPU Limit | 1000m |
| Memory Request | 512Mi |
| Memory Limit | 2Gi |
| Image Pull Policy | Never |

Resource requests and limits are configured values rather than
benchmark-derived production sizing recommendations.

### Health Monitoring

| Probe | Endpoint | Purpose |
|-------|----------|---------|
| Startup Probe | `/ready` | Allows model and explainer initialization |
| Readiness Probe | `/ready` | Determines whether the pod can receive traffic |
| Liveness Probe | `/health` | Monitors application responsiveness |

The readiness endpoint returns HTTP 503 when the model,
feature names, or SHAP explainer have not been initialized.

---

## Kubernetes Orchestration Experiments

### 1. Horizontal Scaling

The application was manually scaled from two to three replicas.

```bash
kubectl scale deployment explainable-ml-api --replicas=3
kubectl get pods -w
```

All three replicas successfully reached the Ready state.

The deployment was subsequently scaled back to two replicas.

```bash
kubectl scale deployment explainable-ml-api --replicas=2
```

### 2. Automatic Pod Recovery

To evaluate Kubernetes self-healing behavior, one running pod
was manually deleted.

```bash
kubectl get pods
kubectl delete pod POD_NAME
kubectl get pods -w
```

Replace `POD_NAME` with the name of a running application pod.

The Kubernetes Deployment controller automatically created
a replacement pod to restore the desired replica count.

The replacement pod successfully initialized the application
and passed the configured health probes.

### 3. Rolling Updates

Following improvements to categorical preprocessing and
batch error handling, a new Docker image was created.

```bash
docker build -t explainable-ml-api:v2 .
```

The image version in `k8s/deployment.yaml` was updated
from v1 to v2.

The updated deployment was applied using:

```bash
kubectl apply -f k8s/deployment.yaml
kubectl rollout status deployment/explainable-ml-api
```

The rollout history was inspected using:

```bash
kubectl rollout history deployment/explainable-ml-api
```

The rolling update completed successfully, replacing the
previous application replicas with the updated version.

Final deployment state:

- Two ready replicas
- Both replicas running Docker image v2
- Zero container restarts at verification
- Successful post-deployment API testing

### 4. Rollback Support

Kubernetes supports reverting to a previous deployment revision.

```bash
kubectl rollout undo deployment/explainable-ml-api
```

This command is provided for reference. Rollback execution
was not tested during the deployment experiments.
The previous image must remain available locally.

---

## Example Batch Prediction

Upload a CSV file containing the same input fields as
the single prediction endpoint.

### Example CSV Format

```csv
person_age,person_income,person_emp_length,loan_amnt,loan_int_rate,loan_percent_income,cb_person_cred_hist_length,person_home_ownership,loan_intent,loan_grade,cb_person_default_on_file
30,65000,5,10000,11.5,0.154,7,RENT,PERSONAL,B,N
```

Use either of the following endpoints:

- `POST /batch_predict`
- `POST /batch_explain`

The same applicant was tested using both JSON and CSV inputs.

Both single and batch prediction endpoints returned class 0
with a class-1 probability of 0.06, confirming prediction
consistency for the tested input.

---

## Model Explainability

The API uses SHAP (SHapley Additive exPlanations) to explain
predictions generated by the Random Forest classifier.

SHAP TreeExplainer is initialized during application startup
and reused across explanation requests.

The explanation endpoints provide:

- Predicted class
- Risk score
- SHAP base value
- Individual feature contributions
- Direction of feature impact
- SHAP waterfall visualization

### Example Explanation

The following results were obtained for the example applicant
during testing of the updated application.

| Metric | Value |
|--------|-------|
| Predicted Class | 0 |
| Risk Score | 0.06 |
| SHAP Base Value | 0.21797 |

Selected SHAP feature contributions:

| Feature | SHAP Contribution |
|---------|-------------------|
| loan_percent_income | -0.077473 |
| person_income | -0.047387 |
| person_home_ownership_RENT | +0.028023 |
| loan_amnt | -0.018136 |

Positive SHAP contributions increase the explained class-1
model output relative to the baseline, while negative
contributions decrease it.

The waterfall visualization illustrates how the individual
feature contributions move the model output from its
baseline to the final prediction score.


---

## Preprocessing Correction and Validation

### Identified Issue

During API testing, an inconsistency was identified between
the categorical feature encoding used during model training
and inference.

The training pipeline used:

```python
pd.get_dummies(
    X,
    columns=categorical_cols,
    drop_first=True
)
```

Applying the same operation independently to a single input
or a small batch could incorrectly remove categorical values
that were not the baseline categories used during training.

This could result in incorrect encoded feature values and
inconsistent model predictions.

### Implemented Solution

The inference pipeline was updated to encode all observed
categorical values and align the resulting features with
the saved training feature names.

```python
encoded = pd.get_dummies(
    raw,
    columns=categorical_cols,
    drop_first=False
)

encoded = encoded.reindex(
    columns=feature_names,
    fill_value=0
)
```

The correction was applied to the single prediction and
explanation pipeline as well as both batch endpoints.

This preserves the trained feature space for known categories
without requiring model retraining.

Batch exception handling was also improved to preserve
intentional HTTP validation errors instead of converting
them into generic HTTP 500 responses.

### Preprocessing Validation

A dedicated validation script was implemented to compare
the original training encoding with the corrected
inference encoding across the original dataset.

```bash
python test_preprocessing.py
```

The validation produced the following results:

```text
PASS: Training and inference encoding match.
Number of samples tested: 32581
Number of features: 22
```

The original dataset is required locally to execute this test.

### Single and Batch Consistency

The same applicant was submitted through the single
and batch prediction and explanation endpoints.

| Metric | Single Input | Batch Input |
|--------|--------------|-------------|
| Predicted Class | 0 | 0 |
| Risk Score | 0.06 | 0.06 |
| SHAP Base Value | 0.21797 | 0.21797 |

The visible SHAP feature contributions also matched
between the single and batch explanation results.

The corrected preprocessing was subsequently packaged
into Docker image v2 and deployed to Kubernetes.

The dataset-wide validation compares encoding approaches.
It does not represent exhaustive API testing of every sample.


---

## Testing and Validation Results

### API Testing

The following endpoints were successfully tested after
deploying Docker image v2 to Kubernetes.

| Endpoint | HTTP Status | Result |
|----------|-------------|--------|
| `/health` | 200 | Passed |
| `/ready` | 200 | Passed |
| `/predict` | 200 | Passed |
| `/explain` | 200 | Passed |
| `/batch_predict` | 200 | Passed |
| `/batch_explain` | 200 | Passed |
| `/explain_waterfall_png` | 200 | Passed |

Missing CSV columns were also tested locally, returning
HTTP 422 from both batch endpoints.

### Deployment and Model Validation

| Test | Result |
|------|--------|
| Docker Image Build | Successful |
| Kubernetes Deployment | Successful |
| Ready Replicas | 2/2 |
| Horizontal Scaling | 2 to 3 to 2 replicas |
| Automatic Pod Recovery | Successful |
| Rolling Update | v1 to v2 successful |
| Container Restarts at Verification | 0 |
| Preprocessing Samples Validated | 32,581 |
| Model Features Validated | 22 |
| Single and Batch Prediction Consistency | Passed |
| Post-deployment API Smoke Tests | 7/7 passed |


---

## Deployment Screenshots

### Kubernetes Cluster

![Kubernetes Cluster](screenshots/kubernetes_nodes.png)

### Kubernetes Deployment

![Deployment Status](screenshots/kubernetes_deployment.png)

### Running Pods

![Running Pods](screenshots/kubernetes_pods.png)

### Kubernetes Service

![ClusterIP Service](screenshots/kubernetes_service.png)

### Docker Images

![Docker Images](screenshots/docker_images.png)

### Rolling Update History

![Rollout History](screenshots/rollout_history.png)

### Application Image Versions

![Pod Image Versions](screenshots/pod_versions.png)


---

## Future Improvements

- Automated API regression testing using pytest
- CI/CD pipeline for automated testing and deployment
- Container registry integration
- Kubernetes Horizontal Pod Autoscaler
- Multi-node Kubernetes deployment
- Application monitoring using Prometheus and Grafana
- Model performance and data drift monitoring
- Explicit validation of unknown categorical values
- API authentication and rate limiting
- Load testing and performance benchmarking
- Automated model versioning and retraining

## Project Limitations

This project demonstrates an end-to-end machine learning
deployment workflow in a local single-node Kubernetes
environment.

Production-scale performance, multi-node resilience,
automatic scaling, rollback execution, and uninterrupted
availability during rolling updates have not been validated.

The application is intended for educational and portfolio
purposes rather than production lending decisions.


---
## Author


**Poornima Jayadevan**

Machine Learning | Explainable AI | AI Engineering


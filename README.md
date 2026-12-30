# 🏛️ Arabic Municipal Complaint Routing & Urgency Detection

An explainable, lightweight, offline-ready AI decision-support prototype designed to route Arabic municipal complaints to the appropriate department and detect urgent cases, built for **BAIE 5230: AI for Government Operations** at the **University of Palestine**.

> **Team:** Anas Mushtaha (`120220860`) & Mohammed Bakheet (`220220072`)

---

## 🎯 Project Overview
Municipalities often receive high volumes of unstructured Arabic complaints across multiple channels (`WhatsApp`, `Phone`, `Website`, `Walk-in`). Manual triage creates bottlenecks and risks delaying urgent safety hazards.

This prototype implements a **Human-in-the-loop** triage assistant tailored for real-world operating conditions in Gaza (weak connectivity, power cuts, and limited staff time):
- **Lightweight & Offline-Ready:** Small classical ML models (`~425 KB` combined) running locally with millisecond-level latency.
- **Dual Prediction:**
  1. **Department Routing (Multi-class):** Water, Electricity, Sewage, Waste Management, Roads, Licensing & Oversight.
  2. **Urgency Detection (Binary):** Normal vs. Urgent.
- **Explainability & Transparency:** In-text keyword highlighting, Top-3 candidate department probabilities, and auto-generated **citizen-facing explanation** messages with contestability notice.
- **Governance & Safeguards:** Confidence threshold alerts, mandatory human override reasons, audit logging (`feedback_log.csv`), and channel fairness monitoring.

---

## 📊 Key Results (3,000 Diverse Synthetic Records)
The synthetic dataset (`99.8%` unique texts) includes realistic Arabic normalization challenges, overlapping vocabulary, `~7%` label noise, and missing values to prevent artificial memorization.

| Task | Model | Train Acc | Test Acc | Overfit Gap | Test Macro-F1 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Department Routing** | **Logistic Regression (Selected)** | `0.9342` | `0.9317` | `0.0025` | **`0.9315`** |
| Department Routing | Decision Tree | `0.9967` | `0.8750` | `0.1217` | `0.8746` |
| **Urgency Detection** | **Logistic Regression (Selected)** | `0.9263` | `0.9283` | `-0.0021` | **`0.9222`** |
| Urgency Detection | Decision Tree | `0.9700` | `0.8900` | `0.0800` | `0.8799` |

- **5-Fold Cross-Validation (Urgency Macro-F1):** `0.9198 (+/- 0.0100)`
- **Urgent Class Recall:** `0.97` (prioritizing safety-critical cases)
- **Channel Fairness (Urgency Accuracy):** WhatsApp `0.942`, Phone `0.938`, Walk-in `0.917`, Website `0.891`

---

## 📁 Project Structure
```text
arabic-municipal-complaints/
├── app/
│   └── app.py                  # Streamlit decision-support dashboard
├── data/
│   ├── raw/                    # Generated synthetic dataset (CSV)
│   └── processed/              # Cleaned & normalized Arabic dataset (CSV)
├── models/
│   ├── routing_model.joblib    # Saved Logistic Regression pipeline (routing)
│   └── urgency_model.joblib    # Saved Logistic Regression pipeline (urgency)
├── notebooks/
│   └── 01_eda_and_modeling.ipynb  # EDA charts, CV, classification report & fairness check
├── src/
│   ├── generate_data.py        # Synthetic Arabic complaints generator (3,000 rows)
│   ├── preprocessing.py        # Arabic normalization, stopword removal & cleaning
│   └── train.py                # Model comparison, evaluation & serialization
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate the synthetic dataset:**
   ```bash
   python src/generate_data.py
   ```

3. **Clean and preprocess Arabic texts:**
   ```bash
   python src/preprocessing.py
   ```

4. **Train, compare, and save models:**
   ```bash
   python src/train.py
   ```

5. **Launch the Streamlit app:**
   ```bash
   streamlit run app/app.py
   ```

---

## 🔒 Privacy & Ethics
- **No real personal data** is collected or stored; the dataset is 100% synthetically generated for academic use.
- **Human-in-the-loop:** The system only *recommends*; municipal staff retain final routing and urgency decisions.

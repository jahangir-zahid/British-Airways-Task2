
<div align="center">

<!-- Animated Project Header -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:020617,50:075985,100:06B6D4&height=220&section=header&text=BRITISH%20AIRWAYS&fontSize=42&fontColor=FFFFFF&fontAlignY=35&animation=fadeIn&desc=CUSTOMER%20BOOKING%20PREDICTION&descSize=18&descAlignY=58"/>

<br/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=19&duration=3000&pause=1000&color=22D3EE&center=true&vCenter=true&width=700&lines=Predicting+Customer+Booking+Behaviour;Machine+Learning+%7C+Random+Forest;Turning+Customer+Data+into+Insights;British+Airways+Data+Science+Experience"/>

<br/>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

<br/>

**British Airways Data Science Virtual Experience — Forage**

*Predicting whether customers will complete their flight bookings.*

</div>

---

## ✈️ Project Overview

Can we predict whether a customer will complete a flight booking?

This project explores customer booking behaviour using machine learning to identify patterns, predict booking completion, and understand the factors influencing customer decisions.

Developed as part of the **British Airways Data Science Virtual Experience on Forage**, this project follows a complete machine learning workflow, from exploratory data analysis to model evaluation and business recommendations.

---

## 📊 Project Dashboard

<div align="center">

| Dataset | Model | Validation |
|:---:|:---:|:---:|
| 50,000 | Random Forest | 5-Fold CV |
| Customer Records | Classifier | Stratified |

<br/>

| Test AUC | Test Accuracy | Test Recall |
|:---:|:---:|:---:|
| **0.778** | **78.7%** | **53.2%** |

</div>

---

## 🔄 Machine Learning Workflow

```mermaid
flowchart TD
    A(["✈️ Customer Booking Dataset"]) --> B["📥 Data Loading"]
    B --> C["🔍 Exploratory Data Analysis"]
    C --> D["🧹 Data Cleaning & Preparation"]
    D --> E["⚙️ Feature Engineering"]
    E --> F["🔢 One-Hot Encoding"]
    F --> G["✂️ Train-Test Split (80:20)"]
    G --> H["🌲 Random Forest Classifier"]
    H --> I["🔁 5-Fold Stratified Cross-Validation"]
    I --> J["📊 Model Evaluation"]
    J --> K["🔍 Feature Importance Analysis"]
    K --> L["💡 Business Insights & Recommendations"]
    L --> M(["🎯 Booking Prediction"])

    style A fill:#075985,color:#fff,stroke:#22d3ee
    style H fill:#164e63,color:#fff,stroke:#22d3ee
    style M fill:#0369a1,color:#fff,stroke:#67e8f9
```

---

## 📂 Dataset Information

| Attribute | Description |
|:---|:---|
| Dataset | `customer_booking.csv` |
| Total Records | 50,000 |
| Total Columns | 14 |
| Target Variable | `booking_complete` |
| Booked Customers | Approximately 15% |
| Non-Booked Customers | Approximately 85% |
| Missing Values | None |

### Important Features

`num_passengers` · `sales_channel` · `trip_type` · `purchase_lead` · `length_of_stay` · `flight_hour` · `flight_day` · `route` · `booking_origin` · `wants_extra_baggage` · `wants_preferred_seat` · `wants_in_flight_meals` · `flight_duration`

---

## 🧹 Data Preparation & Feature Engineering

### Data Preparation

- Converted flight days from Monday–Sunday into numerical values (1–7).
- Grouped rare route values and booking origins into an `Other` category.
- Retained the top 10 routes and top 10 booking origins.
- Applied one-hot encoding to categorical features.
- Generated a final dataset containing 41 features.

### Engineered Features

| Feature | Description |
|:---|:---|
| `total_extras` | Total selected extras (0–3) |
| `lead_per_pax` | Purchase lead ÷ passengers |
| `stay_x_pax` | Length of stay × passengers |
| `is_weekend` | Identifies Saturday and Sunday flights |
| `is_night_flight` | Identifies flights between 22:00 and 05:59 |

---

## 🤖 Machine Learning Model

**Algorithm:** RandomForestClassifier

| Parameter | Configuration |
|:---|:---|
| Algorithm | Random Forest |
| Number of Trees | 300 |
| Minimum Samples per Leaf | 5 |
| Class Weight | `balanced_subsample` |
| Training Data | 80% |
| Testing Data | 20% |
| Validation | 5-Fold Stratified CV |
| Random State | 42 |

Class imbalance was handled using `class_weight="balanced_subsample"`.

---

## 📈 Model Performance

### Cross-Validation vs Test Results

| Metric | 5-Fold CV | Test Set |
|:---|:---:|:---:|
| **AUC** | 0.766 ± 0.005 | **0.778** |
| Accuracy | 0.783 ± 0.004 | 0.787 |
| Precision | 0.344 ± 0.009 | 0.358 |
| Recall | 0.497 ± 0.013 | 0.532 |
| F1-Score | 0.407 ± 0.010 | 0.428 |

### Performance Visualization

```mermaid
xychart-beta
    title "Model Performance on Test Data"
    x-axis ["AUC", "Accuracy", "Precision", "Recall", "F1"]
    y-axis "Score" 0 --> 1
    bar [0.778, 0.787, 0.358, 0.532, 0.428]
```

### What Do These Results Mean?

- **AUC 0.778:** The model demonstrates moderate ability to distinguish between booking and non-booking customers.
- **Recall 53.2%:** The model identifies approximately half of the customers who actually complete bookings.
- **Precision 35.8%:** Approximately one in three customers predicted to book actually completes a booking.
- **Validation consistency:** Cross-validation and test results are close, suggesting stable performance on these evaluation splits.

> ⚠️ Accuracy alone is misleading because the dataset is imbalanced. Predicting no booking for everyone would already achieve approximately 85% accuracy.

---

## 🔍 Feature Importance Analysis

Understanding which factors influence customer booking predictions is essential for business decision-making.

<div align="center">

### Feature Importance Visualization

<a href="https://github.com/jahangir-zahid/British-Airways-Task2/blob/main/feature_importance.png">
<img src="https://github.com/jahangir-zahid/British-Airways-Task2/raw/main/feature_importance.png" width="90%" alt="British Airways Feature Importance Chart"/>
</a>

<sub>Click the chart to view the original image.</sub>

</div>

### Top Predictive Factors

- 🌏 Booking origin
- 🗓️ Purchase lead time
- 🏨 Length of stay
- 🕒 Flight departure hour
- ✈️ Flight duration
- 👥 Lead time per passenger
- 📊 Stay duration × passengers

---

## 💡 Business Insights

### 1. Geographic Market Differences

- Malaysia-origin customers: approximately 34% booking completion.
- Australia-origin customers: approximately 5% booking completion.

### 2. Trip Duration

- 3–7 day stays: approximately 19% booking completion.
- 14–30 day stays: approximately 10% booking completion.

### 3. Additional Services

- Customers selecting all three extras: approximately 19% booking completion.
- Customers selecting no extras: approximately 11% booking completion.

> **Important:** Feature importance and observed conversion differences indicate associations, not causal relationships.

---

## 🎯 Business Recommendation

Based on the analysis:

1. Focus marketing strategies on higher-converting customer markets.
2. Improve engagement during the booking journey.
3. Promote additional services at relevant booking stages.
4. Use predictive insights to identify potential booking customers.

---

## 📁 Repository Structure

```text
British-Airways-Task2/
│
├── 📓 Booking_Model.ipynb
│
├── 📊 customer_booking.csv
│
├── 📈 feature_importance.csv
│
├── 🖼️ feature_importance.png
│
├── 📑 Booking_Summary_Slide.pptx
│
└── 📄 README.md
```

---

## ▶️ How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/jahangir-zahid/British-Airways-Task2.git
```

### 2. Navigate to the Project

```bash
cd British-Airways-Task2
```

### 3. Install Dependencies

```bash
pip install pandas numpy matplotlib scikit-learn
```

### 4. Run the Notebook

1. Open `Booking_Model.ipynb` in VS Code or Jupyter Notebook.
2. Select your Python kernel.
3. Ensure `customer_booking.csv` is in the same directory.
4. Select **Run All**.

The project uses `random_state=42` throughout for reproducibility.

---

## 🔮 Future Improvements

- Experiment with XGBoost and LightGBM.
- Perform hyperparameter optimization.
- Optimize classification thresholds.
- Implement SHAP for model explainability.
- Explore additional customer segmentation strategies.

---

## 🛠️ Technologies & Tools

<div align="center">

<img src="https://skillicons.dev/icons?i=python,sklearn,vscode,github" />

<br/><br/>

![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=flat-square&logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Numerical_Computing-013243?style=flat-square&logo=numpy)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557C?style=flat-square)
![PowerPoint](https://img.shields.io/badge/PowerPoint-Presentation-B7472A?style=flat-square&logo=microsoftpowerpoint)

</div>

---

## 👨‍💻 Author

<div align="center">

<img src="https://img.shields.io/badge/DEVELOPED%20BY-JAHANGIR%20ALI-22D3EE?style=for-the-badge&labelColor=020617"/>

### Jahangir Ali

**Data Science Enthusiast | Aspiring Machine Learning Engineer**

*Turning data into insights and insights into intelligent solutions.*

<br/>

<a href="https://github.com/jahangir-zahid">
<img src="https://img.shields.io/badge/GitHub-Visit%20Profile-181717?style=for-the-badge&logo=github"/>
</a>

</div>

---

<div align="center">

### ✈️ Turning Customer Data into Smarter Decisions

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=16&duration=3000&pause=1000&color=22D3EE&center=true&vCenter=true&width=500&lines=Explore.+Predict.+Understand.;Machine+Learning+in+Action.;Built+with+Python+%26+Curiosity."/>

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:06B6D4,50:075985,100:020617&height=110&section=footer"/>

</div>

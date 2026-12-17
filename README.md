# Hotel Booking Cancellation Classification Prediction
**TY CSE Data Science Semester Project**  
*Milestone 1: Project Foundation, Data Understanding, Preprocessing & EDA (25–30% Milestone)*

---

## 1. Project Overview & Problem Statement

In the hospitality industry, booking cancellations represent a major source of revenue loss, operational inefficiency, and room inventory mismanagement. When reservations are canceled with little to no notice, hotels miss the opportunity to reallocate rooms to other paying guests, resulting in diminished occupancy rates and reduced profitability.

### Problem Statement
To build a reliable machine learning classification pipeline capable of predicting whether a hotel reservation is likely to be **canceled** or **fulfilled (not canceled)** at the time of booking, enabling hotel management to proactively apply revenue management and overbooking risk mitigation strategies.

### Project Objective
The primary objective of this project is to develop and evaluate classification algorithms (Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting) to accurately classify hotel booking cancellations based on historical customer reservation characteristics.

---

## 2. Milestone 1 Scope (Current Progress: 25–30%)

This repository represents the completed **Milestone 1 (25–30%)** of the project. It establishes the complete data science foundation without premature deployment or model training:

1. **Project Directory Architecture**: Standardized, clean layout for college ML semester projects (`src/`, `plots/`, `notebooks/`, `models/`).
2. **Data Understanding**: Comprehensive structural analysis of the real dataset (`dataset/hotel_bookings.csv`).
3. **Data Cleaning & Preprocessing**: Handling missing values, invalid entries, duplicate entries, and removing target leakage.
4. **Basic Feature Engineering**: Formulating interpretable domain features (`total_stay_nights`, `total_guests`, `previous_booking_activity`).
5. **Exploratory Data Analysis (EDA)**: Generating 7 high-resolution visualizations saved in `plots/` and calculating factual findings from actual data.
6. **Milestone Documentation & Next-Phase Roadmap**: Preparing clean data for Phase 2 modeling.

---

## 3. Dataset Information

The project utilizes the real-world **Hotel Booking Demand Dataset** situated at `dataset/hotel_bookings.csv`.

- **Total Records (Raw)**: 119,390 rows
- **Total Features (Raw)**: 32 columns
- **Data Types Breakdown**:
  - `int64`: 16 columns (e.g., `lead_time`, `adults`, `stays_in_week_nights`)
  - `float64`: 4 columns (`children`, `agent`, `company`, `adr`)
  - `object / str`: 12 columns (e.g., `hotel`, `deposit_type`, `customer_type`)
- **Hotels Represented**:
  - *City Hotel*: 79,330 bookings (66.45%)
  - *Resort Hotel*: 40,060 bookings (33.55%)

### Target Variable: `is_canceled`
A binary classification label representing reservation outcome:
- **`0` = Not Cancelled** (Booking fulfilled / checked out): **75,166 bookings (62.96%)**
- **`1` = Cancelled** (Reservation canceled or no-show): **44,224 bookings (37.04%)**

---

## 4. Data Cleaning & Preprocessing Performed

All preprocessing decisions are implemented in `src/data_preprocessing.py`:

### A. Obvious Invalid Records Removal
1. **Zero Total Guests**: 180 records had `adults == 0`, `children == 0`, and `babies == 0`. These represent phantom bookings or logging errors and were removed.
2. **Negative Average Daily Rate (ADR)**: 1 record had `adr == -6.38`, an impossible price, which was removed.

### B. Missing Value Strategy & Domain Justification
| Column | Missing Count | % Missing | Preprocessing Decision | Domain Justification |
| :--- | :--- | :--- | :--- | :--- |
| `children` | 4 | 0.003% | Imputed with `0` | Default assumption that traveling party comprised adults only when unspecified. |
| `country` | 488 | 0.41% | Imputed with `'Unknown'` | Preserves nationality uncertainty without biasing towards dominant country (Portugal). |
| `agent` | 16,340 | 13.69% | Imputed with `0` | ID 0 indicates a direct booking without travel agency representation. |
| `company` | 112,593 | 94.31% | **Column Dropped** | Extreme sparsity (>94% missing); retaining it creates uninformative noise. |

### C. Target Leakage & Irrelevant Column Removal
> [!IMPORTANT]
> **Data Leakage Prevention**:
> - `reservation_status`: Values include `'Check-Out'`, `'Canceled'`, and `'No-Show'`. This feature records the *final outcome* of the booking. Including it as a predictor would artificially inflate accuracy to 100% while rendering the model useless for real-time predictions at booking time.
> - `reservation_status_date`: The timestamp when the final status was recorded. Dropped as a post-outcome variable.

### D. Duplicate Records Analysis
The raw dataset contains **31,994 identical rows (26.80%)**. While some duplicates in hotel transactions may arise from identical group reservations, retaining exact row duplicates across train and test splits risks model overfitting and over-optimistic evaluation. Removing duplicates yields **86,963 clean, unique records** for Phase 2 modeling.

---

## 5. Basic Feature Engineering

Three domain-specific, intuitive features were created:
1. **`total_stay_nights`**: Sum of `stays_in_weekend_nights` + `stays_in_week_nights`. Reflects overall trip duration.
2. **`total_guests`**: Sum of `adults` + `children` + `babies`. Reflects traveling party size.
3. **`previous_booking_activity`**: Binary flag (`1` if `previous_cancellations + previous_bookings_not_canceled > 0`, else `0`). Identifies whether the customer has past reservation history with the hotel.

---

## 6. Exploratory Data Analysis (EDA) & Factual Findings

All plots are generated programmatically via `src/eda.py` and saved directly in `plots/`:

| Chart | Filename | Key Factual Finding (Real Dataset) |
| :--- | :--- | :--- |
| **1. Cancellation Distribution** | `plots/01_cancellation_distribution.png` | **37.04%** overall cancellation rate (44,224 cancelled vs 75,166 fulfilled). Moderate class imbalance. |
| **2. Hotel Type vs Cancellation** | `plots/02_hotel_type_vs_cancellation.png` | **City Hotel** has a **41.73%** cancellation rate, whereas **Resort Hotel** has **27.76%**. City bookings are significantly more volatile (+13.96%). |
| **3. Lead Time vs Cancellation** | `plots/03_lead_time_vs_cancellation.png` | Bookings that get cancelled have an average lead time of **144.8 days** (median 113.0 days), compared to **80.0 days** (median 45.0 days) for fulfilled bookings. Longer planning horizons dramatically increase cancellation risk. |
| **4. Deposit Type vs Cancellation** | `plots/04_deposit_type_vs_cancellation.png` | **Non Refund** deposits have an astonishing **99.36%** cancellation rate. In contrast, **No Deposit** has **28.38%** and **Refundable** has **22.22%**. This counter-intuitive insight is driven by bulk tour-operator advance contracts subject to group cancellations. |
| **5. Market Segment vs Cancellation** | `plots/05_market_segment_vs_cancellation.png` | The **Groups** segment experiences the highest cancellation rate at **61.06%**, followed by **Online TA (36.72%)**. **Direct** bookings cancel least frequently (**15.34%**). |
| **6. Customer Type vs Cancellation** | `plots/06_customer_type_vs_cancellation.png` | **Transient** customers (independent walk-ins/individual travelers) cancel at **40.75%**, whereas **Group** customers cancel at only **10.23%**. |
| **7. Length of Stay vs Cancellation** | `plots/07_length_of_stay_vs_cancellation.png` | Cancellation rates fluctuate between **30% and 45%** across standard 1–14 night stays, with slightly elevated rates for stays exceeding 6 nights. |

---

## 7. Project Structure

```
hotel_booking_prediction/
├── dataset/
│   ├── hotel_bookings.csv            # Original raw dataset (119,390 rows)
│   └── cleaned_hotel_bookings.csv    # Preprocessed dataset ready for Phase 2 (86,963 rows)
├── src/
│   ├── __init__.py                   # Package initializer
│   ├── data_understanding.py         # Data inspection & summary reporting module
│   ├── data_preprocessing.py         # Cleaning, imputation, leakage prevention & feature engineering
│   └── eda.py                        # Automated EDA visualization pipeline & factual metrics
├── plots/                            # 7 high-resolution publication-quality figures
│   ├── 01_cancellation_distribution.png
│   ├── 02_hotel_type_vs_cancellation.png
│   ├── 03_lead_time_vs_cancellation.png
│   ├── 04_deposit_type_vs_cancellation.png
│   ├── 05_market_segment_vs_cancellation.png
│   ├── 06_customer_type_vs_cancellation.png
│   └── 07_length_of_stay_vs_cancellation.png
├── notebooks/
│   └── 01_data_understanding_and_eda.ipynb  # Interactive Jupyter Notebook for viva presentation
├── models/                           # Directory reserved for Phase 2 trained model artifacts (.gitkeep)
├── requirements.txt                  # Minimal dependencies actually used
└── README.md                         # Complete project documentation
```

---

## 8. How to Run & Verify the Code

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Data Understanding
```bash
python src/data_understanding.py
```

### 3. Run Preprocessing & Feature Engineering
```bash
python src/data_preprocessing.py
```
*Outputs `dataset/cleaned_hotel_bookings.csv`.*

### 4. Run Exploratory Data Analysis
```bash
python src/eda.py
```
*Generates and saves the 7 figures in `plots/` and outputs statistical observations.*

---

## 9. Next Planned Phase (Phase 2 Roadmap)

The next milestone will focus on **Model Training, Hyperparameter Tuning & Performance Evaluation**:
1. **Categorical Encoding**: One-Hot Encoding for nominal variables (`hotel`, `market_segment`, `deposit_type`, etc.) and scaling for numeric attributes.
2. **Train-Test Splitting**: Stratified 80:20 split maintaining target balance.
3. **Model Training**:
   - Logistic Regression (Baseline linear model)
   - Decision Tree Classifier (Interpretable tree model)
   - Random Forest Classifier (Bagging ensemble)
   - Gradient Boosting Classifier / XGBoost (Boosting ensemble)
4. **Model Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix.
5. **Feature Importance Analysis**: Identifying top predictors influencing hotel cancellation.

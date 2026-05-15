# Heart Disease Prediction

A machine learning project for predicting heart disease using clinical patient data.

## Features
- Data preprocessing and cleaning
- Missing value handling
- One-hot encoding for categorical features
- Correlation heatmap visualization
- SMOTE for class imbalance handling
- Feature scaling using StandardScaler
- Multiple ML model comparison

## Custom KNN Implementation
This project includes a custom implementation of K-Nearest Neighbors (KNN) instead of relying only on Scikit-learn.

### Customizations:
- Feature-weighted distance calculation
- Correlation-based feature importance
- Manually implemented weighted Euclidean distance
- Custom neighbor selection and prediction logic

The custom KNN model was compared against:
- Standard KNN
- Random Forest
- XGBoost

## Models Used
- K-Nearest Neighbors (KNN)
- Custom Weighted KNN
- Random Forest
- XGBoost

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Imbalanced-learn (SMOTE)

## Dataset
Heart disease clinical dataset (`heart_disease.csv`)

## How to Run

```bash
python project.py
```

## Project Workflow
1. Load dataset
2. Handle missing values
3. Encode categorical variables
4. Perform correlation analysis
5. Apply SMOTE
6. Scale features
7. Train ML models
8. Evaluate model performance
9. Compare results

## Output
- Correlation heatmap
- Accuracy comparison
- Confusion matrices
- Classification reports
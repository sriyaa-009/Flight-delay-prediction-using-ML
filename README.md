# Flight Delay Prediction

## Overview

This project builds a machine learning model to predict flight arrival delays using pre-departure scheduling and route information. The goal is to identify high-risk flights that are likely to arrive more than 15 minutes late.

## Objective

Develop a predictive model that can rank flights by delay risk using only information available at booking and scheduling time, without access to real-time operational or weather data.

## Dataset

The project uses flight data from a sample of 3 million records (`flights_sample_3m.csv`) containing:
- Flight scheduling information (dates, times, route)
- Airline information
- Actual arrival delays
- Cancellation and diversion status

### Data Preprocessing

1. **Filtering**: Removed cancelled and diverted flights
2. **Target Creation**: Binary classification target (`is_delayed_15`) - 1 if arrival delay > 15 minutes, 0 otherwise
3. **Feature Engineering**:
   - Extracted day of week and month from flight date
   - Calculated departure and arrival hours from scheduled times
   - Created route and airline-route combinations
   - Computed historical delay rates by route and airline-route

4. **Categorical Conversion**: Airlines and airports converted to categorical type for XGBoost

## Methodology

### Model Selection

**XGBoost** was selected as the primary algorithm due to its:
- Native support for categorical features
- Strong performance on tabular data
- Built-in feature importance metrics

### Model Configuration

Final model specifications:
- **n_estimators**: 600
- **max_depth**: 8
- **learning_rate**: 0.05
- **subsample**: 0.9
- **colsample_bytree**: 0.9
- **scale_pos_weight**: Balanced for class imbalance
- **tree_method**: Histogram-based

### Training/Validation Split

- 80% training data
- 20% validation data

## Key Results

### Model Performance

- **ROC-AUC Score**: ~0.65–0.67
- **Performance Plateau**: Consistently reached this ceiling across multiple model iterations and feature combinations

### Feature Importance

Top predictive features include:
- Route-based delay rates
- Airline-route combination delay rates
- Day of week
- Departure and arrival hours
- Scheduled flight times

### Calibration Analysis

Calibration curve analysis shows the model produces reasonable probability estimates, though performance is fundamentally limited by available pre-departure information.

## Findings

1. **Information Ceiling**: Without real-time operational or weather data, model performance plateaus at ROC-AUC ≈ 0.65–0.67

2. **Route & Airline Matter**: Historical delay patterns by route and airline are strong predictors

3. **Limited Pre-Departure Signal**: Schedule information alone provides insufficient signal for high-accuracy predictions

4. **Risk Ranking**: The model is better suited for ranking flights by relative delay risk rather than making deterministic predictions

## Use Cases

- **Overbooking Strategy**: Identify high-risk flights for targeted rebooking
- **Customer Communication**: Proactively alert passengers on delay-prone routes
- **Resource Planning**: Allocate ground services based on delay risk
- **Dynamic Pricing**: Adjust pricing based on delay risk premium

## Limitations

- Predictions rely solely on pre-departure information
- Real-time weather, operational disruptions, and crew status are not available
- Class imbalance (delays are less frequent than on-time arrivals) affects model calibration
- Historical delay patterns may not generalize to new periods or changed routes

## Requirements

- pandas
- numpy
- scikit-learn
- xgboost
- matplotlib

## Files

- `flight-delay-pred.ipynb` - Main Jupyter notebook with complete analysis and modeling pipeline
- `flights_sample_3m.csv` - Input flight data
- `flight_delay_clean.csv` - Preprocessed data with engineered features

## Conclusion

This project demonstrates that **basic flight delay prediction is feasible but fundamentally limited** when using only pre-departure scheduling information. While the model achieves reasonable discrimination (ROC-AUC 0.65–0.67), substantial performance improvements would require access to:

- Real-time weather data
- Operational disruptions and maintenance records
- Crew scheduling and availability
- Airport congestion metrics
- Historical delays at specific times of day

The final model is production-ready for risk ranking but should not be relied upon for deterministic predictions without incorporating additional data sources.

## Author

Created as part of flight delay analysis and machine learning research.

## License

MIT License

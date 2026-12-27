# Used car price prediction: Dagster pipeline
Predicts the resale price of used cars in India (CarDekho data) with Decision Tree, Random Forest, Ridge and KNN regressors.

* `car_pipeline.py`: Dagster assets (ingestion, cleaning, EDA, model input, 4 regressors, leaderboard)
* `config.json`: settings; each asset's code_version is a hash of its block
* `plots/eda/`, `plots/models/`: EDA and model charts
* `plots/time_saved.csv`, `plots/time_saved.png`: Dagster selective rebuild vs full rebuild

Data: Kaggle "Vehicle dataset from CarDekho" (Car details v3.csv), downloaded by the notebook, not stored here.

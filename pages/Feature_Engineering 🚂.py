import streamlit as st

st.markdown("""# ***Project Goals:*** 
1. Improve Model Performance ***Soley*** with Feature Engineering on the `California House Prices` Dataset
2. Compare the Naive, Engineered, and Validation datasets on a linear regression model, predicting `MedHouseVal`. 
3. Achieve greater model performance on the engineered and validation datasets compared to the original, while ensuring not to `overfit` or introduce `data leakage`
4. Keep the final models' `inputs` as simple as possible
5. Use no outside information. ***(Only use data that we are given or derived from the inital data)***
""")

st.markdown("#### Final Result:")
st.image("pages/FE_res/model_performance_comparison.png", caption='Final Model Performance')
st.markdown("##### Result Interpretation:")
st.markdown("""
- `10x Cross Validation R2 scores`
    - Naive Model performace has high variance
    - While the Engineered (Training) Dataset shows Decreased Variance and Increased R2 Scores
    - The Engineered and Validation Datasets also display high similarity (t-statistic: -0.29, p-value: 0.77)
            - This suggests that the engineered features are not overfitting to the training data
- `Naive vs Validation Values`
    - The Naive and Validation datasets show high disimilarity (t-statistic: 10.86, p-value: 1.24e-09)
    - This indicates that the Validation set is distictly larger than the Naive set, indicating that the engineered features improve the model's performance at predicting `MedHouseVal`
""")

st.markdown("-----")

st.markdown("""
## Notebook set up

Before applying transformations, I explore the dataset to understand what techniques would be most beneficial.

### Import libraries
""")

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

# Custom imports
import pygeohash as pgh
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import KNNImputer, IterativeImputer
from sklearn.preprocessing import PolynomialFeatures, RobustScaler, PowerTransformer, QuantileTransformer

# Set random seed for reproducibility
np.random.seed(315)


st.markdown("""
```python
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

# Custom imports
import pygeohash as pgh
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import KNNImputer, IterativeImputer
from sklearn.preprocessing import PolynomialFeatures, RobustScaler, PowerTransformer, QuantileTransformer

# Set random seed for reproducibility
np.random.seed(315)
""")

st.markdown("""### Load dataset""")

# Load California housing dataset
original_housing_df = pd.read_csv('https://gperdrizet.github.io/FSA_devops/assets/data/unit2/california_housing.csv')
housing_df = original_housing_df.copy()

st.markdown("""
```python
# Load California housing dataset
original_housing_df = pd.read_csv('https://gperdrizet.github.io/FSA_devops/assets/data/unit2/california_housing.csv')
housing_df = original_housing_df.copy()
""")

st.markdown("""
## Task 1: Explore the Dataset

Before deciding what feature engineering techniques to apply, I explore the dataset to understand its characteristics.

**Things I investigate**:
- Display basic information about the dataset (`.info()`, `.describe()`)
- Check for missing values
- Examine feature distributions (histograms, box plots)
- Look at feature scales and ranges

I use this exploration to inform my feature engineering decisions in the following code blocks.""")


st.markdown("""
```python
housing_df.sample(20)
""")
st.dataframe(housing_df.sample(20))


st.markdown("""
### Sample view
- MedInc - 1.8715 to 11.1567 - Median Income
- HouseAge - 2.0 to 52.0 - House Age
- AveRooms - 2.942116 to 8.813167	- Average num Rooms ---> Clip greater than 25 to 25
- AveBedrms - 0.917840	to 1.187970 - Average num Bedrooms ----> Clip greater than 5 to 5
- Population -	614.0 to 2212.0 - City Population ----> Clip greater than 10,000 to 10,000
- AveOccup - 2.445110 to 4.776243 - Average num People in House  ----> Clip greater than 10 to 10
- Latitude - 33.55 to 38.68           Bin lat long to geohash ()
- Longitude	- -122.43 to -117.34
- MedHouseVal - 0.71400 to 5.00001 - Median House Value (Target)
""")


st.markdown("""
```python
housing_df.describe()
""")
st.dataframe(housing_df.describe())


st.markdown("""
```python
to_chart = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]

# Determine relationship between extreme MEDHOUSVAL and other features
extreme_highend_housing_df = housing_df[(housing_df['MedHouseVal'] >= 5)]
extreme_highend_housing_df

extreme_lowend_housing_df = housing_df[(housing_df['MedHouseVal'] <= 1)]


# Explore features with histograms and PDFs on the same chart
for feature in to_chart:
    fig, ax = plt.subplots(figsize=(10, 4))
    
    # Plot histogram with density normalization
    ax.hist(
        extreme_highend_housing_df[feature],
        bins=300,
        density=True,
        alpha=0.7,
        label='High-end (MedHouseVal >= 5)',
        color='green'
    )
    ax.hist(
        housing_df[feature],
        bins=300,
        density=True,
        alpha=0.4,
        label='All Data',
        color='blue'
    )
    ax.hist(
        extreme_lowend_housing_df[feature],
        bins=300,
        density=True,
        alpha=0.4,
        label='Low-end (MedHouseVal <= 1)',
        color='red'
    )
    
    # Plot PDF for high-end subset
    extreme_highend_housing_df[feature].plot(
        kind='density',
        ax=ax,
        linewidth=2,
        label='High-end PDF',
        color='green',
        alpha=0.5
    )
    # Plot PDF for full data
    housing_df[feature].plot(
        kind='density',
        ax=ax,
        linewidth=2,
        label='All Data PDF',
        color='blue',
        alpha=0.5
    )
    # Plot PDF for low-end subset
    extreme_lowend_housing_df[feature].plot(
        kind='density',
        ax=ax,
        linewidth=2,
        label='Low-end PDF',
        color='red',
        alpha=0.5
    )
    
    ax.set_title(f"Binned Count and PDF of {feature} -- Pre-modifications")
    ax.set_xlabel(feature)
    ax.set_ylabel("Density")
    ax.legend()
    plt.tight_layout()
    plt.suptitle('Extreme High, Low, and All Data Values for MedHouseVal', y=1.02)
    plt.show()
    """)

to_chart = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]

# Determin relationship between extreme MEDHOUSVAL and other features
extreme_highend_housing_df = housing_df[(housing_df['MedHouseVal'] >= 5)]
#extreme_highend_housing_df

extreme_lowend_housing_df = housing_df[(housing_df['MedHouseVal'] <= 1)]


# Explore features with histograms and PDFs on the same chart
for feature in to_chart:
    st.image(f"pages/FE_res/basic/extreme_high_low_medhouseval_{feature}.png", caption=f'Feature', use_container_width=True)


st.markdown("""
```python
# See if I can get the shape of Callifornia
coords = housing_df[['Latitude', 'Longitude']].values

import matplotlib.pyplot as plt
plt.figure(figsize=(12, 9))
scatter = plt.scatter(coords[:, 1], coords[:, 0], s=1000/housing_df['Population'], cmap='rainbow', alpha=0.6, c=housing_df['MedHouseVal'])
plt.legend(*scatter.legend_elements(), title="Scaled MedHouseVal")
plt.colorbar(label='MedHouseVal')
plt.title('California Housing Locations with Population Size')
plt.savefig('california_housing_locations.png')
""")

st.image('pages/FE_res/california_housing_locations.png', caption='California Housing Locations with Population Size', use_container_width=True)


st.markdown("""
## Task 2: Apply My First Feature Engineering Technique

Based on my exploration, apply my first feature engineering technique.

**Example approaches**:
- Transform skewed features using log, sqrt, power, or quantile transformations
- Create bins/categories from continuous variables
- Create interaction features (e.g., rooms per household = total rooms / households)
""")

st.markdown("""
```python
'''Perform the following operations:
- MedInc - 1.8715 to 11.1567 - Median Income
- HouseAge - 2.0 to 52.0 - House Age
- AveRooms - 2.942116 to 8.813167	- Average num Rooms ---> Clip greater than 25 to 25
- AveBedrms - 0.917840	to 1.187970 - Average num Bedrooms ----> Clip greater than 5 to 5
- Population -	614.0 to 2212.0 - City Population ----> Clip greater than 10,000 to 10,000
- AveOccup - 2.445110 to 4.776243 - Average num People in House  ----> Clip greater than 10 to 10
'''

housing_df['AveRooms'] = housing_df['AveRooms'].clip(upper=25)
housing_df['AveBedrms'] = housing_df['AveBedrms'].clip(upper=5)
housing_df['Population'] = housing_df['Population'].clip(lower= 10, upper=10000)       # Current Best is lower= 10, upper=10000
housing_df['AveOccup'] = housing_df['AveOccup'].clip(upper=10)                         # Current Best is  upper=10
housing_df['MedInc'] = housing_df['MedInc'].clip(lower= 1.2, upper=10.5)               # Current Best is lower= 1.2, upper=10.5

housing_df.describe()
""")

housing_df['AveRooms'] = housing_df['AveRooms'].clip(upper=25)
housing_df['AveBedrms'] = housing_df['AveBedrms'].clip(upper=5)
housing_df['Population'] = housing_df['Population'].clip(lower= 10, upper=10000)       # Current Best is lower= 10, upper=10000
housing_df['AveOccup'] = housing_df['AveOccup'].clip(upper=10)                         # Current Best is  upper=10
housing_df['MedInc'] = housing_df['MedInc'].clip(lower= 1.2, upper=10.5)               # Current Best is lower= 1.2, upper=10.5

st.dataframe(housing_df.describe())


# Explore features with histograms and PDFs on the same chart
for feature in to_chart:
    st.image(f"pages/FE_res/post_clipping/extreme_high_low_medhouseval_post_clipping_{feature}.png", caption=f'Feature', use_container_width=True)


st.markdown("""
```python
housing_df['log_MedInc'] = np.log1p(housing_df['MedInc'])
housing_df['log_Population'] = np.log1p(housing_df['Population'])
housing_df['log_AveRooms'] = np.log1p(housing_df['AveRooms'])
housing_df['log_AveBedrms'] = np.log1p(housing_df['AveBedrms'])
housing_df['log_AveOccup'] = np.log1p(housing_df['AveOccup'])

housing_df['log_log_Population'] = np.log1p(housing_df['log_Population'])
""")
housing_df['log_MedInc'] = np.log1p(housing_df['MedInc'])
housing_df['log_Population'] = np.log1p(housing_df['Population'])
housing_df['log_AveRooms'] = np.log1p(housing_df['AveRooms'])
housing_df['log_AveBedrms'] = np.log1p(housing_df['AveBedrms'])
housing_df['log_AveOccup'] = np.log1p(housing_df['AveOccup'])

housing_df['log_log_Population'] = np.log1p(housing_df['log_Population'])
st.dataframe(housing_df)

st.markdown("### Generate Polynomial Interaction Features")
st.markdown("""
```python
x_poly = PolynomialFeatures(degree=3)  #3
new_x = x_poly.fit_transform(housing_df.drop(columns=['MedHouseVal']))
new_feature_names = x_poly.get_feature_names_out()

new_housing_df = pd.DataFrame(new_x, columns=new_feature_names)
new_housing_df['MedHouseVal'] = housing_df['MedHouseVal']
new_housing_df.to_csv('california_housing_polynomial_features.csv', index=False)
housing_df = new_housing_df.copy(deep=True)
housing_df.sample(20)
""")

housing_df = pd.read_csv('pages/FE_res/california_housing_polynomial_features.csv')
st.dataframe(housing_df.sample(20))


st.markdown("### Geohashing the Latitude and Longitude")
st.markdown("""
```python
# Create city_geohash feature from latitude and longitude
housing_df['block'] = housing_df.apply(
    lambda row: pgh.encode(row['Latitude'], row['Longitude'], precision=3), #3
    axis=1
)
 #Create region_geohash feature from latitude and longitude
housing_df['city'] = housing_df.apply(
    lambda row: pgh.encode(row['Latitude'], row['Longitude'], precision=2), #2
    axis=1
)
housing_df['region'] = housing_df.apply(
    lambda row: pgh.encode(row['Latitude'], row['Longitude'], precision=1), #2
    axis=1
)

# Convert geohash to categorical codes for model training
housing_df['block_code'] = pd.Categorical(housing_df['block']).codes
housing_df['city_code'] = pd.Categorical(housing_df['region']).codes
housing_df['region_code'] = pd.Categorical(housing_df['city']).codes


# Drop the string geohash column, keep only the numeric code
housing_df = housing_df.drop('block', axis=1)
housing_df = housing_df.drop('city', axis=1)
housing_df = housing_df.drop('region', axis=1)


housing_df = pd.get_dummies(data = housing_df, columns=['region_code'], drop_first=True) 
housing_df = pd.get_dummies(data = housing_df, columns=['city_code'], drop_first=True) 
housing_df = pd.get_dummies(data = housing_df, columns=['block_code'], drop_first=True)
""")


st.markdown("""
```python
# Create Validation Set
from sklearn.model_selection import train_test_split
df_validation, housing_df = train_test_split(housing_df, train_size=0.3, random_state=315)
housing_df = housing_df.reset_index(drop=True)
df_validation = df_validation.reset_index(drop=True)
""")

st.markdown("""
```python
# Creat a robust scaler and scale the features

Robust_scaler = RobustScaler()
scaled_housing_df = pd.DataFrame(
    Robust_scaler.fit_transform(housing_df.drop(columns=['MedHouseVal'])),
    columns=housing_df.drop(columns=['MedHouseVal']).columns
)
scaled_housing_df['MedHouseVal'] = housing_df['MedHouseVal']
housing_df = scaled_housing_df.copy(deep=True)


scaled_df_validation = pd.DataFrame(
    Robust_scaler.transform(df_validation.drop(columns=['MedHouseVal'])),
    columns=df_validation.drop(columns=['MedHouseVal']).columns
)
scaled_df_validation['MedHouseVal'] = df_validation['MedHouseVal']
df_validation = scaled_df_validation.copy(deep=True)""")


# Explore features with histograms and PDFs on the same chart
for feature in to_chart:
    st.image(f"pages/FE_res/post_scaling/extreme_high_low_medhouseval_post_scaling_{feature}.png", caption=f'Feature', use_container_width=True)

st.markdown("### Feature Selection via ElasticNet")

st.markdown("""
```python
# Feature Selection with Lasso Regression
from sklearn.linear_model import LassoCV, ElasticNetCV, RidgeCV
X = housing_df.drop('MedHouseVal', axis=1)
y = housing_df['MedHouseVal']
Elastic_cv = ElasticNetCV(cv=5)
Elastic_cv.fit(X, y)
importance = np.abs(Elastic_cv.coef_)
feature_names = X.columns

# Select features with non-zero importance
selected_features = feature_names[importance > 0.13]  # Adjust threshold as needed, 0.13 optimized for best R2 score
print("Selected features:", selected_features)
X_selected = X[selected_features]

# Evaluate model with selected features
model = LinearRegression()
scores = cross_val_score(model, X_selected, y, cv=10, scoring='r2')
print("R^2 scores with selected features:", scores)
X_selected

# Remake housing_df with selected features
housing_df = X_selected.copy(deep=True)
housing_df['MedHouseVal'] = y

# Apply feature selection to validation set
df_validation = df_validation[df_validation[selected_features].columns.tolist() + ['MedHouseVal']]""")


st.markdown("### Final Dataframe")
housing_df = pd.read_csv("pages/FE_res/california_housing_feature_engineered.csv")
st.dataframe(housing_df)
st.markdown(f"""### Final Columns: 
###### {housing_df.columns.tolist()}""")


st.markdown("""## Model Evaluation
Now we'll compare model performance on the original dataset versus your engineered dataset.

### Evaluate datasets
""")

st.markdown("""
```python
# Create linear regression model
model = LinearRegression()

# Evaluate on original dataset
scores_original = cross_val_score(
    model,
    original_housing_df.drop('MedHouseVal', axis=1),
    original_housing_df['MedHouseVal'],
    cv=10,
    scoring='r2'
)

# Evaluate on engineered dataset
scores_engineered = cross_val_score(
    model,
    housing_df.drop('MedHouseVal', axis=1),
    housing_df['MedHouseVal'],
    cv=10,
    scoring='r2'
)

scores_validation = cross_val_score(
    model,
    df_validation.drop('MedHouseVal', axis=1),
    df_validation['MedHouseVal'],
    cv=10,
    scoring='r2'
)

engineered_mean = scores_engineered.mean()
original_mean = scores_original.mean()
validation_mean = scores_validation.mean()

engineered_mean_improvement = (engineered_mean - original_mean)
validation_mean_improvement = (validation_mean - original_mean) 

print(f'\nMean improvement: {engineered_mean_improvement:.5f} R² on Engineered Set')

print(f'\nMean improvement: {validation_mean_improvement:.5f} R² on Validation Set')

""")
st.markdown("""
Mean improvement: 0.22525 R² on Engineered Set

Mean improvement: 0.22786 R² on Validation Set
""")

st.markdown("### Visualize model performance comparison")
st.markdown("""
```python
original_model = LinearRegression()
original_model.fit(original_housing_df.drop('MedHouseVal', axis=1), original_housing_df['MedHouseVal'])
original_predictions = original_model.predict(original_housing_df.drop('MedHouseVal', axis=1))

model = LinearRegression()
model.fit(housing_df.drop('MedHouseVal', axis=1), housing_df['MedHouseVal'])
predictions = model.predict(housing_df.drop('MedHouseVal', axis=1))

validation_predictions = model.predict(df_validation.drop('MedHouseVal', axis=1))


# Create boxplot comparing performance
data_to_plot = [scores_original, scores_engineered, scores_validation]
labels = ['Naive', 'Engineered', 'Validation']

fig, axs = plt.subplots(1, 2, figsize=(9,4.5))

fig.suptitle(f'Model performance comparison\nMean Improvement of {validation_mean_improvement:.2f} R² on Validation Set', fontsize=12)

axs[0].set_title('Cross validation R² scores')
axs[0].boxplot(data_to_plot, tick_labels=labels)
axs[0].set_xlabel('Dataset Type', fontsize=12)
axs[0].set_ylabel('R² score')

axs[1].set_title('Predictions vs True values')
axs[1].plot(
    original_housing_df['MedHouseVal'], original_predictions,
    'o', markersize=1, label='Naive Features', alpha=1
)

axs[1].plot(
    housing_df['MedHouseVal'], predictions,
    'o', markersize=1, label='Engineered', alpha=0.3
)

axs[1].plot(
    df_validation['MedHouseVal'], validation_predictions,
    'o', markersize=1, label='Validation', alpha=0.3
)

axs[1].plot([0, 5], [0, 5], color='black', linestyle='-', linewidth=1, label='Ideal Prediction', alpha=0.5)

axs[1].set_xlabel('True Values', fontsize=12)
axs[1].set_ylabel('Predictions')

leg = axs[1].legend(loc='upper left', markerscale=8, framealpha=1)

for lh in leg.legend_handles: 
    lh.set_alpha(1)

plt.tight_layout()
plt.savefig("model_performance_comparison.png")
""")
st.image("pages/FE_res/model_performance_comparison.png")



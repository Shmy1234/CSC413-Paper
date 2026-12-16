# Forecasting Next-Night Biological Activity for Radar Site Prioritization

## Introduction

When researchers have limited resources to closely monitor radar sites, it may be useful to determine which sites are more likely to experience unusually high biological activity on a given night. Motivated by this problem, our project investigates whether historical radar observations can be used to predict unusually high levels of nocturnal biological radar activity and help prioritize radar sites for closer monitoring.

For this task, we use the Dark Ecology Dataset, which contains historical measurements of biological activity derived from weather radar observations collected across the United States. Our models take as input a sequence of observations from the preceding 7 to 14 nights at a given station.

Our approach uses a joint LSTM model that learns both classification and regression through a shared representation. To investigate whether jointly learning these tasks improves prediction performance, we compare the joint model against standalone classification and regression LSTMs.

## Model

### Model Architecture

We implement three LSTM architectures: a classification-specific model, a regression-specific model, and a joint model that learns both tasks.

All three models use a single unidirectional LSTM layer with 32 hidden units. The original models receive three input features per night, while the calendar models receive five.

Each LSTM processes observations from the preceding 7 to 14 nights in chronological order. The hidden state corresponding to the last actual time step is passed to the relevant output heads.

- Classification head: A linear layer followed by a sigmoid function to obtain the probability of high activity.
- Regression head: A linear layer that predicts the standardized logarithmic activity rate.

![Joint LSTM architecture](figures/architecture.png)

**Figure 1:** Architecture of the joint LSTM, illustrating how the historical input sequence is processed to produce classification and regression outputs.

We also later evaluated two calendar control models that retain the joint architecture but disable one of the learning objectives. The classification control assigns a weight of zero to the regression loss, while the regression control assigns a weight of zero to the classification loss.

### Parameter Counts

An LSTM contains four gates, each with input weights, recurrent weights, and two bias vectors. For input dimension d and hidden dimension h, the total number of LSTM parameters is:

$$
4hd + 4h^2 + 8h
$$

Since our hidden dimension is 32, we have the following:

| Parameter Source | Original Models (d = 3) | Calendar Models (d = 5) |
|---|---:|---:|
| Input weights | 384 | 640 |
| Recurrent weights | 4,096 | 4,096 |
| Bias parameters | 256 | 256 |
| Total LSTM parameters | 4,736 | 4,992 |

Each linear output head contains 32 weights and one bias, contributing an additional 33 parameters.

| Model | Original | Calendar |
|---|---:|---:|
| Classification LSTM | 4,769 | 5,025 |
| Regression LSTM | 4,769 | 5,025 |
| Joint LSTM | 4,802 | 5,058 |

The calendar control models each contain 5,058 parameters because they retain both output heads, even though one learning objective is disabled.

### Example Predictions

The following examples illustrate the performance of the original joint LSTM on two actual test observations using random seed 413. The classification cutoff, selected using validation F1, is 0.1577.

| | Successful Classification | Unsuccessful Classification |
|---|---:|---:|
| Radar station | KOHX | KLSX |
| Date | September 25, 2025 | May 6, 2023 |
| Observed activity rate | 475,585 | 459,907 |
| Predicted activity rate | 17,812 | 20,118 |
| Classification score | 0.2299 | 0.1559 |
| Actual label | High activity | High activity |
| Predicted label | High activity | Not high activity |

Activity rates are expressed in cm²/km/hour. Classification and regression predictions are obtained from their respective validation selected checkpoints.

At KOHX, the classification score exceeded the selected cutoff, correctly identifying a night of high biological activity. Thus, this is a successful prediction. However, it should be noted that the regression prediction substantially underestimated the observed activity rate.

At KLSX, the classification score fell slightly below the selected cutoff, resulting in a missed high activity event. Thus, this is a unsuccessful prediction. It should also be noted that the regression prediction also substantially underestimated the observed activity rate.

## Data

### Dataset Source

We use the [Dark Ecology Dataset (v1.1.0)](https://zenodo.org/records/18433334), which contains biological activity measurements derived from weather surveillance radar observations across the United States from 1995 to 2025. Our experiments use nighttime observations from 2006 to 2025.

These measurements represent biological activity in the atmosphere, which may include birds, bats, and insects, rather than direct counts of individual animals.

### Station Selection and Seasonal Filtering

We selected the ten radar stations with the greatest valid observation coverage during the training period, subject to a minimum coverage requirement of 95%.

The selected stations are KMRX, KGYX, KCBW, KLWX, KOHX, KMKX, KLZK, KAPX, KFSD, and KLSX.

We restricted our analysis to two seasonal windows:

- Spring: March 1 to May 31.
- Fall: August 15 to November 30.

### Data Preprocessing

In order to account for differences in observation duration, we calculate the biological activity rate by dividing integrated biological reflectivity traffic by the observation duration in hours. The resulting activity rate is measured in cm²/km/hour.

For each station, we calculate the 90th percentile of its valid training activity rates across both seasons. A night is classified as having high activity if its activity rate strictly exceeds this threshold.

It should be noted that observations are considered invalid if their traffic values or observation durations are invalid, or if more than 5% of radar data is missing.

Activity rates and station thresholds are transformed using log(1 + x) and standardized using the mean and standard deviation of the logarithmically transformed valid training activity rates. The same normalization statistics are applied to validation and test observations.

Each original input sequence contains three features:

- Standardized logarithmic biological activity rate.
- Binary missingness indicator (1 for missing or invalid observations, 0 otherwise).
- Standardized logarithmic station activity threshold.

Missing activity values are represented by zero after standardization, with the missingness indicator distinguishing them from valid observations.

Now, let d be the target night's day of year, and D be the number of days in that year (either 365 or 366). For the calendar experiments, we introduce two additional features:

- sin(2π(d − 1)/D)
- cos(2π(d − 1)/D)

These features are repeated across the actual time steps of each input sequence.

### Sequence Construction

Each example consists of observations from the preceding 7 to 14 consecutive calendar nights at the same radar station, within the same year and season.

For each valid target night, we randomly select one eligible sequence length. Sequences must contain at least 75% valid historical observations.

All sequences are padded with zeros on the right to a maximum length of 14. Their original lengths are retained so that the models use the hidden state corresponding to the final actual time step rather than a padding position.

### Dataset Splits and Summary Statistics

We divide the dataset chronologically to evaluate the models on observations occurring after the training period.

| Statistic | Training | Validation | Test |
|---|---:|---:|---:|
| Years | 2006–2019 | 2020–2022 | 2023–2025 |
| Number of sequences | 25,706 | 5,380 | 5,486 |
| High activity examples | 2,765 | 576 | 541 |
| High activity percentage | 10.76% | 10.71% | 9.86% |
| Mean sequence length | 10.34 | 10.35 | 10.35 |
| Missing input observations | 1.01% | 0.76% | 0.87% |
| Median target activity rate | 4,182.82 | 3,560.33 | 3,631.77 |

The preprocessing implementation is available in `preprocessing.py`. Configuration settings, normalization statistics, and station thresholds are provided in the `configs/` and `metadata/` folders.

### Exploratory Data Analysis

![Exploratory data analysis](figures/eda_figure.png)

**Figure 2:** Distribution of training activity rates, seasonal activity patterns, station specific activity thresholds, and percentages of missing input nights across stations and years.

## Training

### Training Configuration

The classification model uses binary cross entropy with logits as its loss function, while the regression model uses mean squared error on standardized logarithmic activity rates. The joint model combines both losses with equal weights.

All primary models were trained using the following settings:

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 64 |
| Epochs | 40 |
| Hidden dimension | 32 |
| LSTM layers | 1 |
| Weight decay | 0 |
| Random seeds | 413, 414, 415 |

Checkpoints were selected using validation AP for classification and validation MAE for regression. Classification cutoffs were selected to maximize validation F1.

### Hyperparameter Tuning

We investigated three learning rates: 0.0003, 0.001, and 0.003. We retained a common learning rate of 0.001 across the main experiments to maintain consistent training settings for model comparisons.

Although the learning rate comparisons considered validation performance, the regression notebook also displayed test scores during tuning.

### Training Curves

![Mean training and validation loss for the joint LSTM](figures/joint_training_curves.png)

**Figure 3:** Mean training and validation loss across three random seeds for the joint LSTM with and without calendar features.

## Results

### Evaluation Metrics

We use average precision (AP) as our primary classification metric because high activity nights are uncommon. We also report precision, recall, and F1 at cutoffs selected to maximize validation F1.

Regression errors are measured in the original activity rate units using mean absolute error (MAE) and root mean squared error (RMSE).

Results for the LSTM models are averaged across three random seeds. We selected checkpoints separately for each task using validation scores.

We compare our models against constant, persistence, and seasonal baselines, along with additional mean and median baselines for regression.

### Baselines

We use baselines to determine how much the models improve upon recent activity and seasonal patterns. They are as follows:

- Constant: Uses the training event frequency.
- Persistence: Uses the most recent valid observation.
- Seasonal: Uses training observations from the same station and season within 14 calendar days of the target date. Classification uses the historical frequency of high activity, while regression uses the mean activity rate.

### Classification Results

| Model | AP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Constant | 0.0986 | 0.0986 | **1.0000** | 0.1795 |
| Persistence | 0.2573 | 0.2086 | 0.5989 | 0.3095 |
| Seasonal | 0.2843 | 0.2436 | 0.6636 | 0.3563 |
| Classification LSTM | 0.2745 | 0.2449 | 0.5730 | 0.3391 |
| Joint LSTM | 0.2801 | 0.2414 | 0.5866 | 0.3415 |
| Calendar classification | 0.3083 | **0.2970** | 0.5028 | 0.3730 |
| Calendar joint | **0.3088** | 0.2812 | 0.6118 | **0.3851** |
| Calendar classification control | 0.3065 | 0.2960 | 0.5441 | 0.3810 |

Across three seeds, joint training raised average precision from 0.2745 to 0.2801. However, the 95% paired bootstrap confidence interval for this difference included zero, making the improvement inconclusive.

While seasonal frequency beat both original classifiers on AP at 0.2843, adding the day of year raised joint AP to 0.3088.

### Regression Results

| Model | MAE | RMSE |
|---|---:|---:|
| Training mean | 19,516.53 | 33,410.36 |
| Training median | 15,448.40 | 35,511.19 |
| Station median | 14,933.49 | 34,560.74 |
| Station weekly median | 13,236.64 | 31,160.01 |
| Persistence | 17,015.24 | 37,809.59 |
| Seasonal mean | 15,610.65 | **29,499.07** |
| Regression LSTM | 13,108.35 | 31,851.37 |
| Joint LSTM | 13,118.13 | 31,924.91 |
| Calendar regression | 12,757.68 | 30,962.55 |
| Calendar joint | 12,757.90 | 30,827.89 |
| Calendar regression control | **12,730.52** | 30,733.30 |

Joint training slightly worsened MAE from 13,108.35 to 13,118.13. Adding the day of year lowered joint MAE to 12,757.90.

We only introduced calendar features after examining the initial test results, so these findings remain exploratory.

### Discussion of Performance

Our results suggest that jointly learning classification and regression does not provide a clear advantage over learning these tasks independently.

Both the classification LSTM and the joint LSTM outperformed the persistence baseline on our primary metric, AP, as well as the secondary metrics of precision and F1. This suggests that historical sequences have useful predictive information that goes beyond the most recent observation. We found that incorporating calendar features in the LSTMs resulted in more substantial improvements in classification AP and regression MAE than jointly learning the two tasks.

Although all LSTM configurations evaluated for regression achieved lower MAE values than the seasonal mean baseline, the latter attained the lowest RMSE across all evaluated regression methods. This finding, combined with the fact that RMSE places more emphasis on large prediction errors, suggests that our LSTMs may struggle to predict extreme levels of biological activity. A possible reason for this is that minimizing mean squared error on activity values that have been logarithmically transformed may reduce the influence of extreme observations during training.

## Ethical Considerations

The Dark Ecology Dataset measures biological radar activity, which may include birds, bats, and insects. Since the radar measurements used in this project do not distinguish individual animal species, the models cannot determine whether high biological activity represents bird migration specifically.

Incorrect predictions could affect how researchers allocate monitoring resources. False positives may cause researchers to prioritize radar sites with relatively low biological activity, while false negatives may cause researchers to overlook periods of unusually high biological activity.

Missing observations, differences in radar coverage, and the selection of stations with more complete data may also affect prediction reliability and limit how well the results generalize to other radar stations.

## Authors

Sahil Regonda: Responsible for the joint model implementation, control experiments, and model evaluation. Wrote the Model Architecture, Results, Ethical Considerations, and Conclusion sections of the paper.

Prem Patel: Responsible for regression model implementation, regression baselines, and exploratory data analysis. Wrote the Background and Related Work, Data, and Limitations sections of the paper.

Arjun Jayakrishna: Responsible for data preprocessing, classification baselines, classification model implementation, and combined model analysis. Wrote the Abstract, Introduction, and Discussion sections of the paper.
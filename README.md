Forecasting biological activity at radar stations

We compared a joint LSTM with separate LSTMs to predict the next night’s activity and see if it would exceed each station’s 90th percentile from training.

Data

Each forecast used 7 to 14 nights from one of ten Dark Ecology stations, Zenodo 18433334. We flagged missing values and standardized rates and thresholds after applying a log transformation.

We used 25,706 observations for training, 2006 to 2019, 5,380 for validation, 2020 to 2022, and 5,486 for testing, 2023 to 2025.


Model and training

![The LSTM sends its last nonpadding hidden state to separate classification and regression outputs.](figures/architecture.png)

Each output adds 33 parameters to the LSTM’s 4,736, giving 4,769 per separate model and 4,802 jointly. Adding the day of year introduces 256 more weights.

We compared three Adam learning rates on validation data and kept 0.001 for 40 epochs, although the regression notebook also displayed test scores during tuning.

![Mean training and validation loss over three seeds for the joint LSTM with and without calendar inputs.](figures/joint_training_curves.png)

Results

We selected checkpoints separately for each task using validation scores. Across three seeds, joint training raised average precision (AP) from 0.2745 to 0.2801 but slightly worsened mean absolute error (MAE) from 13,108 to 13,118.

While seasonal frequency beat both original classifiers at 0.2843 AP, adding the day of year raised joint AP to 0.3088 and lowered MAE to 12,758. We only tried this after seeing the initial test results.

With seed 413 and a cutoff of 0.1577, the joint classifier flagged high activity at KOHX on September 25, 2025 but missed it at KLSX on May 6, 2023.

Since the original joint model underestimated all 541 unusually active nights, relying on its forecasts alone could leave busy sites unmonitored.


Contributions

Sahil Regonda was responsible for the joint model, evaluation, results and conclusion.

Prem Patel was responsible for regression and limitations.

Arjun Jayakrishna was responsible for preprocessing, baselines, classification, combined analysis and discussion.

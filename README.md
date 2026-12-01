# vignette-cnn-time-series
Time series forecasting using convolutional neural networks

## Contributors
Aaron Tang, Jacob Low, Hannah Nguyen, Hannah Damm

## Abstract

This project uses convolutional neural networks to conduct temporal forecasts of soil temperatures from station H17K-1 20 cm below its surface. It utilizes dialated causal convolution layers to perform the time series analysis and sliding window training splits to optimize the training process and suit it for forecasting. Overall, we achieved an MAE of 1.06°C, which performed greater than simply taking the last measurement to predict. 

## Repository Contents

```text
vignette-cnn-time-series/
├── cnn_time_series.ipynb
├── README.md
├── data/
│   ├── H17K-1_0.2m_daily.csv
│   └── USArray_Ground_Temperature_1680/
├── graphs/
│   ├── forecast_results.png
│   └── forecast_results_averages.png
└── scripts/
    ├── model.py
    └── preprocessing.py
```

## References

https://jeddy92.github.io/ts_seq2seq_conv/

https://pmc.ncbi.nlm.nih.gov/articles/PMC7597190/
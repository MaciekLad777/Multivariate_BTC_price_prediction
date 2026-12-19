# Multivariate BTC Price Prediction

**Sequential model for BTC/USD forecasting using cryptocurrency, sentiment, and macroeconomic data.**

This project focuses on building a sequential machine learning model to predict BTC/USD prices. It includes multivariate data collection, preprocessing, detailed analysis, and training/testing of the final model.

---

## Data Sources

1. **BTC/USD Price** – Core target variable.

2. **Cryptocurrency Prices (USD)**  
   - AVAX – Avalanche  
   - BCH – Bitcoin Cash  
   - BNB – Binance Coin  
   - DOGE – Dogecoin  
   - ETH – Ethereum  

3. **Buyer Sentiment Index**  
   - Indicates market optimism towards BTC.  
   - Source: [Alternative.me Crypto API](https://alternative.me/crypto/api/)

4. **Twitter Sentiment**  
   - Tweets related to BTC, analyzed for sentiment scores.  
   - *Note: Module abandoned due to insufficient tweet volume.*

5. **BTC vs Major Fiat Currencies**  
   - CAD, CNY, EUR, GBP, JPY – Comparative BTC pricing.  

6. **Market Volume**  
   - Value of transactions executed using BTC.

7. **Stock Market Indices**  
   - NYSE, NASDAQ, LSE – Traditional financial indicators included as predictors.

---

## Project Structure

1. **`CRYPTO_data_preprocessing.ipynb`**  
   - Data collection, cleanup, transformation.  
   - Handling missing values and formatting time series.

2. **`CRYPTO_model_training.ipynb`**  
   - Feature analysis and model experimentation.  
   - Final model selection and evaluation.

3. **`CRYPTO_volume_model.ipynb`**  
   - Predictive modeling for missing **Market Volume** values.

4. **`CRYPTO_twitter_sentiment.ipynb`**  
   - Natural language analysis of tweet sentiment.  
   - *Abandoned due to limited dataset.*

---

## Planned Enhancements

1. **Gold Price**  
   - Incorporate historical and real-time gold pricing for economic comparison.

2. **Macroeconomic Indicators**  
   - **Interest Rates** – Actual and predicted changes (FOMC forecasts).  
   - **Unemployment Rate** – Economic health proxy.  
   - **Job Openings** – Labor market activity.  
   - **CPI / CPI Inflation** – Inflation tracking.  
   - **ISM Index (Manufacturing/Non-manufacturing)** – Sentiment-based economic indicator.  
     - Source: [ISM Explained (PL)](https://warsztatanalityka.pl/ism-index-najwazniejsze-informacje-dla-inwestora/)
   - **BTC Market Cap / Total3 (Excluding Stables)** – BTC's relative dominance in the crypto market.
   - Total3 Indicator
   - 

---

## Summary

This project implements a structured multivariate approach to BTC price forecasting, combining market sentiment, financial indicators, and economic data. Future updates aim to improve prediction robustness through additional macroeconomic signals and market dynamics.


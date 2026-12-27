# Real-Time Credit Card Fraud Detection with Kafka

A streaming anomaly detection system that scores credit card transactions one by one as they arrive through Apache Kafka. Two unsupervised models, an Isolation Forest and an Autoencoder, flag transactions that look unusual.

The main result is honest rather than impressive. The streaming pipeline works in real time, but on this dataset neither model detects fraud much better than chance. The evaluation section explains why, and the last section lists what would need to change.

## What the system does

1. A Kafka **producer** reads transactions from the dataset and sends them to a Kafka topic one at a time.
2. A Kafka **consumer** reads each transaction, preprocesses it (scaling and encoding) and passes it to both models.
3. Each model returns an anomaly score and a normal/anomaly label, and the consumer logs the prediction.

Average processing time is under 0.1 seconds per transaction.

## Results

All numbers are on the held-out test set.

| Metric | Isolation Forest | Autoencoder |
|---|---|---|
| Accuracy | 89.39% | 94.03% |
| Precision | 0.0103 | 0.0090 |
| Recall | 0.0939 | 0.0423 |
| F1-score | 0.0185 | 0.0148 |

### How to read these numbers

- **Accuracy is misleading here.** About 99% of transactions are normal, so a model that labels everything "normal" would score about 99% accuracy while catching no fraud at all.
- **Precision of about 0.01 means about 99% of flagged transactions are false alarms.** Only about 1 in 100 flagged transactions is actually fraud.
- **Recall of 0.09 and 0.04 means the models catch about 9% and 4% of real frauds.**
- **Both models perform close to chance.** The Isolation Forest flags about 10% of transactions (contamination = 0.1), and the Autoencoder flags about 5% (threshold at the 95th percentile). A detector that flagged the same share of transactions at random would catch about the same share of frauds, with about 1% precision, because about 1% of all transactions are fraud. The models' precision and recall are close to those random values.

### Why performance is low

- **Few, weak features.** Each transaction has only an amount, a merchant ID, a transaction type and a location. With these features, fraudulent and normal transactions look very similar.
- **Strong class imbalance.** With about 1% fraud, even a small false positive rate produces many more false alarms than true detections.
- **Unsupervised models.** Neither model sees fraud labels during training. They can only flag transactions that look unusual, and on this dataset fraud does not look unusual.

## Evaluation included

The evaluation goes beyond accuracy, so the weak results above can be trusted rather than hidden.

- ROC-AUC and precision-recall curves, which suit imbalanced data better than accuracy.
- Confusion matrices with a breakdown of false positives and false negatives.
- Baselines: an all-normal classifier, a random classifier and Local Outlier Factor (LOF).
- Threshold sensitivity at the 90th, 95th and 99th percentiles, and tuning of the Isolation Forest contamination parameter.
- Five repeated runs per configuration, reported as mean ± standard deviation.
- An ensemble that flags a transaction if either model flags it (OR rule).
- A supervised baseline with SMOTE oversampling, for comparison with the unsupervised models.

## Models

### Isolation Forest

- Builds random trees that split the data on random features and values.
- Unusual points are isolated in fewer splits, so a shorter path means a higher anomaly score.
- Trained with contamination = 0.1, so it flags about 10% of transactions.
- Fast to train and to run, and needs no labels.

### Autoencoder

- A neural network (scikit-learn) that learns to reconstruct normal transactions. Architecture: input → 64 → 32 → 16 → 32 → 64 → output.
- Trained only on normal transactions (label = 0).
- The anomaly score is the reconstruction error. Transactions above the 95th percentile of normal reconstruction errors are flagged.

## Dataset

- 100,000 credit card transactions.
- Features: Amount, MerchantID, TransactionType (purchase or refund) and Location.
- Labels: 0 = normal, 1 = fraud. About 1% of transactions are fraud.

Preprocessing:

- Dropped non-predictive columns (TransactionID, Date).
- Dropped rows with missing values.
- Encoded TransactionType and Location.
- Scaled features with StandardScaler.

## System architecture

```
Dataset (CSV)
     ↓
Kafka producer  →  Kafka topic
                        ↓
                  Kafka consumer
                        ↓
          Preprocessing (scaling, encoding)
                ↓                 ↓
       Isolation Forest      Autoencoder
          (score 1)           (score 2)
                ↓                 ↓
          Log prediction (ID, scores, labels)
```

## Project structure

```
project/
├── data/
│   ├── credit_card_fraud_dataset.csv   # Raw dataset (100k transactions)
│   ├── X_train.npy, X_test.npy         # Preprocessed features
│   └── y_train.npy, y_test.npy         # Labels
├── models/                             # Trained models, preprocessors and plots
│   ├── isolation_forest.pkl
│   ├── autoencoder.pkl
│   ├── scaler.pkl
│   ├── le_type.pkl
│   ├── le_location.pkl
│   └── *_confusion_matrix.png, *_scores.png
├── producer/producer.py                # Sends transactions to Kafka
├── consumer/consumer.py                # Reads transactions and scores them
├── training/
│   ├── train_models.py                 # Main training pipeline
│   ├── isolation_forest.py
│   └── autoencoder.py
├── utils/data_preprocessing.py         # Loading, cleaning, encoding, scaling
├── requirements.txt
├── docker-compose.yml                  # Kafka and Zookeeper
└── README.md
```

## How to run

### 1. Install dependencies

From the project folder:

```
pip install -r requirements.txt
```

Main packages: numpy, pandas, scikit-learn, kafka-python, joblib, matplotlib, seaborn.

### 2. Start Kafka

```
docker-compose up -d
docker-compose ps
```

This starts Zookeeper on port 2181 and Kafka on port 9092.

### 3. Train the models (optional)

Trained models are already saved in `models/`. To retrain:

```
cd training
python train_models.py
```

### 4. Run the real-time system

Terminal 1, start the consumer:

```
cd consumer
python consumer.py
```

Terminal 2, start the producer:

```
cd producer
python producer.py
```

The producer sends all 100,000 transactions, and the consumer scores each one as it arrives. Example consumer output:

```
INFO:__main__:Received: {'TransactionID': 1, 'Amount': 4189.27, ...}
INFO:__main__:Prediction: {'IsoForest_Anomaly': 0, 'Autoencoder_Anomaly': 0, ...}
```

Throughput is about 10 to 50 transactions per second, depending on hardware, so the full dataset takes from about 30 minutes to about 3 hours.

## Troubleshooting

| Issue | Solution |
|---|---|
| Kafka connection refused | Make sure Docker is running: `docker-compose ps` |
| Models not found | Train them first: `cd training && python train_models.py` |
| Module not found | Install dependencies: `pip install -r requirements.txt` |
| Out of memory | Slow the producer down, for example with `time.sleep()` between messages |

## Limitations and next steps

What works:

- A complete streaming pipeline from Kafka to real-time predictions.
- An evaluation that shows the true performance instead of a misleading accuracy number.

What would need to change before this could detect fraud in practice:

1. **Better features.** Spending velocity, a user's usual amounts and locations, device information, merchant category codes and time of day.
2. **Labels.** A supervised model trained on labeled fraud would likely do much better than unsupervised anomaly detection.
3. **Thresholds set by cost.** The right threshold depends on how much a missed fraud costs compared with a false alarm.
4. **A feedback loop and monitoring.** Retrain on confirmed cases and watch for changes in the score distribution over time.

## Author

Alisher Amangeldi, Astana IT University

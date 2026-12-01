# Detecting Algorithmically Generated Malware Domains: Feature-Based vs Character-Level Deep Learning

## Abstract

Many malware families use Domain Generation Algorithms (DGAs) to create large numbers of pseudo-random domain names for reaching their command-and-control servers, which makes static blocklists ineffective. This project builds and compares two machine learning approaches for telling DGA-generated domains apart from legitimate ones.

The first approach extracts hand-made lexical features (domain length, Shannon entropy, vowel-consonant ratio, digit ratio and character n-gram statistics) and classifies them with **Random Forest** and **XGBoost**. The second approach learns directly from raw domain characters using **character-level LSTM and 1D-CNN** models, with no manual feature engineering.

Both are trained on legitimate domains from the **Tranco** top sites list and DGA domains from public malware datasets. They are evaluated on accuracy, precision, recall, F1-score and ROC-AUC, along with inference speed and model size. The results show the trade-off between interpretable, lightweight feature-based models and more accurate but heavier deep learning models for real-world DNS threat detection. The system is packaged with a simple web demo that classifies any domain in real time.

## Purpose of This Project

This project is **not** meant to be the most complex ML project possible. Its goal is to **understand the core concepts of machine learning clearly** by building a complete project end to end, where I understand and can explain **100% of every step**:

- Collecting, cleaning and labeling data
- Feature engineering, and why each feature helps
- Train/test splits and avoiding data leakage
- Classical ML models (Random Forest, XGBoost) and how they make decisions
- Deep learning basics (embeddings, LSTM, 1D-CNN) on raw text
- Choosing the right evaluation metrics, especially for security problems
- Comparing models fairly and interpreting the results
- Deploying a trained model as a simple, usable demo

The focus is on **depth of understanding over breadth of complexity**. Every design choice in this project should be one I can justify and explain.

## Tech Stack

Python · pandas · scikit-learn · XGBoost · PyTorch · matplotlib · Streamlit

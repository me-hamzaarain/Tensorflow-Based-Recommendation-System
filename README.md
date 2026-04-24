# 🎬 TensorFlow-Based Movie Recommendation System

[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)](https://www.tensorflow.org/)
[![Python](https://img.shields.io/badge/Python-3.8+-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A **Two-Tower Neural Collaborative Filtering** model built with TensorFlow/Keras to predict user preferences on the MovieLens 100K dataset. The system learns dense embeddings for users and movies, then uses dot product similarity to recommend movies a user is likely to enjoy (rating ≥ 4).

---

## 📌 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Project Structure](#project-structure)
- [Installation & Usage](#installation--usage)
- [Results](#results)
- [Example Recommendations](#example-recommendations)
- [Future Improvements](#future-improvements)
- [License](#license)

---

## 🔍 Overview
Recommender systems are crucial for personalization. This project implements a **neural collaborative filtering approach** using dual embedding towers:
- **User tower**: maps user ID to a dense vector.
- **Movie tower**: maps movie ID to a dense vector.

The relevance score between a user and a movie is the dot product of their embeddings, passed through a sigmoid to output the probability of a "like". The model is trained as a binary classifier (like/dislike) using the MovieLens 100K dataset.

---

## 📊 Dataset
**MovieLens 100K** ([GroupLens](https://grouplens.org/datasets/movielens/100k/)) contains 100,000 ratings from 943 users on 1,682 movies. Each rating is an integer from 1 to 5.

- **Preprocessing**:
  - Ratings < 4 → `liked = 0`
  - Ratings ≥ 4 → `liked = 1`
  - User and movie IDs are mapped to contiguous indices for embedding layers.
  - Timestamp column is dropped.
  - Train/test split: 80/20.

---

## 🧠 Methodology

### Model Architecture (Two-Tower)

User ID ──→ Embedding(943×32) ──→ Flatten ──┐
├─ Dot Product ──→ Sigmoid ──→ Probability (like)
Movie ID ─→ Embedding(1682×32) ──→ Flatten ─┘

- **Embedding dimension**: 32
- **Loss**: Binary cross-entropy
- **Optimizer**: Adam
- **Epochs**: 20
- **Batch size**: 64

### Evaluation Metrics
- **Precision@10**: Fraction of top‑10 recommended movies that the user actually liked.
- **Recall@10**: Fraction of the user’s liked movies that appear in the top‑10 recommendations.

---

## 📁 Project Structure
.
├── TensorFlow_Based_Recommendation_System.ipynb # Main notebook
├── README.md # This file
└── requirements.txt # Dependencies


**Key functions** in the notebook:
- `recommend_for_user()` – uses embedding dot products to get top‑K movies.
- `recommend_for_user_with_model()` – uses model prediction over all movies.
- `precision_recall_at_k()` – computes evaluation metrics.

---

## ⚙️ Installation & Usage

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/movie-recommender-tensorflow.git
cd movie-recommender-tensorflow

pip install -r requirements.txt

user_id = 1
recommendations = recommend_for_user(user_id, k=5)
for movie_id, title in recommendations:
    print(movie_id, title)
```

# VAE-Based Hybrid Language Music Clustering

An unsupervised learning pipeline using Variational Autoencoders (VAE) for clustering hybrid-language music tracks (English + Bangla). Extracts latent representations from audio features and lyrics embeddings, then performs clustering with multiple algorithms and evaluates against several baselines.

## Project Structure

```
Project/
├── data/
│   ├── audio/                      # GTZAN + Bangla audio (Not used, downloaded at runtime)
│   └── lyrics/                     # Lyrics data (Not used, downloaded at runtime)
├── notebooks/
│   └── exploratory.ipynb           # Main notebook - run on Google Colab
├── src/
│   ├── __init__.py
│   ├── vae.py                      # BasicVAE, ConvVAE, BetaVAE, CVAE
│   ├── dataset.py                  # Data downloading, feature extraction, PyTorch datasets
│   ├── clustering.py               # K-Means, Agglomerative, DBSCAN, baselines
│   └── evaluation.py               # Metrics (Silhouette, ARI, NMI, etc.) + visualizations
├── results/
│   ├── latent_visualization/       # Saved figures
│   └── clustering_metrics.csv      # All metrics across methods
├── README.md
└── requirements.txt
```

## Datasets

| Dataset          | Description                                                                    |
| ---------------- | ------------------------------------------------------------------------------ |
| **GTZAN**        | 1000 audio tracks across 10 genres (30s each). Downloaded from Kaggle.         |
| **Bangla Music** | Synthetic/simulated Bangla audio features for hybrid-language evaluation.      |
| **Lyrics**       | English lyrics from Kaggle + synthetic Bangla lyrics for embedding extraction. |

## Setup & Running on Google Colab

1. Clone this repository or upload to Google Drive.
2. Open `notebooks/exploratory.ipynb` in Google Colab.
3. Run cells sequentially - the notebook handles:
   - Installing dependencies
   - Downloading datasets
   - Feature extraction, model training, clustering, and evaluation

## Tasks Implemented

### Easy Task

- Basic VAE on MFCC features → K-Means clustering → t-SNE/UMAP visualization
- Baseline comparison: PCA + K-Means
- Metrics: Silhouette Score, Calinski-Harabasz Index

### Medium Task

- Convolutional VAE on mel-spectrograms
- Hybrid features: audio latent + lyrics embeddings
- Multiple clustering algorithms: K-Means, Agglomerative, DBSCAN
- Metrics: Silhouette, Davies-Bouldin, ARI

### Hard Task

- Beta-VAE for disentangled representations
- Conditional VAE (CVAE) conditioned on language
- Multi-modal clustering: audio + lyrics + genre
- Full evaluation: Silhouette, NMI, ARI, Purity, DB, CH
- Comprehensive baseline comparison (5+ methods)

## Metrics

| Metric                              | Higher Better? |
| ----------------------------------- | -------------- |
| Silhouette Score                    | Yes            |
| Calinski-Harabasz Index             | Yes            |
| Davies-Bouldin Index                | No             |
| Adjusted Rand Index (ARI)           | Yes            |
| Normalized Mutual Information (NMI) | Yes            |
| Cluster Purity                      | Yes            |

## Requirements

See `requirements.txt`. Key dependencies: PyTorch, librosa, sentence-transformers, scikit-learn, umap-learn.

import sys
import os

_src_dir = os.path.dirname(os.path.abspath(__file__))
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset


# Core Clustering Algorithms

def run_kmeans(features, n_clusters=10, random_state=42):
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(features)
    return labels, kmeans


def run_agglomerative(features, n_clusters=10, linkage='ward'):
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = agg.fit_predict(features)
    return labels, agg


def run_dbscan(features, eps=0.5, min_samples=5):
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(features)
    return labels, dbscan


# Baseline Methods

def run_pca_kmeans(features, n_components=10, n_clusters=10, random_state=42):
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    pca = PCA(n_components=n_components, random_state=random_state)
    pca_features = pca.fit_transform(features_scaled)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(pca_features)

    print(f"PCA explained variance ratio: {pca.explained_variance_ratio_.sum():.4f}")
    return labels, pca_features, pca, kmeans


def run_autoencoder_kmeans(features, hidden_dim=256, latent_dim=32, n_clusters=10,
                           epochs=50, lr=1e-3, batch_size=64, device='cpu',
                           random_state=42):
    from vae import SimpleAutoencoder, train_autoencoder, extract_autoencoder_latent

    input_dim = features.shape[1]
    model = SimpleAutoencoder(input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim)

    # Create dataset and dataloader
    tensor_data = torch.FloatTensor(features)
    dataset = TensorDataset(tensor_data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Train autoencoder
    train_autoencoder(model, dataloader, epochs=epochs, lr=lr, device=device)

    # Extract latent features
    eval_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    latent_features = extract_autoencoder_latent(model, eval_loader, device=device)

    # Cluster
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(latent_features)

    return labels, latent_features


def run_spectral_clustering(features, n_clusters=10, random_state=42):
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    spectral = SpectralClustering(n_clusters=n_clusters, random_state=random_state,
                                  affinity='rbf', n_init=10)
    labels = spectral.fit_predict(features_scaled)
    return labels, spectral


# Optimal Cluster Selection

def find_optimal_clusters(features, max_k=15, random_state=42):
    inertias = []
    silhouette_scores = []
    k_range = range(2, max_k + 1)

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(features)
        inertias.append(kmeans.inertia_)
        sil_score = silhouette_score(features, labels)
        silhouette_scores.append(sil_score)

    best_k = list(k_range)[np.argmax(silhouette_scores)]

    return {
        'k_range': list(k_range),
        'inertias': inertias,
        'silhouette_scores': silhouette_scores,
        'best_k': best_k,
    }


def tune_dbscan(features, eps_range=None, min_samples_range=None):
    if eps_range is None:
        eps_range = np.arange(0.3, 2.0, 0.1)
    if min_samples_range is None:
        min_samples_range = [3, 5, 7, 10]

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    results = []
    best_score = -1
    best_params = {'eps': 0.5, 'min_samples': 5}

    for eps in eps_range:
        for min_samples in min_samples_range:
            labels, _ = run_dbscan(features_scaled, eps=eps, min_samples=min_samples)
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

            if n_clusters >= 2:
                # Exclude noise points for silhouette
                mask = labels != -1
                if mask.sum() > n_clusters:
                    score = silhouette_score(features_scaled[mask], labels[mask])
                    results.append((eps, min_samples, n_clusters, score))
                    if score > best_score:
                        best_score = score
                        best_params = {'eps': eps, 'min_samples': min_samples}

    return best_params, results

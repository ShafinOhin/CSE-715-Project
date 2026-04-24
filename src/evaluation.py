import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.manifold import TSNE


# Clustering Metrics

def compute_silhouette(features, labels):
    n_clusters = len(set(labels) - {-1})
    if n_clusters < 2:
        return -1.0
    # Exclude noise points
    mask = labels != -1
    if mask.sum() < 2:
        return -1.0
    return silhouette_score(features[mask], labels[mask])


def compute_calinski_harabasz(features, labels):
    n_clusters = len(set(labels) - {-1})
    if n_clusters < 2:
        return 0.0
    mask = labels != -1
    return calinski_harabasz_score(features[mask], labels[mask])


def compute_davies_bouldin(features, labels):
    n_clusters = len(set(labels) - {-1})
    if n_clusters < 2:
        return float('inf')
    mask = labels != -1
    return davies_bouldin_score(features[mask], labels[mask])


def compute_ari(true_labels, pred_labels):
    return adjusted_rand_score(true_labels, pred_labels)


def compute_nmi(true_labels, pred_labels):
    return normalized_mutual_info_score(true_labels, pred_labels)


def compute_purity(true_labels, pred_labels):
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)

    # Map string labels to ints if needed
    if true_labels.dtype.kind in ('U', 'S', 'O'):
        unique_true = sorted(set(true_labels))
        true_map = {l: i for i, l in enumerate(unique_true)}
        true_labels = np.array([true_map[l] for l in true_labels])

    if pred_labels.dtype.kind in ('U', 'S', 'O'):
        unique_pred = sorted(set(pred_labels))
        pred_map = {l: i for i, l in enumerate(unique_pred)}
        pred_labels = np.array([pred_map[l] for l in pred_labels])

    n = len(true_labels)
    clusters = set(pred_labels)
    purity_sum = 0

    for cluster in clusters:
        if cluster == -1:  # Skip noise
            continue
        cluster_mask = pred_labels == cluster
        true_in_cluster = true_labels[cluster_mask]
        if len(true_in_cluster) > 0:
            # Count of most common true label in this cluster
            values, counts = np.unique(true_in_cluster, return_counts=True)
            purity_sum += counts.max()

    return purity_sum / n if n > 0 else 0.0


def compute_all_metrics(features, pred_labels, true_labels=None):
    pred_labels = np.array(pred_labels)
    metrics = {}

    # Unsupervised metrics (always computable)
    metrics['Silhouette Score'] = compute_silhouette(features, pred_labels)
    metrics['Calinski-Harabasz Index'] = compute_calinski_harabasz(features, pred_labels)
    metrics['Davies-Bouldin Index'] = compute_davies_bouldin(features, pred_labels)

    # Supervised metrics (when true labels available)
    if true_labels is not None:
        true_labels = np.array(true_labels)
        metrics['Adjusted Rand Index'] = compute_ari(true_labels, pred_labels)
        metrics['Normalized Mutual Info'] = compute_nmi(true_labels, pred_labels)
        metrics['Cluster Purity'] = compute_purity(true_labels, pred_labels)

    return metrics


# Visualization Functions

def plot_tsne(features, labels, title="t-SNE Visualization", save_path=None,
              figsize=(10, 8), perplexity=30, random_state=42):
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state, n_iter=1000)
    features_2d = tsne.fit_transform(features)

    fig, ax = plt.subplots(figsize=figsize)

    unique_labels = sorted(set(labels))
    palette = sns.color_palette("husl", len(unique_labels))

    for i, label in enumerate(unique_labels):
        mask = np.array(labels) == label
        ax.scatter(features_2d[mask, 0], features_2d[mask, 1],
                   c=[palette[i]], label=str(label), alpha=0.7, s=30)

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("t-SNE Component 1")
    ax.set_ylabel("t-SNE Component 2")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()

    return features_2d


def plot_umap(features, labels, title="UMAP Visualization", save_path=None,
              figsize=(10, 8), n_neighbors=15, min_dist=0.1, random_state=42):
    import umap

    reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors,
                         min_dist=min_dist, random_state=random_state)
    features_2d = reducer.fit_transform(features)

    fig, ax = plt.subplots(figsize=figsize)

    unique_labels = sorted(set(labels))
    palette = sns.color_palette("husl", len(unique_labels))

    for i, label in enumerate(unique_labels):
        mask = np.array(labels) == label
        ax.scatter(features_2d[mask, 0], features_2d[mask, 1],
                   c=[palette[i]], label=str(label), alpha=0.7, s=30)

    ax.set_title(title, fontsize=14)
    ax.set_xlabel("UMAP Component 1")
    ax.set_ylabel("UMAP Component 2")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()

    return features_2d


def plot_latent_space(latent_features, labels, method='tsne', title=None,
                      save_path=None, **kwargs):
    if title is None:
        title = f"Latent Space ({method.upper()})"

    if method == 'tsne':
        return plot_tsne(latent_features, labels, title=title,
                         save_path=save_path, **kwargs)
    elif method == 'umap':
        return plot_umap(latent_features, labels, title=title,
                         save_path=save_path, **kwargs)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'tsne' or 'umap'.")


def plot_cluster_distribution(pred_labels, true_labels, label_name="Genre",
                              title="Cluster Distribution", save_path=None,
                              figsize=(12, 6)):
    pred_labels = np.array(pred_labels)
    true_labels = np.array(true_labels)

    # Build confusion-like matrix
    unique_clusters = sorted(set(pred_labels) - {-1})
    unique_true = sorted(set(true_labels))

    matrix = np.zeros((len(unique_clusters), len(unique_true)))
    for i, cluster in enumerate(unique_clusters):
        mask = pred_labels == cluster
        for j, true_label in enumerate(unique_true):
            matrix[i, j] = np.sum(true_labels[mask] == true_label)

    df = pd.DataFrame(matrix, index=[f"Cluster {c}" for c in unique_clusters],
                      columns=unique_true)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(df, annot=True, fmt='.0f', cmap='YlOrRd', ax=ax)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(label_name)
    ax.set_ylabel("Predicted Cluster")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def plot_reconstruction(original, reconstructed, n_samples=5, title="VAE Reconstructions",
                        save_path=None, figsize=(15, 4)):
    fig, axes = plt.subplots(2, n_samples, figsize=figsize)

    for i in range(n_samples):
        if original[i].ndim == 2:
            # Spectrogram
            axes[0, i].imshow(original[i], aspect='auto', origin='lower', cmap='viridis')
            axes[1, i].imshow(reconstructed[i], aspect='auto', origin='lower', cmap='viridis')
        else:
            # Feature vector
            axes[0, i].bar(range(len(original[i])), original[i], color='steelblue', width=0.8)
            axes[1, i].bar(range(len(reconstructed[i])), reconstructed[i], color='coral', width=0.8)

        axes[0, i].set_title(f"Sample {i+1}", fontsize=9)
        axes[0, i].set_xticks([])
        axes[1, i].set_xticks([])

    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Reconstructed")
    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def plot_training_loss(losses, title="VAE Training Loss", save_path=None, figsize=(10, 5)):
    fig, ax = plt.subplots(figsize=figsize)

    if isinstance(losses, dict):
        epochs = range(1, len(losses['total']) + 1)
        ax.plot(epochs, losses['total'], label='Total Loss', linewidth=2)
        ax.plot(epochs, losses['recon'], label='Reconstruction Loss', linewidth=1.5, linestyle='--')
        ax.plot(epochs, losses['kl'], label='KL Divergence', linewidth=1.5, linestyle=':')
    else:
        # Simple list of losses (for autoencoder)
        epochs = range(1, len(losses) + 1)
        ax.plot(epochs, losses, label='Loss', linewidth=2)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title, fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def plot_latent_traversal(model, dataloader, latent_dim, n_traversals=8,
                          traverse_range=(-3, 3), n_steps=10,
                          title="Latent Traversal", save_path=None, device='cpu'):
    import torch

    model = model.to(device)
    model.eval()

    # Get a sample latent vector
    with torch.no_grad():
        batch = next(iter(dataloader))
        if isinstance(batch, (list, tuple)):
            x = batch[0][:1].to(device)
        else:
            x = batch[:1].to(device)
        mu, _ = model.encode(x)

    n_dims = min(n_traversals, latent_dim)
    fig, axes = plt.subplots(n_dims, n_steps, figsize=(n_steps * 1.5, n_dims * 1.5))

    traverse_values = np.linspace(traverse_range[0], traverse_range[1], n_steps)

    with torch.no_grad():
        for dim_idx in range(n_dims):
            for step_idx, val in enumerate(traverse_values):
                z = mu.clone()
                z[0, dim_idx] = val
                recon = model.decode(z)

                if recon.dim() == 4:
                    # Spectrogram: (1, 1, H, W)
                    img = recon[0, 0].cpu().numpy()
                    axes[dim_idx, step_idx].imshow(img, aspect='auto',
                                                    origin='lower', cmap='viridis')
                else:
                    # Feature vector
                    vals = recon[0].cpu().numpy()
                    axes[dim_idx, step_idx].bar(range(len(vals)), vals, width=0.8)

                axes[dim_idx, step_idx].set_xticks([])
                axes[dim_idx, step_idx].set_yticks([])

                if step_idx == 0:
                    axes[dim_idx, step_idx].set_ylabel(f"z[{dim_idx}]", fontsize=8)
                if dim_idx == 0:
                    axes[dim_idx, step_idx].set_title(f"{val:.1f}", fontsize=7)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


def plot_elbow_silhouette(results, title="Optimal K Selection", save_path=None, figsize=(14, 5)):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    k_range = results['k_range']

    # Elbow plot
    ax1.plot(k_range, results['inertias'], 'bo-', linewidth=2)
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia")
    ax1.set_title("Elbow Method")
    ax1.grid(True, alpha=0.3)

    # Silhouette plot
    ax2.plot(k_range, results['silhouette_scores'], 'rs-', linewidth=2)
    ax2.axvline(x=results['best_k'], color='green', linestyle='--',
                label=f"Best k={results['best_k']}")
    ax2.set_xlabel("Number of Clusters (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.set_title("Silhouette Analysis")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()


# Results Compilation

def create_comparison_table(results_dict):
    df = pd.DataFrame(results_dict).T
    df.index.name = "Method"

    # Reorder columns for consistency
    desired_order = [
        'Silhouette Score', 'Calinski-Harabasz Index', 'Davies-Bouldin Index',
        'Adjusted Rand Index', 'Normalized Mutual Info', 'Cluster Purity'
    ]
    cols = [c for c in desired_order if c in df.columns]
    remaining = [c for c in df.columns if c not in cols]
    df = df[cols + remaining]

    return df


def save_metrics_csv(results_dict, path="results/clustering_metrics.csv"):
    df = create_comparison_table(results_dict)
    df.to_csv(path)
    print(f"Metrics saved to: {path}")
    return df


def print_metrics(metrics, method_name=""):
    header = f"--- {method_name} ---" if method_name else "--- Metrics ---"
    print(header)
    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: {value}")
    print()

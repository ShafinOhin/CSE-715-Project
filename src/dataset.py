import os
import glob
import numpy as np
import pandas as pd
import librosa
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


# Data Downloading

def download_gtzan(data_dir="data/audio"):
    import kagglehub
    path = kagglehub.dataset_download("andradaolteanu/gtzan-dataset-music-genre-classification")
    print(f"GTZAN downloaded to: {path}")

    # Find the genres directory within the downloaded path
    genres_dir = None
    for root, dirs, files in os.walk(path):
        if "genres" in dirs:
            genres_dir = os.path.join(root, "genres")
            break
        if "genres_original" in dirs:
            genres_dir = os.path.join(root, "genres_original")
            break

    if genres_dir is None:
        # Try to find wav files directly
        for root, dirs, files in os.walk(path):
            wav_files = [f for f in files if f.endswith('.wav')]
            if wav_files and len(dirs) > 0:
                genres_dir = root
                break

    if genres_dir is None:
        print(f"Warning: Could not locate genres folder. Downloaded path: {path}")
        print("Contents:", os.listdir(path))
        return path

    print(f"GTZAN genres directory: {genres_dir}")
    return genres_dir


def download_lyrics(data_dir="data/lyrics"):
    import kagglehub
    os.makedirs(data_dir, exist_ok=True)
    path = kagglehub.dataset_download("neisse/scrapped-lyrics-from-6-genres")
    print(f"Lyrics downloaded to: {path}")

    # List CSV files found
    csv_files = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
    print(f"CSV files found: {[os.path.basename(f) for f in csv_files]}")
    return path


def load_lyrics_data(lyrics_dir, max_per_genre=100):
    # Locate CSVs
    if os.path.isfile(lyrics_dir):
        lyrics_dir = os.path.dirname(lyrics_dir)

    csv_files = glob.glob(os.path.join(lyrics_dir, "**", "*.csv"), recursive=True)

    lyrics_csv = None
    artists_csv = None
    for f in csv_files:
        name = os.path.basename(f).lower()
        if 'lyrics' in name:
            lyrics_csv = f
        elif 'artist' in name:
            artists_csv = f

    if lyrics_csv is None:
        print(f"Available CSVs: {[os.path.basename(f) for f in csv_files]}")
        raise FileNotFoundError("Could not find lyrics-data.csv in the dataset")

    print(f"Loading lyrics from: {lyrics_csv}")
    df_lyrics = pd.read_csv(lyrics_csv)
    print(f"Lyrics columns: {df_lyrics.columns.tolist()}, shape: {df_lyrics.shape}")

    # Resolve lyric text column
    lyric_col = None
    for col in ['Lyric', 'lyric', 'lyrics', 'Lyrics', 'text']:
        if col in df_lyrics.columns:
            lyric_col = col
            break
    if lyric_col is None:
        raise ValueError(f"No lyric column found. Columns: {df_lyrics.columns.tolist()}")

    #  Obtain genre labels
    genre_col = '_genre'

    if artists_csv is not None:
        print(f"Loading artists from: {artists_csv}")
        df_artists = pd.read_csv(artists_csv)
        print(f"Artists columns: {df_artists.columns.tolist()}, shape: {df_artists.shape}")

        # Join key 'ALink' in lyrics has 'Link' in artists
        link_col_lyrics = 'ALink' if 'ALink' in df_lyrics.columns else None
        link_col_artists = 'Link' if 'Link' in df_artists.columns else None
        genres_col_artists = 'Genres' if 'Genres' in df_artists.columns else 'Genre' if 'Genre' in df_artists.columns else None

        if link_col_lyrics and link_col_artists and genres_col_artists:
            # artists may have multiple genres separated by "; " take the first
            df_artists['_genre'] = df_artists[genres_col_artists].astype(str).str.split(';').str[0].str.strip()
            artist_genre = df_artists[[link_col_artists, '_genre']].drop_duplicates(subset=[link_col_artists])
            df_lyrics = df_lyrics.merge(artist_genre, left_on=link_col_lyrics, right_on=link_col_artists, how='left')
        else:
            # Check if genre column already exists in lyrics df
            for col in ['genre', 'Genre', 'Genres', 'tag', 'category']:
                if col in df_lyrics.columns:
                    df_lyrics['_genre'] = df_lyrics[col]
                    break
    else:
        # No artists CSV
        for col in ['genre', 'Genre', 'Genres', 'tag', 'category']:
            if col in df_lyrics.columns:
                df_lyrics['_genre'] = df_lyrics[col]
                break

    if genre_col not in df_lyrics.columns:
        raise ValueError("Could not determine genre. No artists CSV and no genre column in lyrics CSV.")

    # Filter & sample
    df_lyrics = df_lyrics.dropna(subset=[lyric_col, genre_col])
    df_lyrics = df_lyrics[df_lyrics[lyric_col].str.strip().str.len() > 50]
    # Keep only English lyrics if 'language' column exists
    if 'language' in df_lyrics.columns:
        en = df_lyrics[df_lyrics['language'] == 'en']
        if len(en) > 200:
            df_lyrics = en
            print(f"Filtered to English lyrics: {len(df_lyrics)} rows")

    if max_per_genre:
        df_lyrics = df_lyrics.groupby(genre_col).apply(
            lambda x: x.sample(min(len(x), max_per_genre), random_state=42)
        ).reset_index(drop=True)

    genres_found = df_lyrics[genre_col].value_counts()
    print(f"Genre distribution:\n{genres_found}")

    return df_lyrics[lyric_col].tolist(), df_lyrics[genre_col].tolist()


# Bangla Data Simulation

def generate_bangla_data(n_samples=250, mfcc_dim=26, spec_shape=(128, 130), seed=42):
    rng = np.random.RandomState(seed)

    # Simulate with shifted means and different variances
    bangla_mfcc = rng.randn(n_samples, mfcc_dim) * 0.8 + 0.3
    # Add some structure
    bangla_mfcc[:, :13] += rng.uniform(-0.5, 0.5, size=(n_samples, 13))
    bangla_mfcc[:, 13:] *= 1.2  # Higher variance in delta features

    # Synthetic spectrograms with different energy distribution
    bangla_specs = rng.exponential(0.5, size=(n_samples, *spec_shape)).astype(np.float32)
    bangla_specs += rng.randn(n_samples, *spec_shape).astype(np.float32) * 0.1

    # Bangla lyrics placeholders (For embeddings)
    bangla_lyrics_samples = [
        "আমার সোনার বাংলা আমি তোমায় ভালোবাসি",
        "একটি বাংলা গানের কথা মনে পড়ে যায়",
        "সবুজ বাংলার মাঠে ঘাটে গান গাই",
        "চাঁদের আলোয় রাত জেগে থাকি",
        "নদীর ধারে বসে আছি একা একা",
        "বৃষ্টির দিনে মন ভালো লাগে",
        "পাখির গানে ঘুম ভাঙে সকালে",
        "ফুলের গন্ধে মন মাতোয়ারা",
        "গানের সুরে মন হারায়",
        "আকাশের তারা দেখি রাতের বেলায়",
        "মায়ের গানে ঘুমিয়ে পড়ি",
        "বন্ধুর সাথে আড্ডা দিই সন্ধ্যায়",
        "শীতের সকালে কুয়াশার চাদর",
        "বর্ষার মেঘে ভিজে যাই",
        "গ্রামের পথে হেঁটে চলি একা",
        "সমুদ্রের ধারে বসে গান শুনি",
        "প্রেমের গান গাই তোমার জন্য",
        "স্বপ্নের দেশে উড়ে যাই পাখির মতো",
        "রাতের নীরবতায় গিটার বাজে",
        "জীবনের গানে সুর মেলাই",
    ]

    # Cycle through samples to create n_samples lyrics
    bangla_lyrics = [bangla_lyrics_samples[i % len(bangla_lyrics_samples)] for i in range(n_samples)]

    # Genre labels for Bangla (simulated genres)
    bangla_genres = ["bangla_" + g for g in
                     rng.choice(["folk", "modern", "classical", "rock", "pop"],
                                size=n_samples)]

    return {
        "mfcc": bangla_mfcc.astype(np.float32),
        "spectrograms": bangla_specs,
        "lyrics": bangla_lyrics,
        "genres": bangla_genres,
        "language": ["bn"] * n_samples,
    }


# Feature Extraction

def extract_mfcc(audio_path, sr=22050, n_mfcc=13, max_duration=30):
    try:
        y, sr = librosa.load(audio_path, sr=sr, duration=max_duration)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        return np.concatenate([mfcc_mean, mfcc_std]).astype(np.float32)
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None


def extract_melspectrogram(audio_path, sr=22050, n_mels=128, max_duration=30, fixed_length=130):
    try:
        y, sr = librosa.load(audio_path, sr=sr, duration=max_duration)
        mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Pad or truncate to fixed_length
        if mel_spec_db.shape[1] < fixed_length:
            pad_width = fixed_length - mel_spec_db.shape[1]
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant')
        else:
            mel_spec_db = mel_spec_db[:, :fixed_length]

        return mel_spec_db.astype(np.float32)
    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        return None


def extract_audio_features(genres_dir, sr=22050, n_mfcc=13, n_mels=128, fixed_length=130):
    mfcc_features = []
    spectrograms = []
    labels = []
    file_paths = []

    genre_dirs = sorted([d for d in os.listdir(genres_dir)
                         if os.path.isdir(os.path.join(genres_dir, d))])

    for genre in tqdm(genre_dirs, desc="Extracting features by genre"):
        genre_path = os.path.join(genres_dir, genre)
        audio_files = sorted(glob.glob(os.path.join(genre_path, "*.wav")) +
                             glob.glob(os.path.join(genre_path, "*.au")))

        for audio_file in tqdm(audio_files, desc=f"  {genre}", leave=False):
            mfcc = extract_mfcc(audio_file, sr=sr, n_mfcc=n_mfcc)
            mel_spec = extract_melspectrogram(audio_file, sr=sr, n_mels=n_mels,
                                              fixed_length=fixed_length)

            if mfcc is not None and mel_spec is not None:
                mfcc_features.append(mfcc)
                spectrograms.append(mel_spec)
                labels.append(genre)
                file_paths.append(audio_file)

    mfcc_features = np.array(mfcc_features, dtype=np.float32)
    spectrograms = np.array(spectrograms, dtype=np.float32)

    print(f"Extracted features from {len(labels)} tracks across {len(genre_dirs)} genres")
    print(f"MFCC shape: {mfcc_features.shape}, Spectrograms shape: {spectrograms.shape}")

    return mfcc_features, spectrograms, labels, file_paths


def get_lyrics_embeddings(lyrics_list, model_name='all-MiniLM-L6-v2', batch_size=64):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    print(f"Encoding {len(lyrics_list)} lyrics with {model_name}...")

    # Truncate very long lyrics to first 512 chars for efficiency
    truncated = [text[:512] if isinstance(text, str) else "" for text in lyrics_list]

    embeddings = model.encode(truncated, batch_size=batch_size, show_progress_bar=True)
    print(f"Lyrics embeddings shape: {embeddings.shape}")
    return embeddings.astype(np.float32)


# Normalization Utilities

def normalize_features(features):
    min_vals = features.min(axis=0, keepdims=True)
    max_vals = features.max(axis=0, keepdims=True)
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1.0  # Avoid division by zero
    return (features - min_vals) / range_vals


def standardize_features(features):
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (features - mean) / std


# PyTorch Dataset Classes

class AudioFeatureDataset(Dataset):
    """Dataset for flat audio feature vectors (e.g., MFCC mean+std)."""

    def __init__(self, features, labels=None, normalize=True):
        if normalize:
            features = normalize_features(features)
        self.features = torch.FloatTensor(features)
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = self.features[idx]
        if self.labels is not None:
            return x, self.labels[idx]
        return x


class SpectrogramDataset(Dataset):
    def __init__(self, spectrograms, labels=None, normalize=True):
        if normalize:
            # Normalize per-sample
            s_min = spectrograms.min(axis=(1, 2), keepdims=True)
            s_max = spectrograms.max(axis=(1, 2), keepdims=True)
            s_range = s_max - s_min
            s_range[s_range == 0] = 1.0
            spectrograms = (spectrograms - s_min) / s_range

        # Add channel dimension: (N, 1, n_mels, time)
        self.spectrograms = torch.FloatTensor(spectrograms).unsqueeze(1)
        self.labels = labels

    def __len__(self):
        return len(self.spectrograms)

    def __getitem__(self, idx):
        x = self.spectrograms[idx]
        if self.labels is not None:
            return x, self.labels[idx]
        return x


class HybridDataset(Dataset):
    def __init__(self, audio_features, lyrics_embeddings, labels=None, normalize=True):
        if normalize:
            audio_features = normalize_features(audio_features)
            lyrics_embeddings = normalize_features(lyrics_embeddings)

        combined = np.concatenate([audio_features, lyrics_embeddings], axis=1)
        self.features = torch.FloatTensor(combined)
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = self.features[idx]
        if self.labels is not None:
            return x, self.labels[idx]
        return x


class MultiModalDataset(Dataset):
    def __init__(self, audio_features, lyrics_embeddings, genre_onehot,
                 labels=None, normalize=True):
        if normalize:
            audio_features = normalize_features(audio_features)
            lyrics_embeddings = normalize_features(lyrics_embeddings)
            # Don't normalize one-hot

        combined = np.concatenate([audio_features, lyrics_embeddings, genre_onehot], axis=1)
        self.features = torch.FloatTensor(combined)
        self.labels = labels

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = self.features[idx]
        if self.labels is not None:
            return x, self.labels[idx]
        return x


def create_genre_onehot(genre_labels):
    unique_genres = sorted(set(genre_labels))
    genre_to_idx = {g: i for i, g in enumerate(unique_genres)}
    n_genres = len(unique_genres)

    onehot = np.zeros((len(genre_labels), n_genres), dtype=np.float32)
    for i, g in enumerate(genre_labels):
        onehot[i, genre_to_idx[g]] = 1.0

    return onehot, genre_to_idx


def encode_labels(labels):
    unique = sorted(set(labels))
    label_to_idx = {label: idx for idx, label in enumerate(unique)}
    encoded = np.array([label_to_idx[l] for l in labels])
    return encoded, label_to_idx

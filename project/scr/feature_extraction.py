import h5py
import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import fft
import os


def extract_time_domain_features(segment):

    #convert to numpy if array is df
    if isinstance(segment, pd.DataFrame):
        segment = segment.to_numpy()

    #extract x, y, z
    x = segment[:, 1]
    y = segment[:, 2]
    z = segment[:, 3]

    #calculate magnitude
    if segment.shape[1] > 4:
        magnitude = segment[:, 4]
    else:
        magnitude = np.sqrt(x ** 2 + y ** 2 + z ** 2)

    #calculate time domain features
    features = {
        #mean
        'mean_x': np.mean(x),
        'mean_y': np.mean(y),
        'mean_z': np.mean(z),
        'mean_magnitude': np.mean(magnitude),

        #stdv
        'std_x': np.std(x),
        'std_y': np.std(y),
        'std_z': np.std(z),
        'std_magnitude': np.std(magnitude),

        #min
        'min_x': np.min(x),
        'min_y': np.min(y),
        'min_z': np.min(z),
        'min_magnitude': np.min(magnitude),

        #max
        'max_x': np.max(x),
        'max_y': np.max(y),
        'max_z': np.max(z),
        'max_magnitude': np.max(magnitude),

        #range
        'range_x': np.max(x) - np.min(x),
        'range_y': np.max(y) - np.min(y),
        'range_z': np.max(z) - np.min(z),
        'range_magnitude': np.max(magnitude) - np.min(magnitude),

        #median
        'median_x': np.median(x),
        'median_y': np.median(y),
        'median_z': np.median(z),
        'median_magnitude': np.median(magnitude),

        #interquartile range
        'iqr_x': np.percentile(x, 75) - np.percentile(x, 25),
        'iqr_y': np.percentile(y, 75) - np.percentile(y, 25),
        'iqr_z': np.percentile(z, 75) - np.percentile(z, 25),
        'iqr_magnitude': np.percentile(magnitude, 75) - np.percentile(magnitude, 25),

        #skewness
        'skew_x': stats.skew(x),
        'skew_y': stats.skew(y),
        'skew_z': stats.skew(z),
        'skew_magnitude': stats.skew(magnitude),

        #kurtosis
        'kurtosis_x': stats.kurtosis(x),
        'kurtosis_y': stats.kurtosis(y),
        'kurtosis_z': stats.kurtosis(z),
        'kurtosis_magnitude': stats.kurtosis(magnitude),
    }

    return features


def extract_frequency_domain_features(segment):

    #convert to numpy if array is df
    if isinstance(segment, pd.DataFrame):
        segment = segment.to_numpy()

    #extract x, y, z
    x = segment[:, 1]
    y = segment[:, 2]
    z = segment[:, 3]

    #calculate magnitude
    if segment.shape[1] > 4:
        magnitude = segment[:, 4]
    else:
        magnitude = np.sqrt(x ** 2 + y ** 2 + z ** 2)

    #calculate sampling rate
    time = segment[:, 0]
    sampling_rate = 1 / np.mean(np.diff(time))

    #calculate FFT
    x_fft = np.abs(fft(x))
    y_fft = np.abs(fft(y))
    z_fft = np.abs(fft(z))
    magnitude_fft = np.abs(fft(magnitude))

    #frequency bins
    freq_bins = np.fft.fftfreq(len(x), 1 / sampling_rate)

    #consider only positive frequencies
    positive_freq_mask = freq_bins > 0
    x_fft = x_fft[positive_freq_mask]
    y_fft = y_fft[positive_freq_mask]
    z_fft = z_fft[positive_freq_mask]
    magnitude_fft = magnitude_fft[positive_freq_mask]
    freq_bins = freq_bins[positive_freq_mask]

    #calculate frequency domain features
    features = {
        #dominant frequency
        'dominant_freq_x': freq_bins[np.argmax(x_fft)],
        'dominant_freq_y': freq_bins[np.argmax(y_fft)],
        'dominant_freq_z': freq_bins[np.argmax(z_fft)],
        'dominant_freq_magnitude': freq_bins[np.argmax(magnitude_fft)],

        #energy (sum of squared FFT coefficients)
        'energy_x': np.sum(x_fft ** 2) / len(x_fft),
        'energy_y': np.sum(y_fft ** 2) / len(y_fft),
        'energy_z': np.sum(z_fft ** 2) / len(z_fft),
        'energy_magnitude': np.sum(magnitude_fft ** 2) / len(magnitude_fft),

        #spectral entropy
        'spectral_entropy_x': stats.entropy(x_fft / np.sum(x_fft)),
        'spectral_entropy_y': stats.entropy(y_fft / np.sum(y_fft)),
        'spectral_entropy_z': stats.entropy(z_fft / np.sum(z_fft)),
        'spectral_entropy_magnitude': stats.entropy(magnitude_fft / np.sum(magnitude_fft)),
    }

    return features


def extract_correlation_features(segment):

    #convert to numpy if array is df
    if isinstance(segment, pd.DataFrame):
        segment = segment.to_numpy()

    #extract x, y, z
    x = segment[:, 1]
    y = segment[:, 2]
    z = segment[:, 3]

    #calculate correlation features
    features = {
        'correlation_xy': np.corrcoef(x, y)[0, 1],
        'correlation_xz': np.corrcoef(x, z)[0, 1],
        'correlation_yz': np.corrcoef(y, z)[0, 1],
    }

    return features


def extract_features_from_segment(segment):

    #extract features from different domains
    time_features = extract_time_domain_features(segment)
    freq_features = extract_frequency_domain_features(segment)
    corr_features = extract_correlation_features(segment)

    #combine all features
    all_features = {**time_features, **freq_features, **corr_features}

    return all_features


def extract_features_from_hdf5(hdf_path, output_csv=None):

    features_list = []

    with h5py.File(hdf_path, 'r') as hdf:
        #process training segments
        train_data = hdf.get('Segmented data/Train')
        test_data = hdf.get('Segmented data/Test')

        if train_data is None or test_data is None:
            print("Segmented data not found in HDF5 file")
            return None

        #process training segments
        for dataset_name, dataset in train_data.items():
            #get activity type from dataset name
            label = 'walking' if dataset_name.startswith('w_') else 'jumping'

            #get the data
            segment = dataset[:]

            #extract features
            features = extract_features_from_segment(segment)

            #add label and dataset info
            features['label'] = label
            features['dataset'] = dataset_name
            features['split'] = 'train'

            features_list.append(features)

        #process testing segments
        for dataset_name, dataset in test_data.items():
            #get activity type from dataset name
            label = 'walking' if dataset_name.startswith('w_') else 'jumping'

            #get data
            segment = dataset[:]

            #extract features
            features = extract_features_from_segment(segment)

            #add label and dataset info
            features['label'] = label
            features['dataset'] = dataset_name
            features['split'] = 'test'

            features_list.append(features)

    #convert to df
    features_df = pd.DataFrame(features_list)

    #save to CSV if specified
    if output_csv:
        features_df.to_csv(output_csv, index=False)
        print(f"Saved features to {output_csv}")

    return features_df


def normalize_features(features_df, method='z-score'):

    #make a copy
    normalized_df = features_df.copy()

    #get feature columns (exclude non-numerical)
    feature_cols = [col for col in features_df.columns
                    if col not in ['label', 'dataset', 'split']]

    if method == 'z-score':
        #z-score normalization (mean=0, stdv=1)
        for col in feature_cols:
            mean = features_df[col].mean()
            std = features_df[col].std()
            if std > 0:  #don't divide by 0
                normalized_df[col] = (features_df[col] - mean) / std
            else:
                normalized_df[col] = 0  #set to zero if stdv is zero

    elif method == 'min-max':
        #min-max normalization (range [0, 1])
        for col in feature_cols:
            min_val = features_df[col].min()
            max_val = features_df[col].max()
            if max_val > min_val:  #don't divide by 0
                normalized_df[col] = (features_df[col] - min_val) / (max_val - min_val)
            else:
                normalized_df[col] = 0  #set to zero if all values are the same

    else:
        raise ValueError(f"Unknown normalization method: {method}")

    return normalized_df


if __name__ == "__main__":

    print("Feature Extraction Module")

    #extract features from HDF5 file
    hdf_path = './hdf5_data.h5'
    output_csv = './extracted_features.csv'

    #uncomment to test feature extraction
    # features_df = extract_features_from_hdf5(hdf_path, output_csv)

    #normalize features
    # normalized_df = normalize_features(features_df, method='z-score')
    # normalized_df.to_csv('./normalized_features.csv', index=False)

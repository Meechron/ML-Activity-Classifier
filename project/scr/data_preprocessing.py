import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing
import math

#headers for the data columns
HEADERS = ['Time (s)', 'Acceleration x (m/s^2)', 'Acceleration y (m/s^2)', 'Acceleration z (m/s^2)',
           'Absolute acceleration (m/s^2)']


#read CSV data
def get_data(file_path):

    try:
        data = pd.read_csv(file_path)
        #check if data has required columns
        required_cols = ['Time (s)', 'Acceleration x (m/s^2)', 'Acceleration y (m/s^2)', 'Acceleration z (m/s^2)']

        #if columns don't match, try to adapt
        if not all(col in data.columns for col in required_cols):
            #if there are ay least 4 columns, rename them to match
            if len(data.columns) >= 4:
                data.columns = HEADERS[:4]
                #calculate absolute acceleration if not present
                if len(data.columns) == 4:
                    data['Absolute acceleration (m/s^2)'] = np.sqrt(
                        data['Acceleration x (m/s^2)'] ** 2 +
                        data['Acceleration y (m/s^2)'] ** 2 +
                        data['Acceleration z (m/s^2)'] ** 2
                    )
            else:
                raise ValueError("CSV file does not have the expected columns")

        return data
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return None


#create HDF5 structure
def create_hdf5_structure(file_path='./hdf5_data.h5'):

    try:
        hdf = h5py.File(file_path, 'w')

        #create groups
        raw_data = hdf.create_group('Raw data')
        preprocessed_data = hdf.create_group('Pre-processed data')
        segmented_data = hdf.create_group('Segmented data')

        #create train and test under segmented data
        segmented_data.create_group('Train')
        segmented_data.create_group('Test')

        return hdf
    except Exception as e:
        print(f"Error creating HDF5 file: {e}")
        return None


def add_data_to_hdf5(hdf, data, group_name, dataset_name, activity_type):

    try:
        #create group if it doesn't exist
        if f'Raw data/{group_name}' not in hdf:
            hdf.create_group(f'Raw data/{group_name}')

        #create group in pre-processed data
        if f'Pre-processed data/{group_name}' not in hdf:
            hdf.create_group(f'Pre-processed data/{group_name}')

        #create dataset with activity type
        prefix = 'w_' if activity_type.lower() == 'walking' else 'j_'
        dataset_path = f'Raw data/{group_name}/{prefix}{dataset_name}'

        #convert DataFrame to numpy array
        data_array = data.to_numpy()

        #create dataset
        hdf.create_dataset(dataset_path, data=data_array)

        print(f"Added dataset {dataset_path}")

    except Exception as e:
        print(f"Error adding data to HDF5: {e}")


def normalize(dataframe):

    sc = preprocessing.StandardScaler()

    #isolate time
    time = dataframe.iloc[:, 0]
    #isolate acceleration
    accel_data = dataframe.iloc[:, 1:]
    #transform acceleration
    accel_data = sc.fit_transform(accel_data)

    #convert back
    accel_data = pd.DataFrame(accel_data)

    #concatenate time and normalized acceleration
    normalized_df = pd.concat([time, accel_data], axis=1)

    #restore column names
    normalized_df.columns = dataframe.columns

    return normalized_df


def plot_data(x, y, sma, title="Acceleration Data"):

    fig, ax = plt.subplots(figsize=(10, 6))

    #plot each column if y is df
    if isinstance(y, pd.DataFrame):
        for col in y.columns:
            ax.plot(x, y[col], linewidth=0.5, alpha=0.7, label=f"Raw {col}")
    else:
        ax.plot(x, y, linewidth=0.5, label="Raw")

    #plot each column if sma is df
    if isinstance(sma, pd.DataFrame):
        for col in sma.columns:
            ax.plot(x, sma[col], linewidth=1.0, label=f"Processed {col}")
    else:
        ax.plot(x, sma, linewidth=1.0, label="Processed")

    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Acceleration (m/s²)")
    ax.legend()
    plt.tight_layout()
    plt.show()


def rolling_filter(dataframe, window_size=50):

    #extract time
    x = dataframe.iloc[:, 0]

    #extract acceleration
    y = dataframe.iloc[:, 1:]

    #rolling mean
    y_sma = y.rolling(window_size, center=True).mean()

    #fill NaN values
    y_sma = y_sma.fillna(method='bfill').fillna(method='ffill')

    #plot raw and filtered data
    plot_data(x, y, y_sma, title=f"Rolling Mean Filter (Window Size: {window_size})")

    #combine time and filtered acceleration
    filtered_df = pd.concat([x, y_sma], axis=1)

    #restore columns
    filtered_df.columns = dataframe.columns

    return filtered_df


def segment_data(data, window_size=5.0, overlap=2.5):

    segments = []

    #convert to numpy
    data_array = data.to_numpy()

    #get time
    time_col = data_array[:, 0]

    #calculate step size
    step_size = window_size - overlap

    #calculate total time
    start_time = time_col[0]
    end_time = time_col[-1]

    #create segments
    current_start = start_time
    while current_start + window_size <= end_time:
        current_end = current_start + window_size

        #get rows for this window
        indices = np.where((time_col >= current_start) & (time_col < current_end))[0]

        if len(indices) > 0:
            #extract segment data
            segment_data = data_array[indices]

            #convert to df
            segment_df = pd.DataFrame(segment_data, columns=data.columns)

            segments.append(segment_df)

        #iterate
        current_start += step_size

    return segments


def train_test_split(segments, test_size=0.1, random_state=42):

    np.random.seed(random_state)

    #shuffle segments
    indices = np.arange(len(segments))
    np.random.shuffle(indices)

    #calculate split point
    split_idx = int(len(segments) * (1 - test_size))

    #split data
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]

    train_segments = [segments[i] for i in train_indices]
    test_segments = [segments[i] for i in test_indices]

    return train_segments, test_segments


def add_segments_to_hdf5(hdf, train_segments, test_segments, activity_type, group_name='member1'):

    try:
        #create group names based on activity
        prefix = 'w_' if activity_type.lower() == 'walking' else 'j_'

        #add training segments
        for i, segment in enumerate(train_segments):
            dataset_path = f'Segmented data/Train/{prefix}{group_name}_{i}'
            hdf.create_dataset(dataset_path, data=segment.to_numpy())

        #add testing segments
        for i, segment in enumerate(test_segments):
            dataset_path = f'Segmented data/Test/{prefix}{group_name}_{i}'
            hdf.create_dataset(dataset_path, data=segment.to_numpy())

        print(
            f"Added {len(train_segments)} training segments and {len(test_segments)} testing segments for {activity_type}")

    except Exception as e:
        print(f"Error adding segments to HDF5: {e}")


def process_data_file(file_path, hdf_path, group_name, dataset_name, activity_type):
    """
    Process a single data file: read, preprocess, segment, and store in HDF5

    Args:
        file_path: Path to the CSV file
        hdf_path: Path to the HDF5 file
        group_name: Name of the group (e.g., 'member1')
        dataset_name: Name of the dataset (e.g., 'trial1')
        activity_type: 'walking' or 'jumping'

    Returns:
        None
    """
    data = get_data(file_path)
    if data is None:
        return

    #open file
    with h5py.File(hdf_path, 'a') as hdf:
        #add raw data
        add_data_to_hdf5(hdf, data, group_name, dataset_name, activity_type)

        #preprocess data
        filtered_data = rolling_filter(data)

        #add preprocessed data
        prefix = 'w_' if activity_type.lower() == 'walking' else 'j_'
        preprocessed_path = f'Pre-processed data/{group_name}/{prefix}{dataset_name}'

        #check dataset for existence and delete if it does
        if preprocessed_path in hdf:
            del hdf[preprocessed_path]

        #create dataset
        hdf.create_dataset(preprocessed_path, data=filtered_data.to_numpy())

        #segment data
        segments = segment_data(filtered_data)

        #split into training and testing
        train_segments, test_segments = train_test_split(segments)

        #add segments to HDF5
        add_segments_to_hdf5(hdf, train_segments, test_segments, activity_type, group_name)


def process_all_data(hdf_path='./hdf5_data.h5'):

    with h5py.File(hdf_path, 'r+') as hdf:
        raw = hdf.get('Raw data')

        if raw is None:
            print("No raw data found in HDF5 file")
            return

        #process each group
        for group_name, group in raw.items():
            #process each dataset
            for dataset_name, dataset in group.items():
                print(f"Processing {group_name}/{dataset_name}")

                #get the data
                data = pd.DataFrame(dataset[:], columns=HEADERS)

                #check for NaN values
                print(f"NaN values: {data.isna().sum().sum()}")

                #rolling filter
                filtered_data = rolling_filter(data)

                #get activity type from dataset name
                activity_type = 'walking' if dataset_name.startswith('w_') else 'jumping'

                #add preprocessed data
                preprocessed_path = f'Pre-processed data/{group_name}/{dataset_name}'

                #check if dataset for existence and delete if it does
                if preprocessed_path in hdf:
                    del hdf[preprocessed_path]

                #create dataset
                hdf.create_dataset(preprocessed_path, data=filtered_data.to_numpy())

                print(f"Added preprocessed data for {group_name}/{dataset_name}")


#main execution (For testing)
if __name__ == "__main__":

    print("Data Preprocessing Module")

    #create HDF5 file
    hdf_path = './hdf5_data.h5'
    hdf = create_hdf5_structure(hdf_path)
    if hdf:
        hdf.close()
        print(f"Created HDF5 file at {hdf_path}")
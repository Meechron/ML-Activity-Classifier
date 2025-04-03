import math
import h5py
import pandas as pd
import numpy as np


def get_data(file_path):
    data = pd.read_csv(file_path)
    return data


def create_hdf5(data):
    with h5py.File('./hdf5_prod.h5', 'w') as hdf:
        hdf.create_dataset('data', data=data)

    return hdf


def segment_data(data, window_size):

    data = data.to_numpy()

    samples_per_window_size = math.ceil(window_size * (data.shape[0] / data[-1][0]))

    num_groups = math.ceil(data.shape[0] / samples_per_window_size)

    dataset_counter = 0

    #with h5py.File('./prod.h5', 'w') as hdf:
    hdf = h5py.File('./prod.h5', 'w')
    for b in range(num_groups):
        df = pd.DataFrame(data[(samples_per_window_size * b) : (samples_per_window_size * (b + 1)), :])

        hdf.create_dataset(str(dataset_counter), data=df)

        dataset_counter = dataset_counter + 1

    hdf_tuple = (hdf, dataset_counter)
    print(list(hdf.items()))

    return hdf_tuple

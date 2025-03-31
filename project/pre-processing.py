import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing

HEADERS = ['Time (s)', 'Acceleration x (m/s^2)', 'Acceleration y (m/s^2)', 'Acceleration z (m/s^2)',
           'Absolute acceleration (m/s^2)']


# want to normalize only acceleration data
# functional : 30-3-2025
# i am not writing tests i cant be bothered
def normalize(dataframe):
    sc = preprocessing.StandardScaler()

    time = dataframe.iloc[:, 0]
    accel_data = dataframe.iloc[:, 1:]
    # this makes dataframe a array not a dataframe !annoying!
    accel_data = sc.fit_transform(accel_data)

    accel_data = pd.DataFrame(accel_data)

    dataframe = pd.concat([time, accel_data], axis=1)

    return dataframe


def plot_data(x, y, sma):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.plot(x, y, linewidth=0.5, label="raw")
    ax.plot(x, sma, linewidth=0.5, label="processed")
    ax.legend()
    plt.show()


def rolling_filter(dataframe):
    window_size = 250

    y = dataframe.iloc[:, 4]

    y_sma = y.rolling(window_size).mean()

    # sc = preprocessing.StandardScaler()
    #
    # data_no_time = dataframe.iloc[:, 1:]
    # data_no_time = sc.fit_transform(data_no_time)
    #
    # data_no_time = pd.DataFrame(data_no_time)
    # y_sma5 = data_no_time.rolling(window_size).mean()

    #fig, ax = plt.subplots(figsize=(10, 10))
    x = dataframe.iloc[:, 0]

    plot_data(x, y, y_sma)

    dataframe = pd.concat([x, y_sma], axis=1)

    return dataframe

    # ax.plot(x, y_sma, label="processed", linewidth=0.5)
    # ax.plot(x, y, label="raw", linewidth=0.5)
    # ax.legend()
    #
    # plt.show()


with h5py.File('./hdf5_data.h5', 'r') as hdf:
    raw = hdf.get('Raw data')

    for i in raw.items():
        raw_sub = hdf.get('Raw data/' + i[0])
        for a in raw_sub.items():
            data = hdf.get('Raw data/' + i[0] + "/" + a[0])
            print(i[0] + " " + a[0] + ":")
            df = pd.DataFrame(data, columns=HEADERS)
            print(df.isna().sum())

            #df_sma = rolling_filter(df)

            print("pre-normalization: ")
            print(df.mean(axis=0))
            normalized_df = normalize(df)
            # normalized_df = pd.DataFrame(normalized_df)
            print("post-normalization: ")
            print(normalized_df.mean(axis=0))

            rolling_filter(normalized_df)

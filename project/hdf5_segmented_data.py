import h5py
import pandas as pd

with h5py.File('./hdf5_data.h5', 'a') as hdf:

    train = hdf.create_group('Segmented data/Train')
    test = hdf.create_group('Segmented data/Test')

    #add data when ready

    print(list(hdf.items()))
    print("Great success !")
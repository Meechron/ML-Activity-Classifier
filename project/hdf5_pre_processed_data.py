import h5py
import pandas as pd

with h5py.File('./hdf5_data.h5', 'a') as hdf:
    #create pre-processed data groups

    max = hdf.create_group('Pre-processed data/max')
    fayez = hdf.create_group('Pre-processed data/fayez')
    eiryn = hdf.create_group('Pre-processed data/eiryn')
    amir = hdf.create_group('Pre-processed data/amir')

    #add data when ready

    print(list(hdf.items()))
    print("Great success !")
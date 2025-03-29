import os.path

import numpy as np
import h5py
import pandas as pd

with h5py.File('./hdf5_data.h5', 'w') as hdf:
    #create raw data groups

    max = hdf.create_group('Raw data/max')
    # max_j = hdf.create_group('Raw data/max')
    # max_w = hdf.create_group('Raw data/max')
    fayez = hdf.create_group('Raw data/fayez')
    # fayez_j = hdf.create_group('Raw data/fayez')
    # fayez_w = hdf.create_group('Raw data/fayez')

    eiryn = hdf.create_group('Raw data/eiryn')
    # eiryn_j = hdf.create_group('Raw data/eiryn')
    # eiryn_w = hdf.create_group('Raw data/eiryn')

    amir = hdf.create_group('Raw data/amir')
    # amir_j = hdf.create_group('Raw data/amir')
    # amir_w = hdf.create_group('Raw data/amir')

    #funky path business
    rel_path = "../raw_data"
    abs_path = os.path.abspath(rel_path)

    #add data
    #max jump
    mj_t1 = pd.read_csv(abs_path + "/max/jump/t1.csv")
    max.create_dataset('j_t1', data=mj_t1)
    #max walk
    mw_t1 = pd.read_csv(abs_path + "/max/walk/t1.csv")
    mw_t2 = pd.read_csv(abs_path + "/max/walk/t2.csv")
    mw_t3 = pd.read_csv(abs_path + "/max/walk/t3.csv")
    mw_t4 = pd.read_csv(abs_path + "/max/walk/t4.csv")
    mw_t5 = pd.read_csv(abs_path + "/max/walk/t5.csv")
    max.create_dataset('w_t1', data=mw_t1)
    max.create_dataset('w_t2', data=mw_t2)
    max.create_dataset('w_t3', data=mw_t3)
    max.create_dataset('w_t4', data=mw_t4)
    max.create_dataset('w_t5', data=mw_t5)

    #fayez jump
    fj_t1 = pd.read_csv(abs_path + "/fayez/jump/t1.csv")
    fayez.create_dataset('j_t1', data=fj_t1)
    #fayez walk
    fw_t1 = pd.read_csv(abs_path + "/fayez/walk/t1.csv")
    fayez.create_dataset('w_t1', data=fj_t1)

    #eiryn jump
    ej_t1 = pd.read_csv(abs_path + "/eiryn/jump/t1.csv")
    eiryn.create_dataset('j_t1', data=ej_t1)
    #eiryn walk
    ew_t1 = pd.read_csv(abs_path + "/eiryn/walk/t1.csv")
    eiryn.create_dataset('w_t1', data=ew_t1)

    #amir jump
    aj_t1 = pd.read_csv(abs_path + "/amir/jump/t1.csv")
    amir.create_dataset('j_t1', data=aj_t1)
    #amir walk
    aw_t1 = pd.read_csv(abs_path + "/amir/walk/t1.csv")
    aw_t2 = pd.read_csv(abs_path + "/amir/walk/t2.csv")
    amir.create_dataset('w_t1', data=aw_t1)
    amir.create_dataset('w_t2', data=aw_t2)

    print(list(hdf.items()))
    print("Great success !")
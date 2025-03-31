import h5py
import numpy as np

import matplotlib.pyplot as plt

with h5py.File('./hdf5_data.h5', 'r') as hdf:

    m = hdf.get('Raw data/max')

    fig, ax = plt.subplots(layout='constrained')
    fig, ax2 = plt.subplots(layout='constrained')

    for i in m.items():
        #dont plot jumping
        if i[0] == 'j_t1':
            continue
        dset = hdf.get('Raw data/max/' + i[0])
        dset_array = np.array(dset)
        #print(dset_array)

        x = dset_array[:, 0]
        y = dset_array[:, 1]

        ax.plot(x, y, label=i[0])


    jump = hdf.get('Raw data')

    for i in jump.items():

        print(i[0])

        dset = hdf.get('Raw data/' + i[0] + '/j_t1')
        dset_array = np.array(dset)
        print(dset_array)

        x = dset_array[:, 0]
        y = dset_array[:, 4]

        ax2.plot(x, y, label=i[0])

    # dataset = hdf.get('Raw data/max/j_t1')
    # dataset_arr = np.array(dataset)
    # print(dataset_arr)
    #
    # x = dataset_arr[:,0]
    # y= dataset_arr[:,1]


    # ax.plot(x,y)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Acceleration x (m/s^2)')
    ax.legend()

    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Absolute Acceleration (m/s^2')
    ax2.legend()

    plt.show()

import h5py
import pandas as pd
import math

with h5py.File('./hdf5_data.h5', 'a') as hdf:

    # for the love of god why is there no append mode ???
    # train = hdf.create_group('Segmented data/Train')
    # test = hdf.create_group('Segmented data/Test')

    #add data when ready

    raw = hdf.get('Raw data/')

    train = hdf.get('Segmented data/Train')
    test = hdf.get('Segmented data/Test')

    for i in raw.items():
        raw_sub = hdf.get('Raw data/' + i[0])
        for a in raw_sub.items():
            data = hdf.get('Raw data/' + i[0] + '/' + a[0])

            count = 1

            print(data.len(), data[-1][0])

            print((data.len() / (data[-1][0] / 5)))



            for b in range(data.len()):
                current_sec = data[b][0]
                if data[b][0] > 5 * count:

                else:

                count = count + 1





            #print(count)


    print(list(hdf.items()))
    print("Great success !")
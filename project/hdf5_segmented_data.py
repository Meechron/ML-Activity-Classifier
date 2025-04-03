import h5py
import pandas as pd
import math
import random


def segment_data(hdf_data, window_size):
    samples_per_window_size = math.ceil(window_size * (hdf_data.len() / hdf_data[-1][0]))

    num_groups = math.ceil(hdf_data.len() / samples_per_window_size)

    dataset_counter = 0

    for b in range(num_groups):
        df = pd.DataFrame(data[(samples_per5sec * b) : (samples_per5sec * (b + 1)), :])

        dataset_counter = dataset_counter + 1


with h5py.File('./hdf5_data.h5', 'r+') as hdf:

    # train = hdf.create_group('Segmented data/Train')
    # test = hdf.create_group('Segmented data/Test')

    #add data when ready

    raw = hdf.get('Raw data/')

    train = hdf.get('Segmented data/Train')
    test = hdf.get('Segmented data/Test')

    # counter for the total number of 5 second interval datasets
    dataset_counter = 0

    for i in raw.items():
        raw_sub = hdf.get('Pre-processed data/' + i[0])
        for a in raw_sub.items():
            data = hdf.get('Pre-processed data/' + i[0] + '/' + a[0])

            # for debugging
            # print(data.len(), data[-1][0], i[0], a[0])
            # print(math.ceil((data.len() / (data[-1][0])) * 5))

            samples_per5sec = math.ceil(5 * (data.len() / data[-1][0]))

            num_groups = math.ceil(data.len() / samples_per5sec)

            for b in range(num_groups):
                # for debugging
                # print(data[-1][0])
                # print(data[(samples_per5sec * b): (samples_per5sec * (b + 1)), :])

                # dont question it, it just works
                df = pd.DataFrame(data[(samples_per5sec * b) : (samples_per5sec * (b + 1)), :])

                # some of the next lines are repeated in different ways because I was experimenting with naming
                # !!! ONLY UNCOMMENT IF YOU MESSED UP AND NEED TO DELETE THE DATASETS !!!
                #del hdf['Segmented data/Train/' + i[0] + '_' + a[0] + '_' + str(b)]
                #del hdf['Segmented data/Train/' + str(dataset_counter)]

                #if dataset does not already exist uncomment
                #train.create_dataset(i[0] + '_' + a[0] + '_' + str(b), data=df)
                #train.require_dataset(str(dataset_counter), data=df)

                #dataset = hdf.get('Segmented data/Train/' + i[0] + '_' + a[0] + '_' + str(b))
                dataset = hdf.get('Segmented data/Train/' + str(dataset_counter))

                #if dataset does not exist
                if dataset is None:
                    # print(str(dataset_counter))
                    train.create_dataset(str(dataset_counter), data=df)
                else:
                    # this might break but hopefully not
                    dataset[...] = df

                #print(dataset)

                dataset_counter = dataset_counter + 1


    num_datasets_to_move = math.ceil(dataset_counter * 0.1)

    #if there are datasets in the test group, delete all
    if list(test.items()):
        for i in list(test.keys()):
            del hdf['Segmented data/Test/' + i]

    #generate a random list of unique numbers
    rand_num = random.sample(list(train.keys()), k=num_datasets_to_move)

    for i in rand_num:
        dataset_to_move = hdf.get('Segmented data/Train/' + str(i))
        #print(dataset_to_move)
        del hdf['Segmented data/Train/' + str(i)]
        test.create_dataset(str(i), data=dataset_to_move)


    # debugging data
    print("Total ~5-sec training datasets: " + str(dataset_counter))
    print("# datasets in train: " + str(dataset_counter - num_datasets_to_move) + " (" + str((1 - num_datasets_to_move / dataset_counter) * 100) + "%)")
    print("# datasets in test: " + str(num_datasets_to_move) + " (" + str(num_datasets_to_move/dataset_counter * 100) + "%)")

    print(list(train.items()))
    print(list(test.items()))
    print(list(hdf['Segmented data'].items()))
    print("Great success !")
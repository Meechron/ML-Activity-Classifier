import os
import pandas as pd
import numpy as np
import h5py
import matplotlib.pyplot as plt

def read_csv_data(file_path):

    try:
        #read the CSV file
        data = pd.read_csv(file_path)
        
        #check if the data has the expected columns
        required_columns = ['Time', 'Acceleration x (m/s^2)', 'Acceleration y (m/s^2)', 'Acceleration z (m/s^2)']
        
        #rename columns if they have different names but follow a pattern
        if not all(col in data.columns for col in required_columns):
            #try to identify columns
            time_col = [col for col in data.columns if 'time' in col.lower()]
            x_col = [col for col in data.columns if 'x' in col.lower() and 'acc' in col.lower()]
            y_col = [col for col in data.columns if 'y' in col.lower() and 'acc' in col.lower()]
            z_col = [col for col in data.columns if 'z' in col.lower() and 'acc' in col.lower()]
            
            if time_col and x_col and y_col and z_col:
                column_mapping = {
                    time_col[0]: 'Time',
                    x_col[0]: 'Acceleration x (m/s^2)',
                    y_col[0]: 'Acceleration y (m/s^2)',
                    z_col[0]: 'Acceleration z (m/s^2)'
                }
                data = data.rename(columns=column_mapping)
            else:
                raise ValueError("Could not identify required columns in the CSV file")
        
        #create a simplified df with standardized column names
        df = pd.DataFrame({
            'time': data['Time'],
            'x': data['Acceleration x (m/s^2)'],
            'y': data['Acceleration y (m/s^2)'],
            'z': data['Acceleration z (m/s^2)']
        })
        
        return df
    
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return None

def label_data(data_df, activity_label):

    if activity_label not in ['walking', 'jumping']:
        raise ValueError("Activity label must be either 'walking' or 'jumping'")
    
    labeled_df = data_df.copy()
    labeled_df['label'] = activity_label
    
    return labeled_df

def save_to_csv(data_df, output_path):

    try:
        data_df.to_csv(output_path, index=False)
        print(f"Data successfully saved to {output_path}")
    except Exception as e:
        print(f"Error saving data to CSV: {e}")

def create_hdf5_structure(output_path, raw_data_dict=None):

    try:
        with h5py.File(output_path, 'w') as f:
            #create main groups
            raw_data_group = f.create_group('raw_data')
            preprocessed_data_group = f.create_group('preprocessed_data')
            segmented_data_group = f.create_group('segmented_data')
            
            #create train and test groups under segmented_data
            train_group = segmented_data_group.create_group('train')
            test_group = segmented_data_group.create_group('test')
            
            #if raw data is provided, store it in the HDF5 file
            if raw_data_dict:
                for member_name, data_df in raw_data_dict.items():
                    member_group = raw_data_group.create_group(member_name)
                    
                    #store data
                    member_group.create_dataset('time', data=data_df['time'].values)
                    member_group.create_dataset('x', data=data_df['x'].values)
                    member_group.create_dataset('y', data=data_df['y'].values)
                    member_group.create_dataset('z', data=data_df['z'].values)
                    member_group.create_dataset('label', data=np.array(data_df['label'].values, dtype='S10'))
            
        print(f"HDF5 file structure created at {output_path}")
    except Exception as e:
        print(f"Error creating HDF5 file: {e}")

def visualize_raw_data(data_df, output_path=None):

    try:
        plt.figure(figsize=(12, 8))
        
        #plot x, y, z acceleration
        plt.subplot(3, 1, 1)
        plt.plot(data_df['time'], data_df['x'], 'r-', label='X-axis')
        plt.title('X-axis Acceleration')
        plt.xlabel('Time (s)')
        plt.ylabel('Acceleration (m/s²)')
        plt.grid(True)
        
        plt.subplot(3, 1, 2)
        plt.plot(data_df['time'], data_df['y'], 'g-', label='Y-axis')
        plt.title('Y-axis Acceleration')
        plt.xlabel('Time (s)')
        plt.ylabel('Acceleration (m/s²)')
        plt.grid(True)
        
        plt.subplot(3, 1, 3)
        plt.plot(data_df['time'], data_df['z'], 'b-', label='Z-axis')
        plt.title('Z-axis Acceleration')
        plt.xlabel('Time (s)')
        plt.ylabel('Acceleration (m/s²)')
        plt.grid(True)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path)
            print(f"Visualization saved to {output_path}")
        else:
            plt.show()
            
    except Exception as e:
        print(f"Error visualizing data: {e}")

def main():

    print("Data Collection Module")
    print("This module provides functions for collecting and organizing accelerometer data.")
    print("To use this module, import it in your script and call its functions.")
    print("Example:")
    print("  from data_collection import read_csv_data, label_data, save_to_csv")
    print("  data = read_csv_data('path/to/your/data.csv')")
    print("  labeled_data = label_data(data, 'walking')")
    print("  save_to_csv(labeled_data, 'labeled_walking_data.csv')")

if __name__ == "__main__":
    main()

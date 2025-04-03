"""
Visualization Module for Jumping vs Walking Classification

This module handles the visualization of data at various stages of the pipeline,
including raw data, preprocessed data, feature distributions, and model performance.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
import h5py

def plot_raw_accelerometer_data(data_df, activity_label=None, output_path=None):
    """
    Plot raw accelerometer data for all three axes.
    
    Args:
        data_df (pandas.DataFrame): DataFrame containing accelerometer data
        activity_label (str, optional): Label for the activity ('walking' or 'jumping')
        output_path (str, optional): Path to save the visualization
    """
    try:
        plt.figure(figsize=(12, 8))
        
        # Plot x, y, z accelerometer data
        plt.subplot(3, 1, 1)
        plt.plot(data_df['time'], data_df['x'], 'r-', label='X-axis')
        plt.title(f'X-axis Acceleration{f" - {activity_label.capitalize()}" if activity_label else ""}')
        plt.xlabel('Time (s)')
        plt.ylabel('Acceleration (m/s²)')
        plt.grid(True)
        
        plt.subplot(3, 1, 2)
        plt.plot(data_df['time'], data_df['y'], 'g-', label='Y-axis')
        plt.title(f'Y-axis Acceleration{f" - {activity_label.capitalize()}" if activity_label else ""}')
        plt.xlabel('Time (s)')
        plt.ylabel('Acceleration (m/s²)')
        plt.grid(True)
        
        plt.subplot(3, 1, 3)
        plt.plot(data_df['time'], data_df['z'], 'b-', label='Z-axis')
        plt.title(f'Z-axis Acceleration{f" - {activity_label.capitalize()}" if activity_label else ""}')
        plt.xlabel('Time (s)')
        plt.ylabel('Acceleration (m/s²)')
        plt.grid(True)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path)
            print(f"Raw data visualization saved to {output_path}")
        else:
            plt.show()
            
    except Exception as e:
        print(f"Error visualizing raw data: {e}")

def plot_3d_acceleration(data_df, activity_label=None, output_path=None):
    """
    Create a 3D visualization of accelerometer data.
    
    Args:
        data_df (pandas.DataFrame): DataFrame containing accelerometer data
        activity_label (str, optional): Label for the activity ('walking' or 'jumping')
        output_path (str, optional): Path to save the visualization
    """
    try:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot 3D trajectory
        ax.plot(data_df['x'], data_df['y'], data_df['z'], 'b-', alpha=0.7)
        
        # Add points to show direction
        step = max(1, len(data_df) // 50)  # Show about 50 points
        ax.scatter(data_df['x'][::step], data_df['y'][::step], data_df['z'][::step], 
                   c=data_df.index[::step], cmap='viridis', s=30)
        
        ax.set_xlabel('X-axis Acceleration (m/s²)')
        ax.set_ylabel('Y-axis Acceleration (m/s²)')
        ax.set_zlabel('Z-axis Acceleration (m/s²)')
        
        title = '3D Acceleration Trajectory'
        if activity_label:
            title += f' - {activity_label.capitalize()}'
        ax.set_title(title)
        
        if output_path:
            plt.savefig(output_path)
            print(f"3D acceleration visualization saved to {output_path}")
        else:
            plt.show()
            
    except Exception as e:
        print(f"Error visualizing 3D acceleration: {e}")

def plot_acceleration_magnitude(data_df, activity_label=None, output_path=None):
    """
    Plot the magnitude of acceleration over time.
    
    Args:
        data_df (pandas.DataFrame): DataFrame containing accelerometer data
        activity_label (str, optional): Label for the activity ('walking' or 'jumping')
        output_path (str, optional): Path to save the visualization
    """
    try:
        # Calculate magnitude
        magnitude = np.sqrt(data_df['x']**2 + data_df['y']**2 + data_df['z']**2)
        
        plt.figure(figsize=(12, 6))
        plt.plot(data_df['time'], magnitude, 'k-')
        
        title = 'Acceleration Magnitude'
        if activity_label:
            title += f' - {activity_label.capitalize()}'
        plt.title(title)
        
        plt.xlabel('Time (s)')
        plt.ylabel('Magnitude (m/s²)')
        plt.grid(True)
        
        if output_path:
            plt.savefig(output_path)
            print(f"Acceleration magnitude visualization saved to {output_path}")
        else:
            plt.show()
            
    except Exception as e:
        print(f"Error visualizing acceleration magnitude: {e}")

def plot_activity_comparison(walking_df, jumping_df, output_path=None):
    """
    Create a comparison visualization between walking and jumping activities.
    
    Args:
        walking_df (pandas.DataFrame): DataFrame containing walking accelerometer data
        jumping_df (pandas.DataFrame): DataFrame containing jumping accelerometer data
        output_path (str, optional): Path to save the visualization
    """
    try:
        # Ensure both dataframes have a time column
        if 'time' not in walking_df.columns or 'time' not in jumping_df.columns:
            raise ValueError("Both DataFrames must contain a 'time' column")
        
        # Normalize time to start from 0 for both activities
        walking_df = walking_df.copy()
        jumping_df = jumping_df.copy()
        
        walking_df['time'] = walking_df['time'] - walking_df['time'].min()
        jumping_df['time'] = jumping_df['time'] - jumping_df['time'].min()
        
        # Limit to the first 10 seconds for clarity
        walking_df = walking_df[walking_df['time'] <= 10]
        jumping_df = jumping_df[jumping_df['time'] <= 10]
        
        plt.figure(figsize=(15, 10))
        
        # X-axis comparison
        plt.subplot(3, 1, 1)
        plt.plot(walking_df['time'], walking_df['x'], 'b-', label='Walking')
        plt.plot(jumping_df['time'], jumping_df['x'], 'r-', label='Jumping')
        plt.title('X-axis Acceleration: Walking vs. Jumping')
        plt.xlabel('Time (s)')
        plt.ylabel('Acceleration (m/s²)')
        plt.legend()
        plt.grid(True)
        
        # Y-axis comparison
        plt.subplot(3, 1, 2)
        plt.plot(walking_df['time'], walking_df['y'], 'b-', label='Walking')
        plt.plot(jumping_df['time'], jumping_df['y'], 'r-', label='Jumping')
        plt.title('Y-axis Acceleration: Walking vs. Jumping')
        plt.xlabel('Time (s)')
        plt.ylabel('Acceleration (m/s²)')
        plt.legend()
        plt.grid(True)
        
        # Z-axis comparison
        plt.subplot(3, 1, 3)
        plt.plot(walking_df['time'], walking_df['z'], 'b-', label='Walking')
        plt.plot(jumping_df['time'], jumping_df['z'], 'r-', label='Jumping')
        plt.title('Z-axis Acceleration: Walking vs. Jumping')
        plt.xlabel('Time (s)')
        plt.ylabel('Acceleration (m/s²)')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path)
            print(f"Activity comparison visualization saved to {output_path}")
        else:
            plt.show()
            
    except Exception as e:
        print(f"Error visualizing activity comparison: {e}")

def plot_frequency_spectrum(data_df, axis='all', activity_label=None, output_path=None):
    """
    Plot the frequency spectrum of accelerometer data.
    
    Args:
        data_df (pandas.DataFrame): DataFrame containing accelerometer data
        axis (str): Which axis to plot ('x', 'y', 'z', or 'all')
        activity_label (str, optional): Label for the activity ('walking' or 'jumping')
        output_path (str, optional): Path to save the visualization
    """
    try:
        # Calculate sampling rate
        if 'time' in data_df.columns and len(data_df) > 1:
            time_diff = data_df['time'].diff().dropna()
            if not time_diff.empty:
                avg_time_diff = time_diff.mean()
                if avg_time_diff > 0:
                    sampling_rate = 1 / avg_time_diff
                else:
                    sampling_rate = 100  # Default value
            else:
                sampling_rate = 100  # Default value
        else:
            sampling_rate = 100  # Default value
        
        if axis == 'all':
            axes_to_plot = ['x', 'y', 'z']
            fig, axs = plt.subplots(3, 1, figsize=(12, 10))
        else:
            if axis not in ['x', 'y', 'z']:
                raise ValueError("Axis must be 'x', 'y', 'z', or 'all'")
            axes_to_plot = [axis]
            fig, axs = plt.subplots(1, 1, figsize=(12, 6))
            axs = [axs]  # Make it a list for consistent indexing
        
        for i, ax_name in enumerate(axes_to_plot):
            # Get the signal
            signal = data_df[ax_name].values
            
            # Compute FFT
            n = len(signal)
            fft_result = np.fft.fft(signal)
            freq = np.fft.fftfreq(n, d=1/sampling_rate)
            
            # Only consider the positive frequencies
            positive_freq_idx = np.where(freq > 0)[0]
            freq = freq[positive_freq_idx]
            magnitude = np.abs(fft_result[positive_freq_idx])
            
            # Plot
            axs[i].plot(freq, magnitude)
            
            title = f'{ax_name.upper()}-axis Frequency Spectrum'
            if activity_label:
                title += f' - {activity_label.capitalize()}'
            axs[i].set_title(title)
            
            axs[i].set_xlabel('Frequency (Hz)')
            axs[i].set_ylabel('Magnitude')
            axs[i].grid(True)
            
            # Limit x-axis to show relevant frequencies (up to 20 Hz is usually sufficient)
            axs[i].set_xlim(0, min(20, max(freq)))
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path)
            print(f"Frequency spectrum visualization saved to {output_path}")
        else:
            plt.show()
            
    except Exception as e:
        print(f"Error visualizing frequency spectrum: {e}")

def plot_feature_distributions(features_df, top_n=10, output_path=None):
    """
    Plot distributions of the most important features by variance.
    
    Args:
        features_df (pandas.DataFrame): DataFrame containing extracted features
        top_n (int): Number of top features to plot
        output_path (str, optional): Path to save the visualization
    """
    try:
        # Check if label column exists
        if 'label' not in features_df.columns:
            print("Label column not found in features DataFrame")
            return
        
        # Get feature columns
        feature_cols = [col for col in features_df.columns if col != 'label']
        
        # Select top features by variance
        feature_vars = features_df[feature_cols].var().sort_values(ascending=False)
        top_features = feature_vars.index[:top_n].tolist()
        
        # Create figure
        n_rows = (top_n + 1) // 2  # Ceiling division
        plt.figure(figsize=(15, n_rows * 4))
        
        # Plot feature distributions by class
        for i, feature in enumerate(top_features):
            plt.subplot(n_rows, 2, i+1)
            sns.histplot(data=features_df, x=feature, hue='label', kde=True, element='step')
            plt.title(f'{feature}')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path)
            print(f"Feature distributions visualization saved to {output_path}")
        else:
            plt.show()
            
    except Exception as e:
        print(f"Error visualizing feature distributions: {e}")

def visualize_data_from_hdf5(hdf5_path, output_dir):
    """
    Create visualizations from data stored in the HDF5 file.
    
    Args:
        hdf5_path (str): Path to the HDF5 file
        output_dir (str): Directory to save visualizations
    """
    try:
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        with h5py.File(hdf5_path, 'r') as f:
            # Visualize raw data
            if 'raw_data' in f:
                raw_data_group = f['raw_data']
                for member_name in raw_data_group:
                    member_group = raw_data_group[member_name]
                    
                    # Extract data
                    time = member_group['time'][:]
                    x = member_group['x'][:]
                    y = member_group['y'][:]
                    z = member_group['z'][:]
                    
                    # Create DataFrame
                    data_df = pd.DataFrame({
                        'time': time,
                        'x': x,
                        'y': y,
                        'z': z
                    })
                    
                    # Get label if available
                    label = None
                    if 'label' in member_group:
                        label = member_group['label'][0].decode('utf-8')
                    
                    # Create visualizations
                    plot_raw_accelerometer_data(
                        data_df, 
                        activity_label=label,
                        output_path=os.path.join(output_dir, f'{member_name}_raw_data.png')
                    )
                    
                    plot_3d_acceleration(
                        data_df, 
                        activity_label=label,
                        output_path=os.path.join(output_dir, f'{member_name}_3d_acceleration.png')
                    )
                    
                    plot_acceleration_magnitude(
                        data_df, 
                        activity_label=label,
                        output_path=os.path.join(output_dir, f'{member_name}_acceleration_magnitude.png')
                    )
                    
                    plot_frequency_spectrum(
                        data_df, 
                        axis='all',
                        activity_label=label,
                        output_path=os.path.join(output_dir, f'{member_name}_frequency_spectrum.png')
                    )
            
            # Visualize features if available
            if 'features' in f and 'train' in f['features']:
                train_group = f['features']['train']
                
                # Load feature names, values, and labels
                feature_names = [name.decode('utf-8') for name in train_group['feature_names']]
                feature_values = train_group['feature_values'][:]
                
                if 'labels' in train_group:
                    labels = np.array([label.decode('utf-8') for label in train_group['labels']])
                    
                    # Create DataFrame
                    features_df = pd.DataFrame(feature_values, columns=feature_names)
                    features_df['label'] = labels
                    
                    # Create feature distribution visualization
                    plot_feature_distributions(
                        features_df,
                        top_n=10,
                        output_path=os.path.join(output_dir, 'feature_distributions.png')
                    )
        
        print(f"Visualizations saved to {output_dir}")
    
    except Exception as e:
        print(f"Error creating visualizations from HDF5: {e}")

def main():
    """
    Main function to demonstrate the visualization module functionality.
    """
    # Example usage
    print("Visualization Module")
    print("This module provides functions for visualizing accelerometer data and features.")
    print("To use this module, import it in your <response clipped><NOTE>To save on context only part of this file has been shown to you. You should retry this tool after you have searched inside the file with `grep -n` in order to find the line numbers of what you are looking for.</NOTE>
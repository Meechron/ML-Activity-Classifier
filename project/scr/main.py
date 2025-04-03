import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import h5py
import joblib

#constants
HEADERS = ['Time (s)', 'Acceleration x (m/s^2)', 'Acceleration y (m/s^2)', 'Acceleration z (m/s^2)',
           'Absolute acceleration (m/s^2)']


class JumpingWalkingClassifier:
    def __init__(self, root):
        """Initialize the application"""
        self.root = root
        self.root.title("Jumping vs Walking Classifier")
        self.root.geometry("1000x700")

        # Initialize variables
        self.csv_file_path = tk.StringVar()
        self.hdf5_file_path = tk.StringVar(value="./data.h5")
        self.model_file_path = tk.StringVar(value="./model.pkl")
        self.activity_type = tk.StringVar(value="walking")
        self.window_size = tk.IntVar(value=50)
        self.model = None

        # Create main notebook
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Create tabs
        self.data_tab = ttk.Frame(self.notebook)
        self.preprocess_tab = ttk.Frame(self.notebook)
        self.visualize_tab = ttk.Frame(self.notebook)
        self.classify_tab = ttk.Frame(self.notebook)

        self.notebook.add(self.data_tab, text="Data Collection")
        self.notebook.add(self.preprocess_tab, text="Preprocessing")
        self.notebook.add(self.visualize_tab, text="Visualization")
        self.notebook.add(self.classify_tab, text="Classification")

        # Setup each tab
        self.setup_data_tab()
        self.setup_preprocess_tab()
        self.setup_visualize_tab()
        self.setup_classify_tab()

        # Status bar
        self.status_var = tk.StringVar()
        self.status_bar = ttk.Label(root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        self.status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.status_var.set("Ready")

    def setup_data_tab(self):
        """Setup the data collection tab"""
        frame = ttk.LabelFrame(self.data_tab, text="Data Collection", padding=10)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # CSV file selection
        ttk.Label(frame, text="CSV File:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame, textvariable=self.csv_file_path, width=50).grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(frame, text="Browse...", command=self.browse_csv).grid(row=0, column=2, padx=5, pady=5)

        # HDF5 file selection
        ttk.Label(frame, text="HDF5 File:").grid(row=1, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame, textvariable=self.hdf5_file_path, width=50).grid(row=1, column=1, padx=5, pady=5)
        ttk.Button(frame, text="Browse...", command=self.browse_hdf5).grid(row=1, column=2, padx=5, pady=5)

        # Activity type selection
        ttk.Label(frame, text="Activity Type:").grid(row=2, column=0, sticky=tk.W, pady=5)
        ttk.Radiobutton(frame, text="Walking", variable=self.activity_type, value="walking").grid(row=2, column=1,
                                                                                                  sticky=tk.W, padx=5,
                                                                                                  pady=5)
        ttk.Radiobutton(frame, text="Jumping", variable=self.activity_type, value="jumping").grid(row=2, column=1,
                                                                                                  padx=5, pady=5)

        # Buttons
        button_frame = ttk.Frame(frame)
        button_frame.grid(row=3, column=0, columnspan=3, pady=10)

        ttk.Button(button_frame, text="Create HDF5", command=self.create_hdf5).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Add Data to HDF5", command=self.add_data_to_hdf5).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="View HDF5 Structure", command=self.view_hdf5_structure).pack(side=tk.LEFT,
                                                                                                    padx=5)

        # Instructions
        instructions = ttk.LabelFrame(self.data_tab, text="Instructions", padding=10)
        instructions.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        instruction_text = """
        Data Collection Steps:
        1. Collect accelerometer data using a smartphone app (e.g., Phyphox)
        2. Export the data as CSV files
        3. Create an HDF5 file to store the data
        4. Add your data to the HDF5 file with proper labeling

        CSV Format Requirements:
        - Must contain columns for time and x, y, z acceleration
        - Recommended headers: 'Time (s)', 'Acceleration x (m/s^2)', 'Acceleration y (m/s^2)', 'Acceleration z (m/s^2)'
        """

        ttk.Label(instructions, text=instruction_text, wraplength=900, justify=tk.LEFT).pack(fill=tk.BOTH, expand=True)

    def setup_preprocess_tab(self):
        """Setup the preprocessing tab"""
        frame = ttk.LabelFrame(self.preprocess_tab, text="Preprocessing Options", padding=10)
        frame.pack(fill=tk.X, padx=10, pady=10)

        # Window size for filtering
        ttk.Label(frame, text="Window Size:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Scale(frame, from_=10, to=500, variable=self.window_size, orient=tk.HORIZONTAL, length=300).grid(row=0,
                                                                                                             column=1,
                                                                                                             padx=5,
                                                                                                             pady=5)
        ttk.Label(frame, textvariable=self.window_size).grid(row=0, column=2, padx=5, pady=5)

        # Buttons
        button_frame = ttk.Frame(frame)
        button_frame.grid(row=1, column=0, columnspan=3, pady=10)

        ttk.Button(button_frame, text="Apply Low-Pass Filter", command=self.apply_filter).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Segment Data", command=self.segment_data).pack(side=tk.LEFT, padx=5)

        # Output area
        output_frame = ttk.LabelFrame(self.preprocess_tab, text="Output", padding=10)
        output_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.preprocess_output = tk.Text(output_frame, wrap=tk.WORD, height=10)
        self.preprocess_output.pack(fill=tk.BOTH, expand=True)

        # Add scrollbar
        scrollbar = ttk.Scrollbar(self.preprocess_output, command=self.preprocess_output.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.preprocess_output.config(yscrollcommand=scrollbar.set)

    def setup_visualize_tab(self):
        """Setup the visualization tab"""
        frame = ttk.LabelFrame(self.visualize_tab, text="Visualization Options", padding=10)
        frame.pack(fill=tk.X, padx=10, pady=10)

        # Buttons
        button_frame = ttk.Frame(frame)
        button_frame.pack(fill=tk.X, pady=10)

        ttk.Button(button_frame, text="Raw Data", command=self.visualize_raw_data).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Filtered Data", command=self.visualize_filtered_data).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Segments", command=self.visualize_segments).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="3D Acceleration", command=self.visualize_3d).pack(side=tk.LEFT, padx=5)

        # Plot area
        self.plot_frame = ttk.LabelFrame(self.visualize_tab, text="Plot", padding=10)
        self.plot_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def setup_classify_tab(self):
        """Setup the classification tab"""
        frame = ttk.LabelFrame(self.classify_tab, text="Classification Options", padding=10)
        frame.pack(fill=tk.X, padx=10, pady=10)

        # Model file selection
        ttk.Label(frame, text="Model File:").grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Entry(frame, textvariable=self.model_file_path, width=50).grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(frame, text="Browse...", command=self.browse_model).grid(row=0, column=2, padx=5, pady=5)

        # Buttons
        button_frame = ttk.Frame(frame)
        button_frame.grid(row=1, column=0, columnspan=3, pady=10)

        ttk.Button(button_frame, text="Extract Features", command=self.extract_features).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Train Model", command=self.train_model).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Load Model", command=self.load_model).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Classify New Data", command=self.classify_data).pack(side=tk.LEFT, padx=5)

        # Results area
        results_frame = ttk.LabelFrame(self.classify_tab, text="Results", padding=10)
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.results_text = tk.Text(results_frame, wrap=tk.WORD, height=10)
        self.results_text.pack(fill=tk.BOTH, expand=True)

        # Add scrollbar
        scrollbar = ttk.Scrollbar(self.results_text, command=self.results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.config(yscrollcommand=scrollbar.set)

    def browse_csv(self):
        """Browse for CSV file"""
        file_path = filedialog.askopenfilename(
            title="Select CSV File",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
        )
        if file_path:
            self.csv_file_path.set(file_path)
            self.status_var.set(f"Selected CSV file: {file_path}")

    def browse_hdf5(self):
        """Browse for HDF5 file"""
        file_path = filedialog.askopenfilename(
            title="Select HDF5 File",
            filetypes=[("HDF5 Files", "*.h5"), ("All Files", "*.*")]
        )
        if file_path:
            self.hdf5_file_path.set(file_path)
            self.status_var.set(f"Selected HDF5 file: {file_path}")

    def browse_model(self):
        """Browse for model file"""
        file_path = filedialog.askopenfilename(
            title="Select Model File",
            filetypes=[("Pickle Files", "*.pkl"), ("All Files", "*.*")]
        )
        if file_path:
            self.model_file_path.set(file_path)
            self.status_var.set(f"Selected model file: {file_path}")

    def create_hdf5(self):
        """Create a new HDF5 file"""
        try:
            hdf_path = self.hdf5_file_path.get()

            # Check if file already exists
            if os.path.exists(hdf_path):
                if not messagebox.askyesno("File Exists",
                                           f"The file {hdf_path} already exists. Overwrite?"):
                    return

            # Create HDF5 file
            with h5py.File(hdf_path, 'w') as hdf:
                # Create main groups
                raw_data = hdf.create_group('Raw data')
                preprocessed_data = hdf.create_group('Pre-processed data')
                segmented_data = hdf.create_group('Segmented data')

                # Create train and test groups under segmented data
                segmented_data.create_group('Train')
                segmented_data.create_group('Test')

            self.status_var.set(f"Created HDF5 file: {hdf_path}")
            messagebox.showinfo("Success", f"Created HDF5 file: {hdf_path}")
        except Exception as e:
            self.status_var.set(f"Error creating HDF5 file: {str(e)}")
            messagebox.showerror("Error", f"Error creating HDF5 file: {str(e)}")

    def add_data_to_hdf5(self):
        """Add data from CSV to HDF5 file"""
        try:
            csv_path = self.csv_file_path.get()
            hdf_path = self.hdf5_file_path.get()
            activity_type = self.activity_type.get()

            # Check if files exist
            if not os.path.exists(csv_path):
                messagebox.showerror("Error", f"CSV file not found: {csv_path}")
                return

            if not os.path.exists(hdf_path):
                if messagebox.askyesno("File Not Found",
                                       f"The HDF5 file {hdf_path} does not exist. Create it?"):
                    self.create_hdf5()
                else:
                    return

            # Read CSV data
            data = pd.read_csv(csv_path)

            # Check if data has the required columns
            if len(data.columns) < 4:
                messagebox.showerror("Error", "CSV file must have at least 4 columns (time, x, y, z)")
                return

            # Rename columns if needed
            if len(data.columns) == 4 and list(data.columns) != HEADERS[:4]:
                data.columns = HEADERS[:4]
                # Calculate absolute acceleration if not present
                data[HEADERS[4]] = np.sqrt(
                    data[HEADERS[1]] ** 2 +
                    data[HEADERS[2]] ** 2 +
                    data[HEADERS[3]] ** 2
                )
            elif len(data.columns) == 5 and list(data.columns) != HEADERS:
                data.columns = HEADERS

            # Add data to HDF5 file
            with h5py.File(hdf_path, 'a') as hdf:
                # Create group for member if it doesn't exist
                member_name = 'member1'  # Default member name
                if f'Raw data/{member_name}' not in hdf:
                    hdf.create_group(f'Raw data/{member_name}')

                if f'Pre-processed data/{member_name}' not in hdf:
                    hdf.create_group(f'Pre-processed data/{member_name}')

                # Create dataset with proper naming based on activity type
                prefix = 'w_' if activity_type.lower() == 'walking' else 'j_'
                dataset_name = f"{prefix}trial1"  # Default trial name

                # Check if dataset already exists
                counter = 1
                while f'Raw data/{member_name}/{dataset_name}' in hdf:
                    counter += 1
                    dataset_name = f"{prefix}trial{counter}"

                # Create dataset
                hdf.create_dataset(f'Raw data/{member_name}/{dataset_name}', data=data.to_numpy())

            self.status_var.set(f"Added {activity_type} data to HDF5 file: {hdf_path}")
            messagebox.showinfo("Success", f"Added {activity_type} data to HDF5 file as {dataset_name}")
        except Exception as e:
            self.status_var.set(f"Error adding data to HDF5 file: {str(e)}")
            messagebox.showerror("Error", f"Error adding data to HDF5 file: {str(e)}")

    def view_hdf5_structure(self):
        """View the structure of the HDF5 file"""
        try:
            hdf_path = self.hdf5_file_path.get()

            # Check if file exists
            if not os.path.exists(hdf_path):
                messagebox.showerror("Error", f"HDF5 file not found: {hdf_path}")
                return

            # Create a new window to display the structure
            structure_window = tk.Toplevel(self.root)
            structure_window.title("HDF5 Structure")
            structure_window.geometry("600x400")

            # Create text widget
            text = tk.Text(structure_window, wrap=tk.WORD)
            text.pack(fill=tk.BOTH, expand=True)

            # Add scrollbar
            scrollbar = ttk.Scrollbar(text, command=text.yview)
            scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
            text.config(yscrollcommand=scrollbar.set)

            # Open HDF5 file and display structure
            with h5py.File(hdf_path, 'r') as hdf:
                def display_structure(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        text.insert(tk.END, f"{name}: Dataset {obj.shape}, {obj.dtype}\n")
                    elif isinstance(obj, h5py.Group):
                        text.insert(tk.END, f"{name}: Group\n")

                # Display structure
                hdf.visititems(display_structure)

            self.status_var.set(f"Displayed structure of HDF5 file: {hdf_path}")
        except Exception as e:
            self.status_var.set(f"Error viewing HDF5 structure: {str(e)}")
            messagebox.showerror("Error", f"Error viewing HDF5 structure: {str(e)}")

    def apply_filter(self):
        """Apply low-pass filter to the data"""
        try:
            hdf_path = self.hdf5_file_path.get()
            window_size = self.window_size.get()

            # Check if file exists
            if not os.path.exists(hdf_path):
                messagebox.showerror("Error", f"HDF5 file not found: {hdf_path}")
                return

            # Clear output
            self.preprocess_output.delete(1.0, tk.END)

            # Process data
            with h5py.File(hdf_path, 'r+') as hdf:
                raw = hdf.get('Raw data')

                if raw is None:
                    self.preprocess_output.insert(tk.END, "No raw data found in HDF5 file\n")
                    return

                # Process each group
                for group_name, group in raw.items():
                    # Process each dataset in the group
                    for dataset_name, dataset in group.items():
                        self.preprocess_output.insert(tk.END, f"Processing {group_name}/{dataset_name}\n")

                        # Get the data
                        data = pd.DataFrame(dataset[:], columns=HEADERS)

                        # Check for NaN values
                        self.preprocess_output.insert(tk.END, f"NaN values: {data.isna().sum().sum()}\n")

                        # Apply rolling filter
                        x = data.iloc[:, 0]  # Time column
                        y = data.iloc[:, 1:]  # Acceleration columns

                        # Apply rolling mean
                        y_filtered = y.rolling(window_size, center=True).mean()

                        # Fill NaN values at the edges
                        y_filtered = y_filtered.fillna(method='bfill').fillna(method='ffill')

                        # Combine time and filtered acceleration data
                        filtered_data = pd.concat([x, y_filtered], axis=1)

                        # Add preprocessed data
                        preprocessed_path = f'Pre-processed data/{group_name}/{dataset_name}'

                        # Check if dataset exists and delete if it does
                        if preprocessed_path in hdf:
                            del hdf[preprocessed_path]

                        # Create dataset
                        hdf.create_dataset(preprocessed_path, data=filtered_data.to_numpy())

                        self.preprocess_output.insert(tk.END,
                                                      f"Added preprocessed data for {group_name}/{dataset_name}\n")

            self.status_var.set(f"Applied low-pass filter to data in HDF5 file: {hdf_path}")
            messagebox.showinfo("Success", f"Applied low-pass filter to data in HDF5 file: {hdf_path}")
        except Exception as e:
            self.status_var.set(f"Error applying filter: {str(e)}")
            messagebox.showerror("Error", f"Error applying filter: {str(e)}")

    def segment_data(self):
        """Segment the data into windows"""
        try:
            hdf_path = self.hdf5_file_path.get()

            # Check if file exists
            if not os.path.exists(hdf_path):
                messagebox.showerror("Error", f"HDF5 file not found: {hdf_path}")
                return

            # Clear output
            self.preprocess_output.delete(1.0, tk.END)

            # Process data
            with h5py.File(hdf_path, 'r+') as hdf:
                preprocessed = hdf.get('Pre-processed data')

                if preprocessed is None:
                    self.preprocess_output.insert(tk.END, "No preprocessed data found in HDF5 file\n")
                    return

                # Process each group
                for group_name, group in preprocessed.items():
                    # Process each dataset in the group
                    for dataset_name, dataset in group.items():
                        self.preprocess_output.insert(tk.END, f"Segmenting {group_name}/{dataset_name}\n")

                        # Get the data
                        data = pd.DataFrame(dataset[:], columns=HEADERS)

                        # Get activity type from dataset name
                        activity_type = 'walking' if dataset_name.startswith('w_') else 'jumping'

                        # Segment data into 5-second windows
                        segments = self.create_segments(data, window_size=5.0)

                        if len(segments) == 0:
                            self.preprocess_output.insert(tk.END, f"No segments created for {dataset_name}\n")
                            continue

                        # Split into training (90%) and testing (10%)
                        train_size = int(0.9 * len(segments))
                        train_segments = segments[:train_size]
                        test_segments = segments[train_size:]

                        # Add segments to HDF5
                        prefix = 'w_' if activity_type == 'walking' else 'j_'

                        # Add training segments
                        for i, segment in enumerate(train_segments):
                            dataset_path = f'Segmented data/Train/{prefix}{group_name}_{i}'
                            if dataset_path in hdf:
                                del hdf[dataset_path]
                            hdf.create_dataset(dataset_path, data=segment)

                        # Add testing segments
                        for i, segment in enumerate(test_segments):
                            dataset_path = f'Segmented data/Test/{prefix}{group_name}_{i}'
                            if dataset_path in hdf:
                                del hdf[dataset_path]
                            hdf.create_dataset(dataset_path, data=segment)

                        self.preprocess_output.insert(tk.END,
                                                      f"Added {len(train_segments)} training segments and "
                                                      f"{len(test_segments)} testing segments for {activity_type}\n")

            self.status_var.set(f"Segmented data in HDF5 file: {hdf_path}")
            messagebox.showinfo("Success", f"Segmented data in HDF5 file: {hdf_path}")
        except Exception as e:
            self.status_var.set(f"Error segmenting data: {str(e)}")
            messagebox.showerror("Error", f"Error segmenting data: {str(e)}")

    def create_segments(self, data, window_size=5.0, overlap=2.5):
        """
        Segment the data into windows of specified size with overlap

        Args:
            data: pandas DataFrame with time and acceleration data
            window_size: Size of each window in seconds
            overlap: Overlap between consecutive windows in seconds

        Returns:
            List of numpy arrays, each containing a segment
        """
        segments = []

        # Convert to numpy for easier manipulation
        data_array = data.to_numpy()

        # Get time column
        time_col = data_array[:, 0]

        # Calculate the step size in seconds
        step_size = window_size - overlap

        # Calculate the total time span
        start_time = time_col[0]
        end_time = time_col[-1]

        # Create segments
        current_start = start_time
        while current_start + window_size <= end_time:
            current_end = current_start + window_size

            # Get indices for this time window
            indices = np.where((time_col >= current_start) & (time_col < current_end))[0]

            if len(indices) > 0:
                # Extract segment data
                segment_data = data_array[indices]
                segments.append(segment_data)

            # Move to next segment
            current_start += step_size

        return segments

    def visualize_raw_data(self):
        """Visualize raw data from the HDF5 file"""
        try:
            hdf_path = self.hdf5_file_path.get()

            # Check if file exists
            if not os.path.exists(hdf_path):
                messagebox.showerror("Error", f"HDF5 file not found: {hdf_path}")
                return

            # Clear existing plot
            for widget in self.plot_frame.winfo_children():
                widget.destroy()

            # Create figure
            fig, ax = plt.subplots(figsize=(8, 6))

            with h5py.File(hdf_path, 'r') as hdf:
                raw_data = hdf.get('Raw data')

                if raw_data is None:
                    messagebox.showerror("Error", "No raw data found in HDF5 file")
                    return

                # Process each group
                for group_name, group in raw_data.items():
                    # Process each dataset in the group
                    for dataset_name, dataset in group.items():
                        # Get the data
                        data_array = dataset[:]

                        # Plot time vs x-acceleration
                        ax.plot(data_array[:, 0], data_array[:, 1],
                                label=f"{group_name}/{dataset_name}", alpha=0.7)

                # Configure plot
                ax.set_title("Raw Data - X Acceleration")
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Acceleration x (m/s^2)")
                ax.legend()
                ax.grid(True, linestyle='--', alpha=0.7)

            # Create canvas
            canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

            self.status_var.set(f"Visualized raw data from HDF5 file: {hdf_path}")
        except Exception as e:
            self.status_var.set(f"Error visualizing raw data: {str(e)}")
            messagebox.showerror("Error", f"Error visualizing raw data: {str(e)}")

    def visualize_filtered_data(self):
        """Visualize filtered data from the HDF5 file"""
        try:
            hdf_path = self.hdf5_file_path.get()

            # Check if file exists
            if not os.path.exists(hdf_path):
                messagebox.showerror("Error", f"HDF5 file not found: {hdf_path}")
                return

            # Create a new window for visualization
            vis_window = tk.Toplevel(self.root)
            vis_window.title("Filtered Data Visualization")
            vis_window.geometry("800x600")

            with h5py.File(hdf_path, 'r') as hdf:
                raw_data = hdf.get('Raw data')
                processed_data = hdf.get('Pre-processed data')

                if raw_data is None or processed_data is None:
                    messagebox.showerror("Error", "Raw or processed data not found in HDF5 file")
                    vis_window.destroy()
                    return

                # Create notebook for multiple plots
                notebook = ttk.Notebook(vis_window)
                notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

                # Process each group
                for group_name, group in raw_data.items():
                    # Process each dataset in the group
                    for dataset_name, dataset in group.items():
                        # Get the corresponding processed dataset
                        processed_dataset = processed_data.get(f"{group_name}/{dataset_name}")

                        if processed_dataset is None:
                            continue

                        # Get the data
                        raw_array = dataset[:]
                        processed_array = processed_dataset[:]

                        # Create tab for this dataset
                        tab = ttk.Frame(notebook)
                        notebook.add(tab, text=f"{group_name}/{dataset_name}")

                        # Create figure with subplots for each axis
                        fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)

                        # Plot time vs acceleration for each axis
                        for i, axis_name in enumerate(['x', 'y', 'z', 'absolute']):
                            axes[i].plot(raw_array[:, 0], raw_array[:, i + 1],
                                         label=f"Raw {axis_name}", alpha=0.5, linewidth=0.8)
                            axes[i].plot(processed_array[:, 0], processed_array[:, i + 1],
                                         label=f"Filtered {axis_name}", linewidth=1.2)
                            axes[i].set_ylabel(f"{axis_name.capitalize()} Accel. (m/s^2)")
                            axes[i].legend()
                            axes[i].grid(True, linestyle='--', alpha=0.7)

                        # Set title and x-label
                        fig.suptitle(f"Raw vs Filtered Data - {group_name}/{dataset_name}")
                        axes[-1].set_xlabel("Time (s)")

                        # Adjust layout
                        plt.tight_layout()

                        # Create canvas
                        canvas = FigureCanvasTkAgg(fig, master=tab)
                        canvas.draw()
                        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

            self.status_var.set(f"Visualized filtered data from HDF5 file: {hdf_path}")
        except Exception as e:
            self.status_var.set(f"Error visualizing filtered data: {str(e)}")
            messagebox.showerror("Error", f"Error visualizing filtered data: {str(e)}")

    def visualize_segments(self):
        """Visualize segmented data from the HDF5 file"""
        try:
            hdf_path = self.hdf5_file_path.get()

            # Check if file exists
            if not os.path.exists(hdf_path):
                messagebox.showerror("Error", f"HDF5 file not found: {hdf_path}")
                return

            # Clear existing plot
            for widget in self.plot_frame.winfo_children():
                widget.destroy()

            with h5py.File(hdf_path, 'r') as hdf:
                train_data = hdf.get('Segmented data/Train')

                if train_data is None:
                    messagebox.showerror("Error", "Segmented data not found in HDF5 file")
                    return

                # Create figure with subplots
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))

                # Process segments
                walking_count = 0
                jumping_count = 0

                for dataset_name, dataset in train_data.items():
                    is_walking = dataset_name.startswith('w_')
                    data_array = dataset[:]

                    if is_walking and walking_count < 3:
                        ax1.plot(data_array[:, 0], data_array[:, 1],
                                 label=f"Segment {walking_count + 1}", alpha=0.7)
                        walking_count += 1
                    elif not is_walking and jumping_count < 3:
                        ax2.plot(data_array[:, 0], data_array[:, 1],
                                 label=f"Segment {jumping_count + 1}", alpha=0.7)
                        jumping_count += 1

                # Configure walking plot
                ax1.set_title("Walking Segments (X Acceleration)")
                ax1.set_xlabel("Time (s)")
                ax1.set_ylabel("Acceleration x (m/s^2)")
                ax1.legend()
                ax1.grid(True, linestyle='--', alpha=0.7)

                # Configure jumping plot
                ax2.set_title("Jumping Segments (X Acceleration)")
                ax2.set_xlabel("Time (s)")
                ax2.set_ylabel("Acceleration x (m/s^2)")
                ax2.legend()
                ax2.grid(True, linestyle='--', alpha=0.7)

                # Adjust layout
                plt.tight_layout()

                # Create canvas
                canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
                canvas.draw()
                canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

            self.status_var.set(f"Visualized segmented data from HDF5 file: {hdf_path}")
        except Exception as e:
            self.status_var.set(f"Error visualizing segments: {str(e)}")
            messagebox.showerror("Error", f"Error visualizing segments: {str(e)}")

    def visualize_3d(self):
        """Visualize 3D acceleration data"""
        try:
            hdf_path = self.hdf5_file_path.get()

            # Check if file exists
            if not os.path.exists(hdf_path):
                messagebox.showerror("Error", f"HDF5 file not found: {hdf_path}")
                return

            # Create a new window for 3D visualization
            vis_window = tk.Toplevel(self.root)
            vis_window.title("3D Acceleration Visualization")
            vis_window.geometry("800x600")

            with h5py.File(hdf_path, 'r') as hdf:
                processed_data = hdf.get('Pre-processed data')

                if processed_data is None:
                    messagebox.showerror("Error", "Processed data not found in HDF5 file")
                    vis_window.destroy()
                    return

                # Create notebook for walking and jumping
                notebook = ttk.Notebook(vis_window)
                notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

                # Create tabs
                walking_tab = ttk.Frame(notebook)
                jumping_tab = ttk.Frame(notebook)

                notebook.add(walking_tab, text="Walking")
                notebook.add(jumping_tab, text="Jumping")

                # Create 3D plots
                fig_walking = plt.figure(figsize=(8, 6))
                ax_walking = fig_walking.add_subplot(111, projection='3d')

                fig_jumping = plt.figure(figsize=(8, 6))
                ax_jumping = fig_jumping.add_subplot(111, projection='3d')

                # Process each group
                for group_name, group in processed_data.items():
                    # Process each dataset in the group
                    for dataset_name, dataset in group.items():
                        # Get activity type from dataset name
                        is_walking = dataset_name.startswith('w_')

                        # Get the data
                        data_array = dataset[:]

                        # Sample points to avoid overcrowding (take every 10th point)
                        sampled_data = data_array[::10]

                        # Plot 3D acceleration
                        if is_walking:
                            ax_walking.scatter(sampled_data[:, 1], sampled_data[:, 2], sampled_data[:, 3],
                                               s=10, alpha=0.6, label=f"{group_name}/{dataset_name}")
                        else:
                            ax_jumping.scatter(sampled_data[:, 1], sampled_data[:, 2], sampled_data[:, 3],
                                               s=10, alpha=0.6, label=f"{group_name}/{dataset_name}")

                # Configure walking plot
                ax_walking.set_title("Walking Data - 3D Acceleration")
                ax_walking.set_xlabel("X Acceleration (m/s^2)")
                ax_walking.set_ylabel("Y Acceleration (m/s^2)")
                ax_walking.set_zlabel("Z Acceleration (m/s^2)")
                ax_walking.legend()

                # Configure jumping plot
                ax_jumping.set_title("Jumping Data - 3D Acceleration")
                ax_jumping.set_xlabel("X Acceleration (m/s^2)")
                ax_jumping.set_ylabel("Y Acceleration (m/s^2)")
                ax_jumping.set_zlabel("Z Acceleration (m/s^2)")
                ax_jumping.legend()

                # Create canvases
                canvas_walking = FigureCanvasTkAgg(fig_walking, master=walking_tab)
                canvas_walking.draw()
                canvas_walking.get_tk_widget().pack(fill=tk.BOTH, expand=True)

                canvas_jumping = FigureCanvasTkAgg(fig_jumping, master=jumping_tab)
                canvas_jumping.draw()
                canvas_jumping.get_tk_widget().pack(fill=tk.BOTH, expand=True)

            self.status_var.set(f"Visualized 3D acceleration data from HDF5 file: {hdf_path}")
        except Exception as e:
            self.status_var.set(f"Error visualizing 3D data: {str(e)}")
            messagebox.showerror("Error", f"Error visualizing 3D data: {str(e)}")

    def extract_features(self):
        """Extract features from segmented data"""
        try:
            hdf_path = self.hdf5_file_path.get()

            # Check if file exists
            if not os.path.exists(hdf_path):
                messagebox.showerror("Error", f"HDF5 file not found: {hdf_path}")
                return

            # Clear results
            self.results_text.delete(1.0, tk.END)

            features_list = []

            with h5py.File(hdf_path, 'r') as hdf:
                # Process training segments
                train_data = hdf.get('Segmented data/Train')
                test_data = hdf.get('Segmented data/Test')

                if train_data is None or test_data is None:
                    messagebox.showerror("Error", "Segmented data not found in HDF5 file")
                    return

                # Process training segments
                for dataset_name, dataset in train_data.items():
                    # Get activity type from dataset name
                    label = 'walking' if dataset_name.startswith('w_') else 'jumping'

                    # Get the data
                    segment = dataset[:]

                    # Extract features
                    features = self.extract_features_from_segment(segment)

                    # Add label and dataset info
                    features['label'] = label
                    features['dataset'] = dataset_name
                    features['split'] = 'train'

                    features_list.append(features)

                # Process testing segments
                for dataset_name, dataset in test_data.items():
                    # Get activity type from dataset name
                    label = 'walking' if dataset_name.startswith('w_') else 'jumping'

                    # Get the data
                    segment = dataset[:]

                    # Extract features
                    features = self.extract_features_from_segment(segment)

                    # Add label and dataset info
                    features['label'] = label
                    features['dataset'] = dataset_name
                    features['split'] = 'test'

                    features_list.append(features)

            # Convert to DataFrame
            features_df = pd.DataFrame(features_list)

            # Save to CSV
            features_csv = os.path.join(os.path.dirname(hdf_path), 'features.csv')
            features_df.to_csv(features_csv, index=False)

            # Display summary
            self.results_text.insert(tk.END, f"Extracted features from {len(features_list)} segments\n")
            self.results_text.insert(tk.END, f"Features saved to {features_csv}\n\n")

            # Display feature names
            feature_cols = [col for col in features_df.columns
                            if col not in ['label', 'dataset', 'split']]

            self.results_text.insert(tk.END, f"Extracted {len(feature_cols)} features:\n")
            for feature in feature_cols:
                self.results_text.insert(tk.END, f"- {feature}\n")

            self.status_var.set(f"Extracted features from HDF5 file: {hdf_path}")
            messagebox.showinfo("Success", f"Extracted features from {len(features_list)} segments")
        except Exception as e:
            self.status_var.set(f"Error extracting features: {str(e)}")
            messagebox.showerror("Error", f"Error extracting features: {str(e)}")

    def extract_features_from_segment(self, segment):
        """
        Extract features from a segment of accelerometer data

        Args:
            segment: numpy array with time and acceleration data

        Returns:
            Dictionary of features
        """
        # Extract x, y, z acceleration
        x = segment[:, 1]
        y = segment[:, 2]
        z = segment[:, 3]

        # Calculate magnitude if not already present
        if segment.shape[1] > 4:
            magnitude = segment[:, 4]
        else:
            magnitude = np.sqrt(x ** 2 + y ** 2 + z ** 2)

        # Calculate time domain features
        features = {
            # Mean values
            'mean_x': np.mean(x),
            'mean_y': np.mean(y),
            'mean_z': np.mean(z),
            'mean_magnitude': np.mean(magnitude),

            # Standard deviation
            'std_x': np.std(x),
            'std_y': np.std(y),
            'std_z': np.std(z),
            'std_magnitude': np.std(magnitude),

            # Min values
            'min_x': np.min(x),
            'min_y': np.min(y),
            'min_z': np.min(z),
            'min_magnitude': np.min(magnitude),

            # Max values
            'max_x': np.max(x),
            'max_y': np.max(y),
            'max_z': np.max(z),
            'max_magnitude': np.max(magnitude),

            # Range
            'range_x': np.max(x) - np.min(x),
            'range_y': np.max(y) - np.min(y),
            'range_z': np.max(z) - np.min(z),
            'range_magnitude': np.max(magnitude) - np.min(magnitude),

            # Median
            'median_x': np.median(x),
            'median_y': np.median(y),
            'median_z': np.median(z),
            'median_magnitude': np.median(magnitude),

            # Correlation between axes
            'correlation_xy': np.corrcoef(x, y)[0, 1],
            'correlation_xz': np.corrcoef(x, z)[0, 1],
            'correlation_yz': np.corrcoef(y, z)[0, 1],
        }

        return features

    def train_model(self):
        """Train a classification model"""
        try:
            hdf_path = self.hdf5_file_path.get()

            # Check if features file exists
            features_csv = os.path.join(os.path.dirname(hdf_path), 'features.csv')
            if not os.path.exists(features_csv):
                messagebox.showerror("Error", "Features file not found. Extract features first.")
                return

            # Load features
            features_df = pd.read_csv(features_csv)

            # Clear results
            self.results_text.delete(1.0, tk.END)

            # Check if the DataFrame has train/test split information
            if 'split' in features_df.columns:
                # Use predefined splits
                train_df = features_df[features_df['split'] == 'train']
                test_df = features_df[features_df['split'] == 'test']

                # Get feature columns (exclude non-numeric columns)
                feature_cols = [col for col in features_df.columns
                                if col not in ['label', 'dataset', 'split']]

                # Prepare training data
                X_train = train_df[feature_cols]
                y_train = train_df['label']

                # Prepare testing data
                X_test = test_df[feature_cols]
                y_test = test_df['label']
            else:
                # Get feature columns (exclude label column)
                feature_cols = [col for col in features_df.columns if col != 'label']

                # Prepare data
                X = features_df[feature_cols]
                y = features_df['label']

                # Split data into training and testing sets
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y
                )

            # Train logistic regression model
            model = LogisticRegression(random_state=42, max_iter=1000)
            model.fit(X_train, y_train)

            # Make predictions
            y_pred = model.predict(X_test)

            # Calculate accuracy
            accuracy = accuracy_score(y_test, y_pred)

            # Generate classification report
            report = classification_report(y_test, y_pred)

            # Create confusion matrix
            cm = confusion_matrix(y_test, y_pred)

            # Display results
            self.results_text.insert(tk.END, f"Model trained with accuracy: {accuracy:.4f}\n\n")
            self.results_text.insert(tk.END, "Classification Report:\n")
            self.results_text.insert(tk.END, report)

            self.results_text.insert(tk.END, "\nConfusion Matrix:\n")
            self.results_text.insert(tk.END, str(cm))

            # Save model
            model_path = self.model_file_path.get()
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            joblib.dump(model, model_path)

            # Store model
            self.model = model

            self.status_var.set(f"Trained model with accuracy: {accuracy:.4f}")
            messagebox.showinfo("Success", f"Trained model with accuracy: {accuracy:.4f}\nModel saved to {model_path}")
        except Exception as e:
            self.status_var.set(f"Error training model: {str(e)}")
            messagebox.showerror("Error", f"Error training model: {str(e)}")

    def load_model(self):
        """Load a trained model"""
        try:
            model_path = self.model_file_path.get()

            # Check if file exists
            if not os.path.exists(model_path):
                messagebox.showerror("Error", f"Model file not found: {model_path}")
                return

            # Load model
            self.model = joblib.load(model_path)

            self.status_var.set(f"Loaded model from {model_path}")
            messagebox.showinfo("Success", f"Loaded model from {model_path}")
        except Exception as e:
            self.status_var.set(f"Error loading model: {str(e)}")
            messagebox.showerror("Error", f"Error loading model: {str(e)}")

    def classify_data(self):
        """Classify new data"""
        try:
            # Check if model is loaded
            if self.model is None:
                messagebox.showerror("Error", "No model loaded. Train or load a model first.")
                return

            # Ask for CSV file
            file_path = filedialog.askopenfilename(
                title="Select CSV File to Classify",
                filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")]
            )

            if not file_path:
                return

            # Read CSV data
            data = pd.read_csv(file_path)

            # Handle different column formats
            if len(data.columns) == 4:
                # If 4 columns, rename and calculate absolute acceleration
                data.columns = HEADERS[:4]

                # Calculate absolute acceleration
                data[HEADERS[4]] = np.sqrt(
                    data[HEADERS[1]] ** 2 +
                    data[HEADERS[2]] ** 2 +
                    data[HEADERS[3]] ** 2
                )
            elif len(data.columns) == 5:
                # If 5 columns, just rename
                data.columns = HEADERS
            else:
                raise ValueError(f"Expected 4 or 5 columns, got {len(data.columns)}")

            # Apply low-pass filter
            x = data.iloc[:, 0]  # Time column
            y = data.iloc[:, 1:]  # Acceleration columns

            # Apply rolling mean
            window_size = self.window_size.get()
            y_filtered = y.rolling(window_size, center=True).mean()

            # Fill NaN values at the edges
            y_filtered = y_filtered.fillna(method='bfill').fillna(method='ffill')

            # Combine time and filtered acceleration data
            filtered_data = pd.concat([x, y_filtered], axis=1)

            # Segment data
            segments = self.create_segments(filtered_data)

            if len(segments) == 0:
                messagebox.showerror("Error", "No segments found in data")
                return

            # Extract features from segments
            features_list = []
            for segment in segments:
                features = self.extract_features_from_segment(segment)
                features_list.append(features)

            # Convert to DataFrame
            features_df = pd.DataFrame(features_list)

            # Get feature columns used by the model
            model_features = self.model.feature_names_in_

            # Ensure all model features are present
            for feature in model_features:
                if feature not in features_df.columns:
                    features_df[feature] = 0  # Add missing features with default value

            # Select only the features used by the model
            X = features_df[model_features]

            # Make predictions
            predictions = self.model.predict(X)
            probabilities = self.model.predict_proba(X)

            # Count occurrences of each class
            walking_count = sum(1 for p in predictions if p == 'walking')
            jumping_count = sum(1 for p in predictions if p == 'jumping')

            # Determine overall classification
            total_segments = len(segments)
            walking_percentage = (walking_count / total_segments) * 100
            jumping_percentage = (jumping_count / total_segments) * 100

            overall_class = 'walking' if walking_count > jumping_count else 'jumping'
            confidence = max(walking_percentage, jumping_percentage)

            # Display results
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, f"Classification Results for {file_path}\n\n")
            self.results_text.insert(tk.END, f"Total segments: {total_segments}\n")
            self.results_text.insert(tk.END, f"Walking segments: {walking_count} ({walking_percentage:.1f}%)\n")
            self.results_text.insert(tk.END, f"Jumping segments: {jumping_count} ({jumping_percentage:.1f}%)\n\n")
            self.results_text.insert(tk.END, f"Overall classification: {overall_class.upper()}\n")
            self.results_text.insert(tk.END, f"Confidence: {confidence:.1f}%\n\n")

            # Display segment details
            self.results_text.insert(tk.END, "Segment Details:\n")
            for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
                max_prob = max(prob)
                self.results_text.insert(tk.END, f"Segment {i + 1}: {pred} (confidence: {max_prob:.2f})\n")

            self.status_var.set(f"Classified file as {overall_class} with {confidence:.1f}% confidence")
            messagebox.showinfo("Classification Result",
                                f"The activity in the file is classified as: {overall_class.upper()}\n"
                                f"Confidence: {confidence:.1f}%")
        except Exception as e:
            self.status_var.set(f"Error classifying data: {str(e)}")
            messagebox.showerror("Error", f"Error classifying data: {str(e)}")


def main():
    root = tk.Tk()
    app = JumpingWalkingClassifier(root)
    root.mainloop()


if __name__ == "__main__":
    main()

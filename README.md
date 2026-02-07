# ML Activity Classifier

A machine learning pipeline that classifies physical activities (walking vs. jumping) from smartphone accelerometer data. Built with Python, scikit-learn, and a Tkinter-based GUI.

## Overview

This project implements a complete ML workflow: raw sensor data goes in, and activity predictions come out. Data is collected from phone accelerometers (using apps like Phyphox), preprocessed with low-pass filtering, segmented into overlapping time windows, and classified using logistic regression on extracted statistical and frequency-domain features.

The classifier was trained on data from 4 participants and achieves reliable separation between walking and jumping patterns based on 31 engineered features.

## How It Works

1. **Data Collection** - Accelerometer CSV files (time, x, y, z acceleration) are imported and stored in HDF5 format
2. **Preprocessing** - A rolling mean filter smooths out sensor noise
3. **Segmentation** - Continuous recordings are split into 5-second windows with 50% overlap
4. **Feature Extraction** - 31 features are computed per segment:
   - Time-domain: mean, std, min, max, range, median, IQR, skewness, kurtosis
   - Frequency-domain: dominant frequency, spectral energy, spectral entropy (via FFT)
   - Cross-axis correlations (xy, xz, yz)
5. **Classification** - A logistic regression model predicts walking or jumping for each segment

## Project Structure

```
project/
  scr/
    main.py                 # Main GUI application (4 tabs)
    data_collection.py      # CSV reading and HDF5 storage
    data_preprocessing.py   # Filtering and segmentation
    feature_extraction.py   # Time/frequency domain features
    model_training.py       # Logistic regression training and evaluation
    visualization.py        # Plotting utilities
  app/
    app.py                  # Lightweight classification app
    app_data.py             # Data handling for the app

raw_data/                   # Accelerometer recordings from participants
  amir/                     #   walking and jumping trials
  eiryn/
  fayez/
  max/
```

## Requirements

- Python 3.10+
- NumPy
- Pandas
- scikit-learn
- SciPy
- h5py
- Matplotlib
- Seaborn
- Tkinter (included with most Python installations)

Install dependencies:

```
pip install numpy pandas scikit-learn scipy h5py matplotlib seaborn
```

## Usage

### GUI Application

Run the main application:

```
python project/scr/main.py
```

The GUI has four tabs:
- **Data Collection** - Import CSV files and organize them in HDF5 storage
- **Preprocessing** - Apply low-pass filter and segment the data
- **Visualization** - Plot raw, filtered, and segmented data; view frequency spectra
- **Classification** - Extract features, train the model, and classify new recordings

### Classifying New Data

1. Record accelerometer data on your phone (CSV format with time, x, y, z columns)
2. Open the Classification tab
3. Load the trained model or train a new one
4. Import your CSV file and get a walking/jumping prediction

## Data Format

Input CSV files should have the following columns:

| Time (s) | Acceleration x (m/s^2) | Acceleration y (m/s^2) | Acceleration z (m/s^2) | Absolute acceleration (m/s^2) |
|-----------|------------------------|------------------------|------------------------|-------------------------------|
| 0.0109    | -0.5245                | 0.6869                 | 9.1388                 | 9.1796                        |

The sampling rate is approximately 100 Hz.

## Model Details

- **Algorithm**: Logistic Regression (scikit-learn, max_iter=1000)
- **Features**: 31 engineered features per 5-second window
- **Train/Test Split**: 90/10
- **Output**: Binary classification (walking or jumping) with per-segment voting for final prediction

## Contributors

- Amirkhan Mirzalimov
- Max Uger
- Eiryn
- Fayez

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

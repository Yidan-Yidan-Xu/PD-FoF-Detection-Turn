import numpy as np
from utils import stride_length_calculator as slc
import matplotlib.pyplot as plt


def data_windowing(subset_data, window_size, time_step, col_list=None):
    """
    Slice the input IMU dataframe into overlapping windows (as DataFrames).

    Args:
        subset_data: pd.DataFrame with timestamp and IMU columns.
        window_size: number of rows per window (e.g., 128).
        time_step: number of rows to slide (e.g., 64 for 50% overlap).
        col_list: list of columns to keep (e.g., ['ax', 'ay', 'az', 'gx', 'gy', 'gz']).

    Returns:
        List of DataFrames, each of shape (window_size, len(col_list)).
    """
    data_sliced = []

    if col_list is None:
        col_list = subset_data.columns  # use all columns by default

    for i in range(0, len(subset_data) - window_size, time_step):
        window_data = subset_data.iloc[i: i + window_size][col_list]
        data_sliced.append(window_data.reset_index(drop=True))

    # data_sliced = np.array(data_sliced, dtype=np.float32)

    return data_sliced

def extract_turn_windows(imu_data, turns, col_list, time_before = 0, time_after = 0):
    session_data_windows = []

    # Iterate through each turn's time interval
    for turn in turns:
        start_time, end_time = turn  # Get the start and end time of each turn
        if start_time >= time_before:
            start_time -= time_before
        if end_time <= max(imu_data['timestamp'])-time_after:
            end_time += time_after
        window_data = imu_data[(imu_data['timestamp'] >= start_time) & (imu_data['timestamp'] <= end_time)]
        window_data = window_data[col_list]
        session_data_windows.append(window_data.reset_index(drop=True))  # Add the extracted data to session_data_windows list

    return session_data_windows

def generate_stride_feature_original(imu_data, cutoff_frequency, sample_frequency):
    accel_data = imu_data[['ax', 'ay', 'az']].to_numpy()
    gyro_data = imu_data[['gx', 'gy', 'gz']].to_numpy()
    timestamps = imu_data['timestamp'].to_numpy()

    # Apply low-pass filter to gyroscope data
    cutoff_frequency = 1.5  # Cutoff frequency in Hz
    gyro_data_filtered = slc.lowpass_filter(gyro_data, cutoff_frequency, sample_frequency)
    # gyro_data_filtered = gyro_data

    initial_orientation = np.array([1, 0, 0, 0])

    valid_strides, raw_peaks = slc.detect_midstance(gyro_data_filtered, sample_frequency)
    orientations = slc.integrate_orientation(gyro_data_filtered, initial_orientation, sample_frequency)
    gravity_removed = slc.remove_gravity(accel_data, orientations)
    # plt.figure(figsize=(15, 6))
    # plt.plot(imu_data['timestamp'], accel_data[:,0], label='Original acc x', alpha=0.5, color='blue')
    # plt.plot(imu_data['timestamp'], accel_data[:,1], label='Original acc y', alpha=0.5, color='blue')
    # plt.plot(imu_data['timestamp'], accel_data[:,2], label='Original acc z', alpha=0.5, color='blue')
    # plt.plot(imu_data['timestamp'], gravity_removed[:,0], label='Acc x with gravity removed', alpha=0.5, color='purple')
    # plt.plot(imu_data['timestamp'], gravity_removed[:,1], label='Acc y with gravity removed', alpha=0.5, color='purple')
    # plt.plot(imu_data['timestamp'], gravity_removed[:,2], label='Acc z with gravity removed', alpha=0.5, color='purple')
    # plt.xlabel('Time (Sec)')
    # plt.ylabel('Acc (m/s)')
    # plt.title(f'Original Acc & Acc with Gravity Removed')
    # plt.legend(loc='best')
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()
    position = slc.dedrifted_integration(imu_data, gravity_removed, valid_strides, raw_peaks, sample_frequency)
    stride_lengths, stride_velocities, stride_timestamps = slc.calculate_stride_length_and_velocity(position,
                                                                                                valid_strides,
                                                                                                timestamps,
                                                                                                sample_frequency)

    # Return stride metrics and stride length variability
    return stride_lengths, stride_velocities, stride_timestamps

def generate_stride_feature(imu_data, cutoff_frequency, sample_frequency):
    accel_data = imu_data[['ax', 'ay', 'az']].to_numpy()
    gyro_data = imu_data[['gx', 'gy', 'gz']].to_numpy()
    timestamps = imu_data['timestamp'].to_numpy()

    # Apply low-pass filter to gyroscope data
    cutoff_frequency = 1.5  # Cutoff frequency in Hz
    gyro_data_filtered = slc.lowpass_filter(gyro_data, cutoff_frequency, sample_frequency)
    accel_data_filtered = slc.lowpass_filter(accel_data, cutoff_frequency, sample_frequency)
    # gyro_data_filtered = gyro_data

    # initial_orientation = np.array([1, 0, 0, 0])

    valid_strides, raw_peaks = slc.detect_midstance(gyro_data_filtered, sample_frequency)

    def estimate_initial_orientation_from_gravity(acc_mean):
        v1 = acc_mean / np.linalg.norm(acc_mean)
        v2 = np.array([0.0, 0.0, 1.0])

        cross = np.cross(v1, v2)
        dot = np.dot(v1, v2)

        if np.isclose(dot, -1.0):
            return np.array([0.0, 1.0, 0.0, 0.0])  # 180° fallback

        q = np.array([1.0 + dot, cross[0], cross[1], cross[2]])
        return q / np.linalg.norm(q)

    # Initialize full-length gravity-removed array
    gravity_removed = np.zeros_like(accel_data, dtype=float)

    # Window around each midstance for estimating gravity direction
    w = int(0.05 * sample_frequency)  # 50 ms

    for i, (start_idx, end_idx) in enumerate(valid_strides):
        # ---- 1. Estimate initial orientation from current midstance ----
        ms_left = max(0, start_idx - w)
        ms_right = min(len(accel_data), start_idx + w + 1)
        acc0 = np.mean(accel_data[ms_left:ms_right], axis=0)

        initial_orientation = estimate_initial_orientation_from_gravity(acc0)

        # ---- 2. Extract stride segment ----
        gyro_stride = gyro_data[start_idx:end_idx + 1]
        accel_stride = accel_data[start_idx:end_idx + 1]

        # Optional but recommended: remove gyro bias using a small window around midstance
        gyro_bias_left = max(0, start_idx - w)
        gyro_bias_right = min(len(gyro_data), start_idx + w + 1)
        gyro_bias = np.mean(gyro_data[gyro_bias_left:gyro_bias_right], axis=0)
        gyro_stride_corrected = gyro_stride - gyro_bias

        # ---- 3. Integrate orientation only within this stride ----
        orientations_stride = slc.integrate_orientation(
            gyro_stride_corrected,
            initial_orientation,
            sample_frequency
        )

        # ---- 4. Remove gravity for this stride only ----
        gravity_removed_stride = slc.remove_gravity(accel_stride, orientations_stride)

        # ---- 5. Put back into full array ----
        gravity_removed[start_idx:end_idx + 1] = gravity_removed_stride

    # Dedrift and calculate stride metrics
    position = slc.dedrifted_integration(
        imu_data,
        gravity_removed,
        valid_strides,
        raw_peaks,
        sample_frequency
    )

    stride_lengths, stride_velocities, stride_timestamps = slc.calculate_stride_length_and_velocity(
        position,
        valid_strides,
        timestamps,
        sample_frequency
    )

    return stride_lengths, stride_velocities, stride_timestamps

def generate_stride_feature_algo_with_IC(imu_data, cutoff_frequency, sample_frequency):
    accel_data = imu_data[['ax', 'ay', 'az']].to_numpy()
    gyro_data = imu_data[['gx', 'gy', 'gz']].to_numpy()
    timestamps = imu_data['timestamp'].to_numpy()

    # Apply low-pass filter to gyroscope data
    cutoff_frequency = 1.5  # Cutoff frequency in Hz
    gyro_data_filtered = slc.lowpass_filter(gyro_data, cutoff_frequency, sample_frequency)
    # gyro_data_filtered = gyro_data

    initial_orientation = np.array([1, 0, 0, 0])

    valid_strides, raw_peaks = slc.detect_midstance_from_ic(gyro_data_filtered, accel_data, sample_frequency)
    orientations = slc.integrate_orientation(gyro_data_filtered, initial_orientation, sample_frequency)
    gravity_removed = slc.remove_gravity(accel_data, orientations)
    position = slc.dedrifted_integration(imu_data, gravity_removed, valid_strides, raw_peaks, sample_frequency)
    stride_lengths, stride_velocities, stride_timestamps = slc.calculate_stride_length_and_velocity(position,
                                                                                                valid_strides,
                                                                                                timestamps,
                                                                                                sample_frequency)

    # Return stride metrics and stride length variability
    return stride_lengths, stride_velocities, stride_timestamps

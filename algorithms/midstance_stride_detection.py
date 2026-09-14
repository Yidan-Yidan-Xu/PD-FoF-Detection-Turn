import numpy as np
from scipy.signal import find_peaks, butter, filtfilt
import pandas as pd
import os
from glob import glob
import matplotlib.pyplot as plt
from scipy.signal import detrend

# Constants
g = 9.81  # gravitational acceleration (m/s^2)

# Low-pass filter for gyroscope data
def lowpass_filter(data, cutoff, fs, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(N=order, Wn=normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data, axis=0)

# --------------------------------------------------
# Step 1A: Initial Ground Contact (IC) detection
# based on dorsoventral acceleration ay, following the paper logic
# --------------------------------------------------
def detect_initial_contacts(accel_data, sampling_rate,
                            impact_threshold=1000.0,
                            swing_integral_threshold=-3.0):
    """
    Detect initial ground contacts (IC) from dorsoventral acceleration.

    Parameters
    ----------
    accel_data : ndarray (n_samples, 3)
        Accelerometer data.
    sampling_rate : float
        Sampling rate in Hz.
    impact_threshold : float
        Threshold on H[n] = (ay[n]-ay[n-1])^2 for impact detection.
    swing_integral_threshold : float
        Threshold for confirming preceding swing phase.

    Returns
    -------
    ic_indices : ndarray
        Detected initial ground contact indices.
    H : ndarray
        Squared differentiated ay signal.
    """
    # Use ay as the dorsoventral acceleration channel
    ay = accel_data[:, 1]

    # Differentiate and square: H[n] = (ay[n] - ay[n-1])^2
    H = np.diff(ay, prepend=ay[0]) ** 2

    print('H:', H)
    print('H shape:', H.shape)
    print('H>threshold:', H[H > impact_threshold])

    print("H min/max:", np.min(H), np.max(H))
    print("H median/p90/p99:", np.median(H), np.percentile(H, 90), np.percentile(H, 99))
    print("H mean/std:", np.mean(H), np.std(H))

    # Detect impact peaks in H
    peak_candidates, _ = find_peaks(H, height=impact_threshold)
    print('peak_candidates:', peak_candidates)

    ic_indices = []

    for peak in peak_candidates:
        # Find the onset of the rise before the peak:
        # last index before peak where H falls below threshold
        onset = peak
        while onset > 0 and H[onset] > 0:
            onset -= 1

        n_ic = onset

        # Find preceding zero-crossing in ay (start of deceleration)
        n_zc = n_ic
        while n_zc > 0 and ay[n_zc] * ay[n_zc - 1] > 0:
            n_zc -= 1

        # Swing phase confirmation by backward integral
        swing_integral = np.sum(ay[n_zc:n_ic + 1]) / sampling_rate

        if swing_integral < swing_integral_threshold:
            ic_indices.append(n_ic)

    return np.array(ic_indices, dtype=int), H

# --------------------------------------------------
# Step 1B: Midstance detection from IC
# find minimum gyroscopic energy in 250 ms after IC
# --------------------------------------------------
def detect_midstance_from_ic(gyro_data, acc_data, sampling_rate):
    """
    Detect midstance using IC first, then searching gyro-energy minima
    within 250 ms after each IC.

    Returns
    -------
    valid_strides : list of (start, end)
    raw_peaks : ndarray
        Midstance candidates
    """

    init_stride_threshold = 10

    # -------- Step 1: detect IC from acceleration (pass full acc_data, shape n_samples x 3) --------
    ic_indices, _ = detect_initial_contacts(acc_data, sampling_rate,
                            impact_threshold=1000.0,
                            swing_integral_threshold=-3.0)


    # -------- Step 2: midstance = min gyro energy after IC --------

    gyro_energy = np.sum(gyro_data**2, axis=1)

    window_samples = int(0.25 * sampling_rate)

    raw_peaks = []

    for ic in ic_indices:

        start = ic
        end = min(ic + window_samples, len(gyro_energy))

        if end <= start:
            continue

        local_min = np.argmin(gyro_energy[start:end])
        ms = start + local_min

        # midstance must have small angular velocity
        if np.all(np.abs(gyro_data[ms]) < init_stride_threshold):
            raw_peaks.append(ms)

    raw_peaks = np.array(raw_peaks)


    # -------- Step 3: merge close peaks --------

    merged_peaks = []

    min_interval_samples = int(0.5 * sampling_rate)

    for p in raw_peaks:

        if not merged_peaks:
            merged_peaks.append(p)

        else:

            if p - merged_peaks[-1] < min_interval_samples:

                if gyro_energy[p] < gyro_energy[merged_peaks[-1]]:
                    merged_peaks[-1] = p

            else:
                merged_peaks.append(p)

    merged_peaks = np.array(merged_peaks)


    # -------- Step 4: remove static intervals --------

    valid_strides = []

    for i in range(len(merged_peaks) - 1):

        p1 = merged_peaks[i]
        p2 = merged_peaks[i+1]

        if np.all(np.abs(gyro_data[p1:p2]) < init_stride_threshold):
            continue

        valid_strides.append((p1, p2))

    return valid_strides, raw_peaks

# Step 1: Midstance Detection
def detect_midstance_original(gyro_data, sampling_rate):
    gyro_energy = np.sum(gyro_data**2, axis=1)
    peaks, _ = find_peaks(-gyro_energy, distance=int(0.25 * sampling_rate))
    return peaks, gyro_energy

def detect_midstance(gyro_data, sampling_rate): 
    """ 
    Detect midstance peaks with merging of close peaks and removal of static intervals. 
    
    Parameters 
    ---------- 
    gyro_data : ndarray (n_samples, 3) 
        Gyroscope data in deg/s. 
    sampling_rate : float 
        Sampling rate in Hz. 
        
    Returns 
    ------- 
    filtered_peaks : ndarray 
        Filtered midstance peak indices. 
    """ 
    
    # Gyroscopic energy = gx^2 + gy^2 + gz^2 
    gyro_energy = np.sum(gyro_data**2, axis=1) 

    # Initial peak detection (negative peak in energy → local minimum) 
    raw_peaks, _ = find_peaks(-gyro_energy, distance=int(0.25 * sampling_rate)) 

    merged_peaks = [] 
    min_interval_samples = int(0.5 * sampling_rate) # 0.5 s in samples 
    
    # Step 1: Merge peaks that are too close 
    for p in raw_peaks: 
        if not merged_peaks: 
            merged_peaks.append(p) 
        else: 
            if p - merged_peaks[-1] <= min_interval_samples: 
                # Keep the deeper minimum (lower energy) 
                if gyro_energy[p] < gyro_energy[merged_peaks[-1]]: 
                    merged_peaks[-1] = p 
            else: 
                merged_peaks.append(p) 
    
    merged_peaks = np.array(merged_peaks) 
    
    # Step 2: Remove static intervals 
    valid_strides = [] 
    for i in range(len(merged_peaks) - 1): 
        p1, p2 = merged_peaks[i], merged_peaks[i+1] 
        
        # Static detection: if all gx, gy, gz ≤ 10 deg/s between start and end → skip 
        if np.all(np.abs(gyro_data[p1:p2]) <= 10): 
            continue 

        valid_strides.append((p1, p2)) 
    
    return valid_strides, raw_peaks


# Step 2: Orientation Estimation using Quaternion Integration
# def integrate_orientation(gyro_data, initial_orientation, sampling_rate):
#     dt = 1 / sampling_rate
#     orientations = [initial_orientation]
#     for i in range(1, len(gyro_data)):
#         omega = gyro_data[i] * dt
#         delta_q = np.array([1, *omega])  # Quaternion representation
#         delta_q /= np.linalg.norm(delta_q)
#         q_t = orientations[-1]
#         new_orientation = quaternion_multiply(q_t, delta_q)
#         orientations.append(new_orientation)
#     return np.array(orientations)

def integrate_orientation(gyro_data, initial_orientation, sampling_rate):
    dt = 1.0 / sampling_rate
    orientations = [np.asarray(initial_orientation, dtype=float) / np.linalg.norm(initial_orientation)]

    for i in range(1, len(gyro_data)):
        gyro = np.asarray(gyro_data[i], dtype=float)

        # convert deg/s -> rad/s
        gyro = np.deg2rad(gyro)

        # small-angle quaternion update
        omega_dt = gyro * dt
        delta_q = np.array([
            1.0,
            0.5 * omega_dt[0],
            0.5 * omega_dt[1],
            0.5 * omega_dt[2]
        ])

        delta_q /= np.linalg.norm(delta_q)

        q_t = orientations[-1]
        new_orientation = quaternion_multiply(q_t, delta_q)
        new_orientation /= np.linalg.norm(new_orientation)

        orientations.append(new_orientation)

    return np.array(orientations)

# Quaternion multiplication
def quaternion_multiply(q, r):
    w1, x1, y1, z1 = q
    w2, x2, y2, z2 = r
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    ])

# Step 3: Gravity Removal
def remove_gravity(accel_data, orientations):
    gravity_removed = []
    for accel, orientation in zip(accel_data, orientations):
        accel_world = rotate_vector(accel, orientation)
        gravity_removed.append(accel_world - [0, 0, g])

    return np.array(gravity_removed)

# Rotate vector using quaternion
def rotate_vector(v, q):
    q = np.asarray(q, dtype=float)
    # normalize quaternion
    q = q / np.linalg.norm(q)
    q_conj = q * np.array([1, -1, -1, -1])  # Conjugate quaternion
    v_as_quat = np.array([0, v[0], v[1], v[2]])
    rotated = quaternion_multiply(quaternion_multiply(q, v_as_quat), q_conj)
    # rotated = quaternion_multiply(quaternion_multiply(q_conj, v_as_quat),q) # reverse
    return rotated[1:]

# Step 4: Dedrifted Integration
def dedrifted_integration(imu_data, accel_data, stride_pairs, midstance_indices, sampling_rate):
    dt = 1 / sampling_rate
    velocity = np.cumsum(accel_data, axis=0) * dt
    origin_vel = velocity.copy()
    # plt.figure(figsize=(15, 6))
    # plt.plot(imu_data["timestamp"], origin_vel[:, 0], label='Original Velocity ax', alpha=0.5,
    #          color='#ADD8E6')  # light blue
    # plt.plot(imu_data["timestamp"], origin_vel[:, 1], label='Original Velocity ay', alpha=0.5,
    #          color='yellow')
    # plt.plot(imu_data["timestamp"], origin_vel[:, 2], label='Original Velocity az', alpha=0.5,
    #          color='#E6E6FA')  # lavender (light purple)
    for i in range(len(midstance_indices) - 1):
        start, end = midstance_indices[i], midstance_indices[i + 1]
        v_start, v_end = origin_vel[start], origin_vel[end]
        # print('v_start before', v_start, "v_end before", v_end)
        drift = np.linspace(v_start, v_end, end - start + 1)
        if velocity[start].all() == 0:
            velocity[start + 1:end + 1] -= drift[1:]
        else:
            velocity[start:end + 1] -= drift
        # print('v_start after', velocity[start], "v_end after", velocity[end])

    # for start, end in stride_pairs:
    #     v_start, v_end = velocity[start], velocity[end]
    #     print('v_start before',v_start,"v_end before",v_end)
    #     drift = np.linspace(v_start, v_end, end - start+1)
    #     velocity[start:min(end+1, len(velocity))] -= drift
    #     print('drift', drift)
    #     print('v_start after', velocity[start], "v_end after", velocity[end])

    # plt.plot( imu_data["timestamp"], velocity[:,0], label='Velocity ax', alpha=0.5, color='blue')
    # plt.plot(imu_data["timestamp"], velocity[:, 1], label='Velocity ay', alpha=0.5, color='orange')
    # plt.plot(imu_data["timestamp"], velocity[:, 2], label='Velocity az', alpha=0.5, color='purple')
    # for idx, (start, end) in enumerate(stride_pairs):
    #     plt.scatter(
    #         imu_data.loc[start, 'timestamp'],
    #         velocity[:,0][start],
    #         color='green', s=10, zorder=5, label='Stride Start' if idx == 0 else ""
    #     )
    #
    # plt.xlabel('Time (Sec)')
    # plt.ylabel('Gyr Energy')
    # plt.title(f'{title_prefix} - Gyroscope Energy')
    # plt.legend(loc='best')
    # plt.grid(True)
    # plt.tight_layout()
    # plt.show()
    position = np.cumsum(velocity, axis=0) * dt
    return position

# Step 5: Stride Length and Velocity Calculation
def calculate_stride_length_and_velocity(position, stride_pairs, timestamps, sampling_rate):
    stride_lengths = []
    stride_velocities = []
    stride_timestamps = []
    dt = 1 / sampling_rate
    for start, end in stride_pairs:
        stride_length = np.linalg.norm(position[end] - position[start])
        stride_time = (end - start) * dt
        stride_lengths.append(stride_length)
        stride_velocities.append(stride_length / stride_time)
        stride_timestamps.append((timestamps[start], timestamps[end]))
    # stride_lengths = stride_lengths[1:-1]
    # stride_velocities = stride_velocities[1:-1]
    # stride_timestamps = stride_timestamps[1:-1]
    return stride_lengths, stride_velocities, stride_timestamps


def generate_stride_feature_original(imu_data, cutoff_frequency, sample_frequency):
    accel_data = imu_data[["ax", "ay", "az"]].to_numpy()
    gyro_data = imu_data[["gx", "gy", "gz"]].to_numpy()
    timestamps = imu_data["timestamp"].to_numpy()

    cutoff_frequency = 1.5
    gyro_data_filtered = lowpass_filter(gyro_data, cutoff_frequency, sample_frequency)

    initial_orientation = np.array([1, 0, 0, 0])
    valid_strides, raw_peaks = detect_midstance(gyro_data_filtered, sample_frequency)
    orientations = integrate_orientation(gyro_data_filtered, initial_orientation, sample_frequency)
    gravity_removed = remove_gravity(accel_data, orientations)
    position = dedrifted_integration(imu_data, gravity_removed, valid_strides, raw_peaks, sample_frequency)
    return calculate_stride_length_and_velocity(
        position, valid_strides, timestamps, sample_frequency
    )


def generate_stride_feature(imu_data, cutoff_frequency, sample_frequency):
    accel_data = imu_data[["ax", "ay", "az"]].to_numpy()
    gyro_data = imu_data[["gx", "gy", "gz"]].to_numpy()
    timestamps = imu_data["timestamp"].to_numpy()

    cutoff_frequency = 1.5
    gyro_data_filtered = lowpass_filter(gyro_data, cutoff_frequency, sample_frequency)

    valid_strides, raw_peaks = detect_midstance(gyro_data_filtered, sample_frequency)

    def estimate_initial_orientation_from_gravity(acc_mean):
        v1 = acc_mean / np.linalg.norm(acc_mean)
        v2 = np.array([0.0, 0.0, 1.0])
        cross = np.cross(v1, v2)
        dot = np.dot(v1, v2)
        if np.isclose(dot, -1.0):
            return np.array([0.0, 1.0, 0.0, 0.0])
        q = np.array([1.0 + dot, cross[0], cross[1], cross[2]])
        return q / np.linalg.norm(q)

    gravity_removed = np.zeros_like(accel_data, dtype=float)
    w = int(0.05 * sample_frequency)

    for start_idx, end_idx in valid_strides:
        ms_left = max(0, start_idx - w)
        ms_right = min(len(accel_data), start_idx + w + 1)
        acc0 = np.mean(accel_data[ms_left:ms_right], axis=0)
        initial_orientation = estimate_initial_orientation_from_gravity(acc0)

        gyro_stride = gyro_data[start_idx : end_idx + 1]
        accel_stride = accel_data[start_idx : end_idx + 1]
        gyro_bias_left = max(0, start_idx - w)
        gyro_bias_right = min(len(gyro_data), start_idx + w + 1)
        gyro_bias = np.mean(gyro_data[gyro_bias_left:gyro_bias_right], axis=0)
        gyro_stride_corrected = gyro_stride - gyro_bias

        orientations_stride = integrate_orientation(
            gyro_stride_corrected, initial_orientation, sample_frequency
        )
        gravity_removed[start_idx : end_idx + 1] = remove_gravity(
            accel_stride, orientations_stride
        )

    position = dedrifted_integration(
        imu_data, gravity_removed, valid_strides, raw_peaks, sample_frequency
    )
    return calculate_stride_length_and_velocity(
        position, valid_strides, timestamps, sample_frequency
    )


def generate_stride_feature_algo_with_IC(imu_data, cutoff_frequency, sample_frequency):
    accel_data = imu_data[["ax", "ay", "az"]].to_numpy()
    gyro_data = imu_data[["gx", "gy", "gz"]].to_numpy()
    timestamps = imu_data["timestamp"].to_numpy()

    cutoff_frequency = 1.5
    gyro_data_filtered = lowpass_filter(gyro_data, cutoff_frequency, sample_frequency)

    initial_orientation = np.array([1, 0, 0, 0])
    valid_strides, raw_peaks = detect_midstance_from_ic(
        gyro_data_filtered, accel_data, sample_frequency
    )
    orientations = integrate_orientation(gyro_data_filtered, initial_orientation, sample_frequency)
    gravity_removed = remove_gravity(accel_data, orientations)
    position = dedrifted_integration(imu_data, gravity_removed, valid_strides, raw_peaks, sample_frequency)
    return calculate_stride_length_and_velocity(
        position, valid_strides, timestamps, sample_frequency
    )


if __name__ == "__main__":
    # Example Usage
    # Assuming accel_data and gyro_data are Nx3 arrays of accelerometer and gyroscope measurements

    # Set the sample frequency (Hz) of recording IMU data from dataset
    sample_frequency = 128
    raw_list = ['Time [s]','ACC ML [g]','ACC AP [g]','ACC SI [g]','GYR ML [deg/s]','GYR AP [deg/s]','GYR SI [deg/s]'] # Freezing event [flag]
    rename_list = ['timestamp','ax','ay','az','gx','gy','gz']
    label_list = ['HADS','HADS-A','HADS-D','FES-I']

    # Set the directory path
    dataset_dir = '../datasets/Public_FoG_dataset'
    imu_dir = os.path.join(dataset_dir, 'IMU')
    meta_data_path = os.path.join(dataset_dir, 'PDFEinfo.csv')
    # Read the file of meta data
    meta_data = pd.read_csv(meta_data_path)

    # Iterate over each participant's CSV files
    for id_name in meta_data['ID'].unique():
        id = id_name[-2:]
        parti_files = glob(os.path.join(imu_dir, f'SUB{id}_[0-9]*.txt'))

        for file in parti_files:
            # Read each session's CSV file
            print('file:',file)
            session_data = pd.read_csv(file, delimiter='\t')

            # Extract session number from the file name
            session_number = int(file.split('/')[-1].split('_')[1].split('.')[0])

            # Extract ACC and Gyr data windows
            imu_data = session_data[raw_list]
            imu_data.columns = rename_list

            # Calculate the time intervals (assuming time is in seconds)
            imu_data['dt'] = imu_data['timestamp'].diff().fillna(0)

            # Integrate the z-axis angular velocity to compute the yaw angle
            imu_data['yaw_angle'] = np.cumsum(imu_data['gz'] * imu_data['dt'])

            accel_data = imu_data[['ax', 'ay', 'az']].to_numpy()
            gyro_data = imu_data[['gx', 'gy', 'gz']].to_numpy()
            timestamps = imu_data['timestamp'].to_numpy()

            # Apply low-pass filter to gyroscope data
            cutoff_frequency = 1.5  # Cutoff frequency in Hz
            gyro_data_filtered = lowpass_filter(gyro_data, cutoff_frequency, sample_frequency)

            initial_orientation = np.array([1, 0, 0, 0])

            midstance_indices = detect_midstance(gyro_data_filtered, sample_frequency)
            orientations = integrate_orientation(gyro_data_filtered, initial_orientation, sample_frequency)
            gravity_removed = remove_gravity(accel_data, orientations)
            position = dedrifted_integration(gravity_removed, midstance_indices, sample_frequency)
            stride_lengths, stride_velocities, stride_timestamps = calculate_stride_length_and_velocity(position,
                                                                                                            midstance_indices,
                                                                                                            timestamps,
                                                                                                            sample_frequency)
            print("Step Count:", len(stride_lengths), len(stride_velocities))
            print("Stride Lengths:", stride_lengths)
            print("Stride Velocities:", stride_velocities)
            print("Stride Timestamps:", stride_timestamps)

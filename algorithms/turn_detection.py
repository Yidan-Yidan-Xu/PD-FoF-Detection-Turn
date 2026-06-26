import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter, detrend

class turn_detection_algorithms():

    def butterworth_filter(data, fs, cf):

        def moving_average(x, window_size):
            return np.convolve(x, np.ones(window_size) / window_size, mode='valid')

        t = data['timestamp']
        x = data['gz']
        # Design a low-pass Butterworth filter
        order = 4  # Filter order
        cutoff = cf  # Cutoff frequency (Hz)
        nyquist = 0.5 * fs  # Nyquist frequency
        normalized_cutoff = cutoff / nyquist  # Normalized cutoff frequency

        # Create Butterworth filter
        b, a = butter(order, normalized_cutoff, btype='low')

        # Apply zero-phase filtering using filtfilt
        y = filtfilt(b, a, x)

        data['gz_filtered'] = y

        # Plot the original and filtered signals
        plt.figure(figsize=(10, 6))
        plt.plot(t, x, label='Original Signal', alpha=0.7)
        # plt.plot(t, kalman_filtered_yaw, label='Kalman Filtered Yaw Angle', linewidth=2)

        plt.plot(t, y, label='Filtered Signal', linewidth=2)
        # plt.plot(t[:len(y_ma)], y_ma, label='Moving Average Smoothed Signal', linewidth=2)
        # plt.title('Zero-Phase Low-Pass Filtering using filtfilt')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Degree/sec')
        plt.legend()
        plt.grid()
        # plt.show()

    def sav_filter(data, window_length):

        t = data['timestamp']
        x = data['yaw_angle']

        y_smooth = savgol_filter(x, window_length, 2, mode="nearest")

        data['yaw_angle_smoothed'] = y_smooth

        # Plot the original and filtered signals
        plt.figure(figsize=(10, 6))
        plt.plot(t, x, label='Original Signal', alpha=0.7)
        plt.plot(t, y_smooth, label='Savitzky-Golay Filter Smoothed Signal', linewidth=2)
        # plt.title('Zero-Phase Low-Pass Filtering using filtfilt')
        plt.xlabel('Time (seconds)')
        plt.ylabel('Degree/sec')
        plt.legend()
        plt.grid()
        # plt.show()

    @staticmethod
    def detect_turns(imu_data, col_name, sample_frequency, angle_threshold=30, time_threshold=3):
        turns = []
        angles = []
        start_peak = 0
        end_peak = 0
        max_peak = 0  # index
        min_peak = 0

        for i in range(1, len(imu_data[col_name])):
            # Calculate angle change
            angle_change = imu_data[col_name][i] - imu_data[col_name][i - 1]

            if i > 1:
                last_angle_change = imu_data[col_name][i - 1] - imu_data[col_name][i - 2]
            else:
                last_angle_change = 0

            # Detect change in direction
            if last_angle_change > 0 and angle_change < 0:
                if imu_data[col_name][max_peak] < imu_data[col_name][i - 1]:
                    # print('max_peak changed:', max_peak, '-->', i - 1)
                    max_peak = i - 1
            elif last_angle_change < 0 and angle_change > 0:
                if imu_data[col_name][min_peak] > imu_data[col_name][i - 1]:
                    # print(imu_data['yaw_angle'][min_peak], '>', imu_data['yaw_angle'][i - 1])
                    # print('min_peak changed:', min_peak, '-->', i - 1)
                    min_peak = i - 1

            if angle_change > 0:
                direction_flag = True
                end_peak = min_peak
            else:
                direction_flag = False
                end_peak = max_peak

            cumulative_angle = imu_data[col_name][i] - imu_data[col_name][end_peak]
            # print("i,start_peak,end_peak",i//sample_frequency,start_peak//sample_frequency,end_peak//sample_frequency)
            # print("min_peak,max_peak", min_peak//sample_frequency, max_peak//sample_frequency)
            # print("angle_change,last_angle_change,cumulative_angle,add_flag",angle_change,last_angle_change,cumulative_angle,add_flag)

            # Detect the start of a turn
            if abs(cumulative_angle) >= angle_threshold:
                if (end_peak > start_peak) and (
                        abs(imu_data[col_name][start_peak] - imu_data[col_name][end_peak]) >= angle_threshold):
                    turns.append([imu_data['timestamp'][start_peak], imu_data['timestamp'][end_peak]])
                    angles.append(abs(imu_data[col_name][end_peak] - imu_data[col_name][start_peak]))
                    if direction_flag:
                        max_peak = min_peak
                    else:
                        min_peak = max_peak
                    start_peak = end_peak
                    # add_flag = True

            # Detect the end of a turn
            if i == len(imu_data[col_name]) - 1:
                print("i,start_peak,end_peak", i // sample_frequency, start_peak // sample_frequency,
                      end_peak // sample_frequency)
                if imu_data[col_name][max_peak] <= imu_data[col_name][i]:
                    max_peak = i
                elif imu_data[col_name][min_peak] >= imu_data[col_name][i]:
                    min_peak = i
                if start_peak == end_peak:
                    if (imu_data[col_name][start_peak] == imu_data[col_name][max_peak]) and (
                            abs(imu_data[col_name][start_peak] - imu_data[col_name][min_peak]) > abs(
                            imu_data[col_name][start_peak] - imu_data[col_name][i])):
                        end_peak = min_peak
                    elif (imu_data[col_name][start_peak] == imu_data[col_name][min_peak]) and (
                            abs(imu_data[col_name][start_peak] - imu_data[col_name][max_peak]) > abs(
                            imu_data[col_name][start_peak] - imu_data[col_name][i])):
                        end_peak = max_peak
                    else:
                        end_peak = i
                elif abs(imu_data[col_name][start_peak] - imu_data[col_name][end_peak]) < abs(
                        imu_data[col_name][start_peak] - imu_data[col_name][i]):
                    end_peak = i
                if abs(imu_data[col_name][start_peak] - imu_data[col_name][end_peak]) >= angle_threshold:
                    turns.append([imu_data['timestamp'][start_peak], imu_data['timestamp'][end_peak]])
                    angles.append(abs(imu_data[col_name][end_peak] - imu_data[col_name][start_peak]))

        return turns, angles

    @staticmethod
    def detect_turns_generalized(imu_data, col_name, sample_frequency, angle_threshold=30, time_interval=3,
                                 turn_threshold=15, duration_threshold=2):
        turns = []
        angles = []
        start_peak = 0
        end_peak = 0
        max_peak = 0
        min_peak = 0
        in_turn = False  # To track whether we are currently in a turn

        for i in range(1, len(imu_data[col_name])):
            # Calculate angle change
            angle_change = imu_data[col_name][i] - imu_data[col_name][i - 1]

            if i > 1:
                last_angle_change = imu_data[col_name][i - 1] - imu_data[col_name][i - 2]
            else:
                last_angle_change = 0

            # Detect change in direction
            if last_angle_change > 0 and angle_change < 0:
                if imu_data[col_name][max_peak] < imu_data[col_name][i - 1]:
                    max_peak = i - 1
            elif last_angle_change < 0 and angle_change > 0:
                if imu_data[col_name][min_peak] > imu_data[col_name][i - 1]:
                    min_peak = i - 1

            if angle_change > 0:
                direction_flag = True
                end_peak = min_peak
            else:
                direction_flag = False
                end_peak = max_peak

            # Time interval-based detection of turn end based on small changes
            if i <= len(imu_data[col_name]) - time_interval * sample_frequency:
                interval_data = imu_data[col_name][i:i + time_interval * sample_frequency]
                interval_change = max(interval_data) - min(interval_data)

                # Check if the change within the interval is less than turn_threshold (end of turn)
                if interval_change < turn_threshold:
                    if in_turn:
                        end_peak = i
                        # Check duration before adding the turn
                        duration = (end_peak - start_peak) / sample_frequency
                        if end_peak > start_peak and duration >= duration_threshold and abs(
                                imu_data[col_name][start_peak] - imu_data[col_name][end_peak]) >= angle_threshold:
                            turns.append([imu_data['timestamp'][start_peak], imu_data['timestamp'][end_peak]])
                            angles.append(abs(imu_data[col_name][end_peak] - imu_data[col_name][start_peak]))
                        in_turn = False
                        start_peak = end_peak
                        min_peak = i
                        max_peak = i
                # If the interval change exceeds the threshold, start the turn
                elif not in_turn:
                    in_turn = True
                    start_peak = i

            cumulative_angle = imu_data[col_name][i] - imu_data[col_name][end_peak]

            # Detect the start of a turn
            if abs(cumulative_angle) >= angle_threshold:
                # Check duration before adding the turn
                duration = (end_peak - start_peak) / sample_frequency
                if end_peak > start_peak and duration >= duration_threshold and abs(
                        imu_data[col_name][start_peak] - imu_data[col_name][end_peak]) >= angle_threshold:
                    turns.append([imu_data['timestamp'][start_peak], imu_data['timestamp'][end_peak]])
                    angles.append(abs(imu_data[col_name][end_peak] - imu_data[col_name][start_peak]))
                if direction_flag:
                    max_peak = min_peak
                else:
                    min_peak = max_peak
                start_peak = end_peak

            # Detect the end of a turn
            if i == len(imu_data[col_name]) - 1:
                if imu_data[col_name][max_peak] <= imu_data[col_name][i]:
                    max_peak = i
                elif imu_data[col_name][min_peak] >= imu_data[col_name][i]:
                    min_peak = i
                if start_peak == end_peak:
                    if (imu_data[col_name][start_peak] == imu_data[col_name][max_peak]) and (
                            abs(imu_data[col_name][start_peak] - imu_data[col_name][min_peak]) > abs(
                        imu_data[col_name][start_peak] - imu_data[col_name][i])):
                        end_peak = min_peak
                    elif (imu_data[col_name][start_peak] == imu_data[col_name][min_peak]) and (
                            abs(imu_data[col_name][start_peak] - imu_data[col_name][max_peak]) > abs(
                        imu_data[col_name][start_peak] - imu_data[col_name][i])):
                        end_peak = max_peak
                    else:
                        end_peak = i
                elif abs(imu_data[col_name][start_peak] - imu_data[col_name][end_peak]) < abs(
                        imu_data[col_name][start_peak] - imu_data[col_name][i]):
                    end_peak = i
                if abs(imu_data[col_name][start_peak] - imu_data[col_name][end_peak]) >= angle_threshold:
                    # Check duration before adding the turn
                    duration = (end_peak - start_peak) / sample_frequency
                    if duration >= duration_threshold:
                        turns.append([imu_data['timestamp'][start_peak], imu_data['timestamp'][end_peak]])
                        angles.append(abs(imu_data[col_name][end_peak] - imu_data[col_name][start_peak]))

        return turns, angles

    @staticmethod
    # angular velocity >= 5% of maximum
    def detect_turns_generalized_v2(imu_data, col_name, sample_frequency, angle_threshold=30, time_threshold=1,
                                    duration_threshold=2):
        turns = []
        angles = []
        turn_start = 0
        turn_end = 0
        max_peak = 0
        min_peak = 0
        in_turn = False  # To track whether we are currently in a turn
        accumulated_angle = 0
        previous_yaw = imu_data[col_name][0]  # Track previous yaw angle to compute changes
        previous_yaw_rate = imu_data['gz'][0]  # Track previous angular velocity (gz)
        turn_direction = None  # Track the direction of the turn: 'left' or 'right'

        # Calculate angle_velocity_threshold as 5% of the maximum gyr z value
        max_gz = np.max(np.abs(imu_data['gz']))
        angle_velocity_threshold = max_gz * 0.05

        # Initialize a counter to track how long the angular velocity has been below the threshold
        below_threshold_time = 0

        for i in range(1, len(imu_data[col_name])):

            # Calculate angle change
            angle_change = imu_data[col_name][i] - imu_data[col_name][i - 1]

            if i > 1:
                last_angle_change = imu_data[col_name][i - 1] - imu_data[col_name][i - 2]
            else:
                last_angle_change = 0

            # Detect change in direction
            if last_angle_change > 0 and angle_change < 0:
                if imu_data[col_name][max_peak] < imu_data[col_name][i - 1]:
                    max_peak = i - 1
            elif last_angle_change < 0 and angle_change > 0:
                if imu_data[col_name][min_peak] > imu_data[col_name][i - 1]:
                    min_peak = i - 1
            if angle_change > 0:
                direction_flag = True
                turn_end = min_peak
            else:
                direction_flag = False
                turn_end = max_peak

            # Get current angular velocity (Z-axis)
            current_yaw_rate = imu_data['gz'][i]

            # Calculate the change in yaw angle between current and previous point
            delta_yaw = imu_data[col_name][i] - previous_yaw
            previous_yaw = imu_data[col_name][i]

            # Accumulate the yaw angle to calculate the total rotation during a turn
            accumulated_angle += delta_yaw

            # Check if the current yaw rate is above or below the threshold
            if abs(current_yaw_rate) >= angle_velocity_threshold:
                below_threshold_time = 0  # Reset the below threshold timer

                # If we're not already in a turn, start a new turn
                if not in_turn:
                    in_turn = True
                    turn_start = i
                    if turn_end < turn_start:
                        turn_end = turn_start
                    # print("start a turn: turn_start", turn_start / sample_frequency, "turn_end",
                    #       turn_end / sample_frequency, abs(current_yaw_rate), "angle_velocity_threshold",
                    #       angle_velocity_threshold, "i", i / sample_frequency)
            else:
                # If below the threshold, increase the below_threshold_time by the sample time (assume time is in ms)
                below_threshold_time += (imu_data['timestamp'][i] - imu_data['timestamp'][i - 1])
                # print("below_threshold_time",below_threshold_time,i/sample_frequency)
                # If we've been below the threshold for more than 50 ms and we are in a turn, end the turn
                if below_threshold_time >= time_threshold and in_turn:
                    turn_end = i - below_threshold_time * sample_frequency
                    print("end a turn: turn_start", turn_start / sample_frequency, "turn_end", turn_end / sample_frequency,
                          abs(
                              imu_data[col_name][turn_start] - imu_data[col_name][turn_end]), abs(current_yaw_rate),
                          "angle_velocity_threshold", angle_velocity_threshold)
                    # Check duration before adding the turn
                    duration = (turn_end - turn_start) / sample_frequency
                    if turn_end > turn_start and duration >= duration_threshold and abs(
                            imu_data[col_name][turn_start] - imu_data[col_name][turn_end]) >= angle_threshold:
                        print('record', turn_start / sample_frequency, "turn_end",
                              turn_end / sample_frequency)
                        turns.append([imu_data['timestamp'][turn_start], imu_data['timestamp'][turn_end]])
                        angles.append(abs(imu_data[col_name][turn_end] - imu_data[col_name][turn_start]))
                    in_turn = False
                    print("change: turn_start", turn_start / sample_frequency, "turn_end", turn_end / sample_frequency)
                    turn_start = turn_end
                    min_peak = i
                    max_peak = i

            cumulative_angle = imu_data[col_name][i] - imu_data[col_name][turn_end]

            # Detect the start of a turn
            if in_turn and abs(cumulative_angle) >= angle_threshold:
                # Check duration before adding the turn
                duration = (turn_end - turn_start) / sample_frequency
                # if i > 100*sample_frequency and i < 110*sample_frequency:
                #     print("i",i/sample_frequency,"turn_start", turn_start / sample_frequency, "turn_end",
                #           turn_end / sample_frequency,"cumulative_angle",cumulative_angle,"duration",duration)
                #     print("min_peak",min_peak/sample_frequency,"max_peak",max_peak/sample_frequency,"direction_flag",direction_flag)
                if turn_end > turn_start and duration >= duration_threshold and abs(
                        imu_data[col_name][turn_start] - imu_data[col_name][turn_end]) >= angle_threshold:
                    turns.append([imu_data['timestamp'][turn_start], imu_data['timestamp'][turn_end]])
                    angles.append(abs(imu_data[col_name][turn_end] - imu_data[col_name][turn_start]))
                    print("record a turn: turn_start", turn_start / sample_frequency, "turn_end",
                          turn_end / sample_frequency, "i", i / sample_frequency)
                if direction_flag:
                    if max_peak < min_peak:
                        max_peak = min_peak
                else:
                    if min_peak < max_peak:
                        min_peak = max_peak
                        # if i > 51 * sample_frequency and i < 60 * sample_frequency:
                        #     print("** i",i/sample_frequency,"min = max",min_peak/sample_frequency,max_peak/sample_frequency)
                # if turn_end > 100 * sample_frequency and turn_end < 105 * sample_frequency:
                #     print("** change: turn_start", turn_start / sample_frequency, "turn_end", turn_end / sample_frequency,"i",i/sample_frequency)
                if turn_start < turn_end:
                    turn_start = turn_end

            # Detect the end of a turn
            if i == len(imu_data[col_name]) - 1:
                if imu_data[col_name][max_peak] <= imu_data[col_name][i]:
                    max_peak = i
                elif imu_data[col_name][min_peak] >= imu_data[col_name][i]:
                    min_peak = i
                if turn_start == turn_end:
                    if (imu_data[col_name][turn_start] == imu_data[col_name][max_peak]) and (
                            abs(imu_data[col_name][turn_start] - imu_data[col_name][min_peak]) > abs(
                        imu_data[col_name][turn_start] - imu_data[col_name][i])):
                        turn_end = min_peak
                    elif (imu_data[col_name][turn_start] == imu_data[col_name][min_peak]) and (
                            abs(imu_data[col_name][turn_start] - imu_data[col_name][max_peak]) > abs(
                        imu_data[col_name][turn_start] - imu_data[col_name][i])):
                        turn_end = max_peak
                    else:
                        turn_end = i
                elif abs(imu_data[col_name][turn_start] - imu_data[col_name][turn_end]) < abs(
                        imu_data[col_name][turn_start] - imu_data[col_name][i]):
                    turn_end = i
                if abs(imu_data[col_name][turn_start] - imu_data[col_name][turn_end]) >= angle_threshold:
                    # Check duration before adding the turn
                    duration = (turn_end - turn_start) / sample_frequency
                    if duration >= duration_threshold:
                        turns.append([imu_data['timestamp'][turn_start], imu_data['timestamp'][turn_end]])
                        angles.append(abs(imu_data[col_name][turn_end] - imu_data[col_name][turn_start]))

        return turns, angles

    @staticmethod
    def detect_turns_benchmark(imu_data, sample_frequency):  # original version of benchmark
        # Initialize results
        turns = []
        angles = []

        # Step 2: Extract the vertical component (already represented by gz)
        omega_iz = imu_data['gz'].values

        # Step 3: Apply a low pass filter to omega_iz with cutoff frequency of 1.5 Hz
        fc = 1.5  # cutoff frequency in Hz
        nyquist = 0.5 * sample_frequency  # Nyquist frequency
        normal_cutoff = fc / nyquist

        # Design and apply a Butterworth low-pass filter
        b, a = butter(N=4, Wn=normal_cutoff, btype='low', analog=False)
        omega_iz_filtered = filtfilt(b, a, omega_iz)

        # Step 4: Identify maxima where absolute value |omega_iz| >= 15°/s
        threshold = 15  # in degrees per second
        maxima_indices = (np.abs(omega_iz_filtered) >= threshold) & \
                         (np.r_[True, np.abs(omega_iz_filtered[1:]) > np.abs(omega_iz_filtered[:-1])] & \
                          np.r_[np.abs(omega_iz_filtered[:-1]) > np.abs(omega_iz_filtered[1:]), True])

        maxima_indices = np.where(maxima_indices)[0]

        # Step 5: Process each maximum to detect turns
        for max_idx in maxima_indices:
            # Step 6: Find 5°/s crossings before and after each maximum
            lower_threshold = 5  # in degrees per second

            # Find the initial crossing
            initial_idx = max_idx
            while initial_idx > 0 and np.abs(omega_iz_filtered[initial_idx]) > lower_threshold:
                initial_idx -= 1

            # Find the final crossing
            final_idx = max_idx
            while final_idx < len(omega_iz_filtered) - 1 and np.abs(omega_iz_filtered[final_idx]) > lower_threshold:
                final_idx += 1

            # Step 7: Calculate turn duration
            turn_duration = imu_data['timestamp'].iloc[final_idx] - imu_data['timestamp'].iloc[initial_idx]

            # Store the start and end timestamps
            if len(turns) == 0 or (len(turns) > 0 and imu_data['timestamp'].iloc[initial_idx] >= turns[-1][1]):
                turns.append([imu_data['timestamp'].iloc[initial_idx], imu_data['timestamp'].iloc[final_idx]])
                # print('****',max_idx/sample_frequency,[imu_data['timestamp'].iloc[initial_idx], imu_data['timestamp'].iloc[final_idx]])

                # Calculate and store the angle of the turn
                turn_angle = np.sum(omega_iz_filtered[initial_idx:final_idx]) / sample_frequency

                angles.append(turn_angle)

        # print('turns', turns)
        # print('turn_angle', angles)

        # Step 9: Combine turns if needed based on intra-turn duration and direction
        combined_turns = []
        combined_angles = []

        for i in range(len(turns)):
            if i > 0:
                # Step 10: Check if the duration between turns is less than [intra_turn_threshold]
                intra_turn_duration = turns[i][0] - turns[i - 1][1]

                # Check if the direction is the same by comparing the sign of the angles
                if (intra_turn_duration < 0.05) and (
                        (np.sign(angles[i]) == np.sign(combined_angles[-1]))):
                    # Step 11: Combine with the previous turn
                    combined_turns[-1][1] = turns[i][1]  # Update end timestamp of the previous turn
                    initial_idx = imu_data[imu_data['timestamp'] == combined_turns[-1][0]].index[0]
                    final_idx = imu_data[imu_data['timestamp'] == combined_turns[-1][1]].index[0]
                    combined_angles[-1] = np.sum(
                        omega_iz_filtered[initial_idx:final_idx]) / sample_frequency  # Add angles together
                else:
                    # Append turn if it cannot be combined
                    combined_turns.append(turns[i])
                    combined_angles.append(angles[i])
            else:
                # Append the first turn as a starting point
                combined_turns.append(turns[i])
                combined_angles.append(angles[i])
        # print(len(combined_turns))
        # print('combined_turns',combined_turns)

        return combined_turns, combined_angles, omega_iz_filtered

    @staticmethod
    def detect_turns_benchmark_adjusted_v1(imu_data, sample_frequency, intra_turn_threshold): # adjusted
        # Initialize results
        turns = []
        angles = []

        # Step 2: Extract the vertical component (already represented by gz)
        omega_iz = imu_data['gz'].values

        # Step 3: Apply a low pass filter to omega_iz with cutoff frequency of 1.5 Hz
        fc = 1.5  # cutoff frequency in Hz
        nyquist = 0.5 * sample_frequency  # Nyquist frequency
        normal_cutoff = fc / nyquist

        # Design and apply a Butterworth low-pass filter
        b, a = butter(N=4, Wn=normal_cutoff, btype='low', analog=False)
        omega_iz_filtered = filtfilt(b, a, omega_iz)

        # Step 4: Identify maxima where absolute value |omega_iz| >= 15°/s
        threshold = 15  # in degrees per second
        maxima_indices = (np.abs(omega_iz_filtered) >= threshold) & \
                         (np.r_[True, np.abs(omega_iz_filtered[1:]) > np.abs(omega_iz_filtered[:-1])] & \
                          np.r_[np.abs(omega_iz_filtered[:-1]) > np.abs(omega_iz_filtered[1:]), True])

        maxima_indices = np.where(maxima_indices)[0]

        # Step 5: Process each maximum to detect turns
        for max_idx in maxima_indices:
            # Step 6: Find 5°/s crossings before and after each maximum
            lower_threshold = 5  # in degrees per second

            # Find the initial crossing
            initial_idx = max_idx
            while initial_idx > 0 and np.abs(omega_iz_filtered[initial_idx]) > lower_threshold:
                initial_idx -= 1

            # Find the final crossing
            final_idx = max_idx
            while final_idx < len(omega_iz_filtered) - 1 and np.abs(omega_iz_filtered[final_idx]) > lower_threshold:
                final_idx += 1

            # Step 7: Calculate turn duration
            turn_duration = imu_data['timestamp'].iloc[final_idx] - imu_data['timestamp'].iloc[initial_idx]

            # Store the start and end timestamps
            if len(turns) == 0 or (len(turns) > 0 and imu_data['timestamp'].iloc[initial_idx] >= turns[-1][1]):
                turns.append([imu_data['timestamp'].iloc[initial_idx], imu_data['timestamp'].iloc[final_idx]])
                # print('****',max_idx/sample_frequency,[imu_data['timestamp'].iloc[initial_idx], imu_data['timestamp'].iloc[final_idx]])

                # Calculate and store the angle of the turn
                turn_angle = np.sum(omega_iz_filtered[initial_idx:final_idx]) / sample_frequency

                angles.append(turn_angle)

        # print('turns', turns)
        # print('turn_angle', angles)

        # Step 9: Combine turns if needed based on intra-turn duration and direction
        combined_turns = []
        combined_angles = []

        for i in range(len(turns)):
            if i > 0:
                # Step 10: Check if the duration between turns is less than [intra_turn_threshold]
                intra_turn_duration = turns[i][0] - turns[i - 1][1]

                # Check if the direction is the same by comparing the sign of the angles
                if (intra_turn_duration < intra_turn_threshold) and ((np.sign(angles[i]) == np.sign(combined_angles[-1])) or
                 (abs(angles[i]) < 10) or
                 (abs(combined_angles[-1]) < 10)):
                # if (intra_turn_duration < 2) and (np.sign(angles[i]) == np.sign(combined_angles[-1])):
                    # Step 11: Combine with the previous turn
                    combined_turns[-1][1] = turns[i][1]  # Update end timestamp of the previous turn
                    initial_idx = imu_data[imu_data['timestamp'] == combined_turns[-1][0]].index[0]
                    final_idx = imu_data[imu_data['timestamp'] == combined_turns[-1][1]].index[0]
                    combined_angles[-1] = np.sum(
                        omega_iz_filtered[initial_idx:final_idx]) / sample_frequency  # Add angles together
                else:
                    # Append turn if it cannot be combined
                    combined_turns.append(turns[i])
                    combined_angles.append(angles[i])
            else:
                # Append the first turn as a starting point
                combined_turns.append(turns[i])
                combined_angles.append(angles[i])

        # Step 10: Filter out turns with duration < 2s
        # min_duration = 2  # seconds
        min_duration = 0.5  # seconds
        filtered_turns = []
        filtered_angles = []
        for t, a in zip(combined_turns, combined_angles):
            duration = t[1] - t[0]
            if duration >= min_duration:
                filtered_turns.append(t)
                filtered_angles.append(a)
        # print(len(combined_turns))
        # print('combined_turns',combined_turns)

        return filtered_turns, filtered_angles, omega_iz_filtered

    @staticmethod
    def detect_turns_benchmark_adjusted_v2(imu_data, sample_frequency): # adjusted with dynamic time threshold

        def calculate_dynamic_time_threshold_v2(window_power, base_time_threshold=0.1, max_time_threshold=2,
                                                power_threshold=10):
            """
            Calculate dynamic time threshold with reversed dependency on signal power.

            Parameters:
                window_power: The calculated signal power in the current window.
                base_time_threshold: Minimum allowed time threshold (seconds).
                max_time_threshold: Maximum allowed time threshold (seconds).
                power_threshold: Standard power value for normalization.

            Returns:
                time_threshold: Adjusted time threshold.
            """
            # Ensure power_threshold is not zero to avoid division by zero
            power_ratio = power_threshold / max(window_power, 1e-6)
            # print("power_ratio", power_ratio)

            # Calculate dynamic time threshold
            time_threshold = base_time_threshold + (max_time_threshold - base_time_threshold) * power_ratio
            # print("raw time_threshold", time_threshold)

            # Limit the time threshold within the allowed range
            time_threshold = min(max(time_threshold, base_time_threshold), max_time_threshold)
            # print("time_threshold", time_threshold)

            return time_threshold

        # Initialize results
        turns = []
        angles = []

        # Step 2: Extract the vertical component (already represented by gz)
        omega_iz = imu_data['gz'].values

        # Step 3: Apply a low pass filter to omega_iz with cutoff frequency of 1.5 Hz
        fc = 1.5  # cutoff frequency in Hz
        nyquist = 0.5 * sample_frequency  # Nyquist frequency
        normal_cutoff = fc / nyquist

        # Design and apply a Butterworth low-pass filter
        b, a = butter(N=4, Wn=normal_cutoff, btype='low', analog=False)
        omega_iz_filtered = filtfilt(b, a, omega_iz)

        # Step 4: Identify maxima where absolute value |omega_iz| >= 15°/s
        threshold = 15  # in degrees per second
        maxima_indices = (np.abs(omega_iz_filtered) >= threshold) & \
                         (np.r_[True, np.abs(omega_iz_filtered[1:]) > np.abs(omega_iz_filtered[:-1])] & \
                          np.r_[np.abs(omega_iz_filtered[:-1]) > np.abs(omega_iz_filtered[1:]), True])

        maxima_indices = np.where(maxima_indices)[0]
        print('maxima_indices',[x/sample_frequency for x in maxima_indices])

        # Step 5: Process each maximum to detect turns
        for max_idx in maxima_indices:
            # Step 6: Find 5°/s crossings before and after each maximum
            lower_threshold = 5  # in degrees per second

            # Find the initial crossing
            initial_idx = max_idx
            while initial_idx > 0 and np.abs(omega_iz_filtered[initial_idx]) > lower_threshold:
                initial_idx -= 1

            # Find the final crossing
            final_idx = max_idx
            while final_idx < len(omega_iz_filtered) - 1 and np.abs(omega_iz_filtered[final_idx]) > lower_threshold:
                final_idx += 1

            # Step 7: Calculate turn duration
            turn_duration = imu_data['timestamp'].iloc[final_idx] - imu_data['timestamp'].iloc[initial_idx]

            # Store the start and end timestamps
            if len(turns)==0 or (len(turns)>0 and imu_data['timestamp'].iloc[initial_idx] >= turns[-1][1]):
                turns.append([imu_data['timestamp'].iloc[initial_idx], imu_data['timestamp'].iloc[final_idx]])
                # print('****',max_idx/sample_frequency,[imu_data['timestamp'].iloc[initial_idx], imu_data['timestamp'].iloc[final_idx]])

                # Calculate and store the angle of the turn
                turn_angle = np.sum(omega_iz_filtered[initial_idx:final_idx]) / sample_frequency

                angles.append(turn_angle)

        for i in range(len(turns)):
            print('i =',i,'turns', turns[i], 'turn_angle', angles[i])

        # Step 9: Combine turns if needed based on intra-turn duration and direction
        combined_turns = []
        combined_angles = []

        # Define dynamic time threshold parameters
        base_time_threshold = 0.5  # Minimum allowed time threshold (seconds)
        max_time_threshold = 3  # Maximum allowed time threshold (seconds)
        power_threshold = 100 # Power threshold to normalize dynamic adjustments
        direction_tolerance = 10  # Degrees, tolerance for direction consistency

        for i in range(len(turns)):
            if i > 0:
                # Step 10: Calculate intra-turn duration
                intra_turn_duration = turns[i][0] - turns[i - 1][1]

                # Calculate signal power for the current window
                start_idx = int(turns[i - 1][1] * sample_frequency)
                end_idx = int(turns[i][0] * sample_frequency)
                # Calculate dynamic time threshold
                window_power = np.mean(omega_iz_filtered[start_idx:end_idx] ** 2)
                if np.isnan(window_power):
                    window_power = 0
                time_threshold = calculate_dynamic_time_threshold_v2(window_power,
                                                                     base_time_threshold=base_time_threshold,
                                                                     max_time_threshold=max_time_threshold,
                                                                     power_threshold=power_threshold)
                # Check if turns can be combined
                if (intra_turn_duration < time_threshold) and \
                        ((np.sign(angles[i]) == np.sign(combined_angles[-1])) or
                         (abs(angles[i]) < direction_tolerance) or
                        (abs(combined_angles[-1]) < direction_tolerance)):

                    # Combine with the previous turn
                    combined_turns[-1][1] = turns[i][1]
                    combined_angles[-1] += angles[i]

                    # Combine with the previous turn
                    combined_turns[-1][1] = turns[i][1]  # Update end timestamp of the previous turn
                    initial_idx = imu_data[imu_data['timestamp']==combined_turns[-1][0]].index[0]
                    final_idx = imu_data[imu_data['timestamp']==combined_turns[-1][1]].index[0]
                    combined_angles[-1] = np.sum(omega_iz_filtered[initial_idx:final_idx]) / sample_frequency  # Add angles together
                else:
                    # Append turn if it cannot be combined
                    combined_turns.append(turns[i])
                    combined_angles.append(angles[i])
            else:
                # Append the first turn as a starting point
                combined_turns.append(turns[i])
                combined_angles.append(angles[i])

        print(len(combined_turns))
        print('combined_turns', combined_turns)

        return combined_turns, combined_angles, omega_iz_filtered



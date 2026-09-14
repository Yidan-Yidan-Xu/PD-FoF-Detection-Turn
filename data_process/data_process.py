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
        col_list = subset_data.columns

    for i in range(0, len(subset_data) - window_size, time_step):
        window_data = subset_data.iloc[i: i + window_size][col_list]
        data_sliced.append(window_data.reset_index(drop=True))

    return data_sliced


def extract_turn_windows(imu_data, turns, col_list, time_before=0, time_after=0):
    session_data_windows = []

    for turn in turns:
        start_time, end_time = turn
        if start_time >= time_before:
            start_time -= time_before
        if end_time <= max(imu_data["timestamp"]) - time_after:
            end_time += time_after
        window_data = imu_data[
            (imu_data["timestamp"] >= start_time) & (imu_data["timestamp"] <= end_time)
        ]
        window_data = window_data[col_list]
        session_data_windows.append(window_data.reset_index(drop=True))

    return session_data_windows

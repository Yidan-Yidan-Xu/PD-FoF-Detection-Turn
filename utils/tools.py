from scipy.signal import butter, filtfilt
import pandas as pd

G_TO_MS2 = 9.81  # standard gravity: raw ACC in g -> m/s²


def apply_acc_g_to_ms2(imu: pd.DataFrame) -> None:
    """In-place: multiply ax, ay, az by ``G_TO_MS2`` (dataset ACC columns in g)."""
    for c in ("ax", "ay", "az"):
        imu[c] = imu[c].astype(float) * G_TO_MS2


def squeeze_except_first_dimension(tens):
    # Get the shape of the tensor
    shape = tens.shape
    print('shape',shape)

    j = 0
    # Create a list of axes to squeeze (excluding the first dimension)
    for i in range(1, len(shape)):
        if shape[i] == 1:
            print('i:',i)

            tens = tens.squeeze(i-j)
            j += 1

    # Apply squeeze for the selected axes
    return tens

def butterworth_lowpass_filter(data, cutoff, fs, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)
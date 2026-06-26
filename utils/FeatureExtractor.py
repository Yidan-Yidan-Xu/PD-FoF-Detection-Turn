import math
import numpy
import os
import csv

import numpy as np

from utils.Feature import FeatureManagement, Feature
from collections import Counter

class FeatureExtractor():
    devices = []

    headers = []
    features = {}

    avg = {}
    deviation = {}
    skewness = {}
    kurtosis = {}
    zcr = {}
    correlations = {}

    # NEW: time-domain extras
    variance = {}
    min_v = {}
    max_v = {}
    median_v = {}
    harmmean_v = {}
    rms_v = {}
    geomean_v = {}
    mode_v = {}
    trimmean_v = {}
    asymmetry_v = {}
    range_v = {}
    mcr_v = {}

    # NEW: multi-axis features (per device)
    smv = {}     # device_Total -> value
    sma = {}     # device_Total -> value
    eva = {}     # device_eig1/2/3 -> value

    fft_data = {}
    fft_dc = {}
    fft_energy = {}
    fft_entropy = {}

    # NEW: freezing-related features (per device)
    freezing_energy = {}
    locomotory_energy = {}
    freezing_index = {}

    # NEW: absolute-value features & amount-of-change
    abs_mean = {}
    abs_std = {}
    amount_change = {}

    TOTAL_NAME = "Total"
    FeatureManagement = None

    # you can change trim ratio if needed
    TRIM_RATIO = 0.10
    EPS = 1e-12 # prevent log(0)
    EXCLUDE_DC = True        # to exclude DC components, set this to True

    # sampling rate (Hz): default + per-device override
    sampling_rate_default = 128.0
    sampling_rate_per_device = {}


    def __init__(self,feature_management= None):
        if feature_management is None:
            self.FeatureManagement = FeatureManagement()
        else:
            self.FeatureManagement = feature_management

    def set_sampling_rate(self, fs, device=None):
        """Set sampling rate globally or per device."""
        if device is None:
            self.sampling_rate_default = float(fs)
        else:
            self.sampling_rate_per_device[str(device)] = float(fs)

    def _get_fs(self, device):
        return float(self.sampling_rate_per_device.get(str(device), self.sampling_rate_default))


    def AddDevice(self,obj):
        self.devices.append(obj["name"])
        self.headers.append(obj["tab"])

    def ExtractFeaturesFromFolder(self,folder,output_file=None,class_added=None):
        files = os.listdir(folder)
        if output_file is not None and output_file == "auto":
            last_name = folder.split("/")
            if len(last_name[len(last_name)-1]) == 0:
                last_name = last_name[len(last_name)-2]
            else:
                last_name = last_name[len(last_name)-1]
            output_file = "output/"+last_name+".csv"

        data_combined = []
        for file in files:
            full_path_file = folder + file
            data = self.ExtractDataFromFile(full_path_file)
            data_combined.append(self.ExtractFeatures(data).copy())

        returning_headers = list(data_combined[0].keys())
        if class_added is not None:
            returning_headers += ["class"]
        returning_data = []
        returning_data.append(returning_headers)

        for data in data_combined:
            t = []
            for header in returning_headers:
                if class_added is not None and header == "class":
                    continue
                t.append(data[header])
            if class_added is not None:
                t.append(class_added)

            returning_data.append(t)

        if output_file is not None:
            with open(output_file,"w+", newline='') as filename:
                writer = csv.writer(filename)
                writer.writerows(returning_data)
        return returning_data

    def ExtractDataFromFile(self,file):
        return self._get_data_from_file(file)

    def ExtractFeatures(self,data):
        # clear all stores
        self.features.clear()
        self.avg.clear(); self.deviation.clear(); self.skewness.clear(); self.kurtosis.clear()
        self.zcr.clear(); self.correlations.clear()
        self.min_v.clear(); self.max_v.clear(); self.median_v.clear(); self.harmmean_v.clear()
        self.rms_v.clear(); self.geomean_v.clear(); self.mode_v.clear(); self.trimmean_v.clear()
        self.asymmetry_v.clear(); self.range_v.clear(); self.mcr_v.clear()
        self.smv.clear(); self.sma.clear(); self.eva.clear()
        self.freezing_energy.clear();self.locomotory_energy.clear();self.freezing_index.clear()

        for device_id in range(0,len(self.devices)):
            device = self.devices[device_id]
            obj = {}
            for column_id in range(0,len(self.headers[device_id])):
                column = self.headers[device_id][column_id]
                obj[column] = data[column]

            # ======= original features =======
            if self.FeatureManagement.Has(Feature.AVERAGE):
                self._extract_avg(obj,device_id,device)
            if self.FeatureManagement.Has(Feature.STANDARD_DEVIATION):
                self._extract_deviation(obj,device_id,device)
            if self.FeatureManagement.Has(Feature.SKEWNESS):
                self._extract_skewness(obj,device_id,device)
            if self.FeatureManagement.Has(Feature.KURTOSIS):
                self._extract_kurtosis(obj,device_id,device)
            if self.FeatureManagement.Has(Feature.ZERO_CROSSING_RATE):
                self._extract_zcr(obj,device_id,device)
            if self.FeatureManagement.Has(Feature.CORRELATION):
                self._extract_correlations(obj,device_id,device)

            if (self.FeatureManagement.Has(Feature.DC_COMPONENT)
                    or self.FeatureManagement.Has(Feature.ENERGY)
                    or self.FeatureManagement.Has(Feature.ENTROPY)
                    or self.FeatureManagement.Has(Feature.FREEZE_ENERGY)
                    or self.FeatureManagement.Has(Feature.LOCOMOTORY_ENERGY)
                    or self.FeatureManagement.Has(Feature.FREEZING_INDEX)):
                self._extract_fft(obj, device_id)
                if self.FeatureManagement.Has(Feature.DC_COMPONENT):
                    self._extract_dc(self.fft_data, device_id, device)
                if self.FeatureManagement.Has(Feature.ENERGY):
                    self._extract_energy(self.fft_data, device_id, device)
                if self.FeatureManagement.Has(Feature.ENTROPY):
                    self._extract_entropy(self.fft_data, device_id, device)
                # >>> NEW: freezing features
                if self.FeatureManagement.Has(Feature.FREEZE_ENERGY) or self.FeatureManagement.Has(Feature.LOCOMOTORY_ENERGY) or self.FeatureManagement.Has(Feature.FREEZING_INDEX):
                    self._extract_freezing_features(device_id, device, fs=self._get_fs(device))

            # ======= NEW: axis features =======
            if self.FeatureManagement.Has(Feature.VARIANCE):
                self._extract_variance(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.MIN_MAX):
                self._extract_min_max(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.MEDIAN):
                self._extract_median(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.HARMONIC_MEAN):
                self._extract_harmonic_mean(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.RMS):
                self._extract_rms(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.GEOMETRIC_MEAN):
                self._extract_geomean(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.MODE):
                self._extract_mode(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.TRIM_MEAN):
                self._extract_trimmean(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.ASYMMETRY_COEFF):
                self._extract_asymmetry(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.RANGE):
                self._extract_range(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.MEAN_CROSSING_RATE):
                self._extract_mcr(obj, device_id, device)

            # ======= NEW: multi-axis features (per device) =======
            if self.FeatureManagement.Has(Feature.SMV):
                self._extract_smv(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.SMA):
                self._extract_sma(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.EVA):
                self._extract_eva(obj, device_id, device)

            # ======= NEW: absolute-value features & amount-of-change (per axis) =======
            if self.FeatureManagement.Has(Feature.ABS_MEAN):
                self._extract_abs_mean(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.ABS_STD):
                self._extract_abs_std(obj, device_id, device)
            if self.FeatureManagement.Has(Feature.AMOUNT_CHANGE):
                self._extract_amount_change(obj, device_id, device)


        self._build_features()
        return self.features

    def _get_data_from_file(self,filename):
        headers = []
        data = {}
        with open(filename,"r") as f:
            reader = csv.reader(f, delimiter=',')
            for row in reader:
                if len(headers) == 0:
                    headers = row
                    for column in row:
                        data[column] = []
                    continue
                for i in range(0,len(row)):
                    data[headers[i]].append(float(row[i]))
        return data

    # ---------- originals ----------
    def _extract_avg(self,data,column_id,device):
        avg = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.AVERAGE_TOTAL):
            tot = 0
        for column in columns:
            _avg = sum(data[column]) / len(data[column])
            avg[column] = _avg
            if self.FeatureManagement.Has(Feature.AVERAGE_TOTAL):
                tot += _avg
        if self.FeatureManagement.Has(Feature.AVERAGE_TOTAL):
            avg[device+"_"+self.TOTAL_NAME] = (tot/len(data))
        for key in avg:
            self.avg[key] = avg[key]

    def _extract_deviation(self,data,column_id,device):
        deviation = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.STANDARD_DEVIATION_TOTAL):
            tot = 0
        for column in columns:
            avg = self.avg[column]
            _deviation = 0
            for item in data[column]:
                _deviation += math.pow((item-avg),2)
            _deviation = math.sqrt(_deviation / len(data[column]))
            deviation[column] = _deviation
            if self.FeatureManagement.Has(Feature.STANDARD_DEVIATION_TOTAL):
                tot += _deviation
        if self.FeatureManagement.Has(Feature.STANDARD_DEVIATION_TOTAL):
            deviation[device+"_"+self.TOTAL_NAME] = (tot/len(data))
        for key in deviation:
            self.deviation[key] = deviation[key]

    def _extract_skewness(self, data, column_id, device):
        skewness = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.SKEWNESS_TOTAL):
            tot = 0
        for column in columns:
            avg = self.avg[column]
            deviation = self.deviation[column]
            _skewness = 0
            for item in data[column]:
                _skewness += (math.pow((item - avg), 3) / math.pow(deviation,3))
            _skewness = _skewness * (len(data[column])/((len(data[column])-1)*(len(data[column])-2)))
            skewness[column] = _skewness
            if self.FeatureManagement.Has(Feature.SKEWNESS_TOTAL):
                tot += _skewness
        if self.FeatureManagement.Has(Feature.SKEWNESS_TOTAL):
            skewness[device + "_"+self.TOTAL_NAME] = (tot / len(data))
        for key in skewness:
            self.skewness[key] = skewness[key]

    def _extract_kurtosis(self, data, column_id, device):
        kurtosis = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.KURTOSIS_TOTAL):
            tot = 0
        for column in columns:
            avg = self.avg[column]
            deviation = self.deviation[column]
            _kurtosis = 0
            for item in data[column]:
                _kurtosis += (math.pow((item - avg), 4) / math.pow(deviation,4))
            _kurtosis = _kurtosis * (len(data[column])/((len(data[column])-1)*(len(data[column])-2)))
            _kurtosis = _kurtosis - (3*math.pow(len(data[column])-1,2))/((len(data[column])-2)*(len(data[column])-3))
            kurtosis[column] = _kurtosis
            if self.FeatureManagement.Has(Feature.KURTOSIS_TOTAL):
                tot += _kurtosis
        if self.FeatureManagement.Has(Feature.KURTOSIS_TOTAL):
            kurtosis[device + "_"+self.TOTAL_NAME] = (tot / len(data))
        for key in kurtosis:
            self.kurtosis[key] = kurtosis[key]

    def _extract_zcr(self,data,column_id,device):
        zcr = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.ZERO_CROSSING_RATE_TOTAL):
            tot = 0
        for column in columns:
            _zcr = 0
            previous_value = None
            for value in data[column]:
                if previous_value is None:
                    previous_value = value
                    continue
                if value * previous_value < 0:
                    _zcr += 1
                previous_value = value
            _zcr /= len(data[column])
            zcr[column] = _zcr
            if self.FeatureManagement.Has(Feature.ZERO_CROSSING_RATE_TOTAL):
                tot += _zcr
        if self.FeatureManagement.Has(Feature.ZERO_CROSSING_RATE_TOTAL):
            zcr[device+"_"+self.TOTAL_NAME] = (tot/len(data))
        for key in zcr:
            self.zcr[key] = zcr[key]

    def _extract_correlations(self, data, column_id, device):
        correlations = {}
        couples = []
        headers = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.CORRELATION_TOTAL) and self.FeatureManagement.Has(Feature.AVERAGE_TOTAL) and self.FeatureManagement.Has(Feature.STANDARD_DEVIATION_TOTAL):
            _headers = headers + [self.TOTAL_NAME]
        else:
            _headers = headers
        for i in range(0,len(_headers)):
            for j in range(i+1,len(_headers)):
                couples.append([_headers[i],_headers[j]])
        for duo in couples:
            if duo[1] == self.TOTAL_NAME:
                _correlation = self._extract_correlation_total(data,duo[0],headers,device)
            else:
                _correlation = self._extract_correlation_single(data,duo[0],duo[1])
            correlations['-'.join(duo)] = _correlation
        for key in correlations:
            self.correlations[key] = correlations[key]

    def _extract_correlation_single(self, data, column_id1, column_id2):
        length = len(data[column_id1])
        mult = 0
        for value_id in range(0,length):
            v1 = data[column_id1][value_id]
            v2 = data[column_id2][value_id]
            mult += (v1 * v2)
        mult /= length
        cov = mult - (self.avg[column_id1]*self.avg[column_id2])
        std = self.deviation[column_id1] * self.deviation[column_id2]
        return cov / std

    def _extract_correlation_total(self,data,column_id,headers,device):
        length = len(data[column_id])
        mult = 0
        for value_id in range(0,length):
            v1 = data[column_id][value_id]
            v2 = 0
            for header in headers:
                v2 += data[header][value_id]
            mult += (v1 * v2)
        mult /= length
        cov = mult - (self.avg[column_id]*self.avg[device+"_"+self.TOTAL_NAME])
        std = self.deviation[column_id] * self.deviation[device+"_"+self.TOTAL_NAME]
        return cov / std

    def _extract_fft(self,data,column_id):
        fft = {}
        columns = self.headers[column_id]
        for column in columns:
            fft[column] = numpy.fft.fft([d for d in data[column]])
        self.fft_data = fft

    def _extract_dc(self, data, column_id, device):
        dc = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.DC_COMPONENT_TOTAL):
            tot = 0
        for column in columns:
            _dc = 0
            for value in data[column]:
                _dc += math.pow(numpy.real(value),2)
            _dc /= len(data[column])
            dc[column] = _dc
            if self.FeatureManagement.Has(Feature.DC_COMPONENT_TOTAL):
                tot += _dc
        if self.FeatureManagement.Has(Feature.DC_COMPONENT_TOTAL):
            dc[device+"_"+self.TOTAL_NAME] = (tot/len(data))
        for key in dc:
            self.fft_dc[key] = dc[key]

    def _extract_energy(self, data, column_id, device):
        energy = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.ENERGY_TOTAL):
            tot = 0
        for column in columns:
            _energy = 0
            for value in data[column]:
                _energy += (math.pow(numpy.real(value),2) + math.pow(numpy.imag(value),2))
            _energy /= len(data[column])
            energy[column] = _energy
            if self.FeatureManagement.Has(Feature.ENERGY_TOTAL):
                tot += _energy
        if self.FeatureManagement.Has(Feature.ENERGY_TOTAL):
            energy[device + "_" + self.TOTAL_NAME] = (tot / len(data))
        for key in energy:
            self.fft_energy[key] = energy[key]

    # ---------- NEW: axis features ----------
    def _extract_entropy(self, data, column_id, device):
        # Frequency-Domain Shannon Entropy (in bits, log2)
        entropy = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.ENTROPY_TOTAL):
            tot = 0.0

        for column in columns:
            # Get the FFT of this axis (complex number)
            spec = self.fft_data[column]

            # Power spectrum (squared amplitude)
            ps = numpy.real(spec)**2 + numpy.imag(spec)**2

            # Optional: Exclude DC component
            if self.EXCLUDE_DC and ps.shape[0] > 0:
                ps = ps[1:]

            ps_sum = float(numpy.sum(ps))
            if ps_sum <= 0.0:
                H = 0.0
            else:
                if ps_sum == 0:
                    p = 0
                else:
                    p = ps / ps_sum
                H = float(-numpy.sum(p * numpy.log2(p + self.EPS)))  # bits

            entropy[column] = H
            if self.FeatureManagement.Has(Feature.ENTROPY_TOTAL):
                tot += H

        if self.FeatureManagement.Has(Feature.ENTROPY_TOTAL):
            # averaged over the number of axes
            entropy[device + "_" + self.TOTAL_NAME] = tot / len(columns)

        for key in entropy:
            self.fft_entropy[key] = entropy[key]

    def _extract_variance(self, data, column_id, device):
        """Variance per axis, optional total."""
        variance = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.VARIANCE_TOTAL):
            tot = 0.0
        for column in columns:
            avg = self.avg[column]
            _variance = sum((item - avg) ** 2 for item in data[column]) / len(data[column])
            variance[column] = _variance
            if self.FeatureManagement.Has(Feature.VARIANCE_TOTAL):
                tot += _variance
        if self.FeatureManagement.Has(Feature.VARIANCE_TOTAL):
            variance[device + "_" + self.TOTAL_NAME] = tot / len(columns)
        self.variance.update(variance)

    def _extract_min_max(self, data, column_id, device):
        """Min and Max per axis, optional total (mean of mins / mean of maxs)."""
        min_v, max_v = {}, {}
        columns = self.headers[column_id]
        for column in columns:
            vals = data[column]
            min_val, max_val = float(min(vals)), float(max(vals))
            min_v[column] = min_val
            max_v[column] = max_val
        self.min_v.update(min_v)
        self.max_v.update(max_v)

    def _extract_median(self, data, column_id, device):
        """Median per axis, optional total."""
        median = {}
        columns = self.headers[column_id]
        for column in columns:
            vals = sorted(data[column])
            n = len(vals)
            med_val = (vals[n // 2 - 1] + vals[n // 2]) / 2.0 if n % 2 == 0 else vals[n // 2]
            median[column] = med_val
        self.median_v.update(median)

    def _extract_harmonic_mean(self, data, column_id, device):
        """Harmonic mean per axis, optional total."""
        harmmean = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.HARMONIC_MEAN_TOTAL):
            tot = 0.0
        for column in columns:
            vals = [abs(v) for v in data[column]]
            non_zero_vals = [v for v in vals if v != 0]
            hmean = 0.0 if len(non_zero_vals) == 0 else len(non_zero_vals) / sum(1.0 / v for v in non_zero_vals)
            harmmean[column] = hmean
            if self.FeatureManagement.Has(Feature.HARMONIC_MEAN_TOTAL):
                tot += hmean
        if self.FeatureManagement.Has(Feature.HARMONIC_MEAN_TOTAL):
            harmmean[device + "_" + self.TOTAL_NAME] = tot / len(columns)
        self.harmmean_v.update(harmmean)

    def _extract_rms(self, data, column_id, device):
        """Root Mean Square per axis, optional total."""
        rms = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.RMS_TOTAL):
            tot = 0.0
        for column in columns:
            vals = data[column]
            rms_val = math.sqrt(sum(v * v for v in vals) / len(vals))
            rms[column] = rms_val
            if self.FeatureManagement.Has(Feature.RMS_TOTAL):
                tot += rms_val
        if self.FeatureManagement.Has(Feature.RMS_TOTAL):
            rms[device + "_" + self.TOTAL_NAME] = tot / len(columns)
        self.rms_v.update(rms)

    def _extract_geomean(self, data, column_id, device):
        """Geometric mean per axis, optional total."""
        geomean = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.GEOMETRIC_MEAN_TOTAL):
            tot = 0.0
        for column in columns:
            vals = [abs(v) for v in data[column] if v > 0]
            gmean = 0.0 if len(vals) == 0 else math.exp(sum(math.log(v) for v in vals) / len(vals))
            geomean[column] = gmean
            if self.FeatureManagement.Has(Feature.GEOMETRIC_MEAN_TOTAL):
                tot += gmean
        if self.FeatureManagement.Has(Feature.GEOMETRIC_MEAN_TOTAL):
            geomean[device + "_" + self.TOTAL_NAME] = tot / len(columns)
        self.geomean_v.update(geomean)

    def _extract_mode(self, data, column_id, device):
        """Mode per axis, optional total (most common mode among axes)."""
        mode = {}
        columns = self.headers[column_id]
        for column in columns:
            vals = data[column]
            cnt = Counter(vals)
            mode_val = cnt.most_common(1)[0][0]
            mode[column] = mode_val
        self.mode_v.update(mode)

    def _extract_trimmean(self, data, column_id, device):
        """Trimmed mean per axis, optional total."""
        trimmean = {}
        columns = self.headers[column_id]
        r = self.TRIM_RATIO
        if self.FeatureManagement.Has(Feature.TRIM_MEAN_TOTAL):
            tot = 0.0
        for column in columns:
            vals = sorted(data[column])
            n = len(vals)
            k = int(n * r / 2.0)
            trim_val = sum(vals) / n if n - 2 * k <= 0 else sum(vals[k:n - k]) / len(vals[k:n - k])
            trimmean[column] = trim_val
            if self.FeatureManagement.Has(Feature.TRIM_MEAN_TOTAL):
                tot += trim_val
        if self.FeatureManagement.Has(Feature.TRIM_MEAN_TOTAL):
            trimmean[device + "_" + self.TOTAL_NAME] = tot / len(columns)
        self.trimmean_v.update(trimmean)

    def _extract_asymmetry(self, data, column_id, device):
        """Asymmetry coefficient per axis, optional total."""
        asymmetry = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.ASYMMETRY_COEFF_TOTAL):
            tot = 0.0
        for column in columns:
            mu = self.avg[column]
            sd = self.deviation[column]
            asym_val = 0.0 if sd == 0 else mu / sd
            asymmetry[column] = asym_val
            if self.FeatureManagement.Has(Feature.ASYMMETRY_COEFF_TOTAL):
                tot += asym_val
        if self.FeatureManagement.Has(Feature.ASYMMETRY_COEFF_TOTAL):
            asymmetry[device + "_" + self.TOTAL_NAME] = tot / len(columns)
        self.asymmetry_v.update(asymmetry)

    def _extract_range(self, data, column_id, device):
        """Range (max-min) per axis, optional total."""
        range_v = {}
        columns = self.headers[column_id]
        for column in columns:
            vals = data[column]
            r_val = float(max(vals) - min(vals))
            range_v[column] = r_val
        self.range_v.update(range_v)

    def _extract_mcr(self, data, column_id, device):
        """Mean crossing rate per axis, optional total."""
        mcr = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.MEAN_CROSSING_RATE_TOTAL):
            tot = 0.0
        for column in columns:
            mu = self.avg[column]
            prev = None
            crosses = 0
            for x in data[column]:
                s = 1 if (x - mu) >= 0 else -1
                if prev is not None and s * prev < 0:
                    crosses += 1
                prev = s
            mcr_val = crosses / float(len(data[column]))
            mcr[column] = mcr_val
            if self.FeatureManagement.Has(Feature.MEAN_CROSSING_RATE_TOTAL):
                tot += mcr_val
        if self.FeatureManagement.Has(Feature.MEAN_CROSSING_RATE_TOTAL):
            mcr[device + "_" + self.TOTAL_NAME] = tot / len(columns)
        self.mcr_v.update(mcr)

    # ---------- NEW: multi-axis features (per device) ----------
    def _extract_smv(self, data, column_id, device):
        # Euclidean norm summed over window / N
        cols = self.headers[column_id]
        X, Y, Z = data[cols[0]], data[cols[1]], data[cols[2]]
        N = len(X)
        smv = 0.0
        for i in range(N):
            smv += math.sqrt(X[i]*X[i] + Y[i]*Y[i] + Z[i]*Z[i])
        self.smv[device+"_"+self.TOTAL_NAME] = smv / N

    def _extract_sma(self, data, column_id, device):
        # (1/N) * sum(|x|+|y|+|z|)
        cols = self.headers[column_id]
        X, Y, Z = data[cols[0]], data[cols[1]], data[cols[2]]
        N = len(X)
        sma = 0.0
        for i in range(N):
            sma += (abs(X[i]) + abs(Y[i]) + abs(Z[i]))
        self.sma[device+"_"+self.TOTAL_NAME] = sma / N

    def _extract_eva(self, data, column_id, device):
        # eigenvalues of covariance matrix across axes
        cols = self.headers[column_id]
        mat = numpy.vstack([data[cols[0]], data[cols[1]], data[cols[2]]])  # shape 3 x N
        cov = numpy.cov(mat)  # 3x3
        vals, _ = numpy.linalg.eig(cov)
        vals = numpy.sort(vals)[::-1]  # descending
        self.eva[f"{device}_eig1"] = float(vals[0])
        self.eva[f"{device}_eig2"] = float(vals[1])
        self.eva[f"{device}_eig3"] = float(vals[2])

    # ---------- NEW: freezing-related features (per axis & per device) ----------
    def _extract_freezing_features(self, column_id, device, fs=128):
        """
        Extract Freezing of Gait (FoG) related features using already computed FFT data.

        Features:
            - FreezeEnergy: Signal energy in the 3–8 Hz band.
            - LocomotoryEnergy: Signal energy in the 0.5–3 Hz band.
            - FreezingIndex: Ratio FreezeEnergy / LocomotoryEnergy.

        Notes:
            - Works for both accelerometer and gyroscope signals.
            - Uses self.fft_data (computed in _extract_fft) to avoid redundant FFT.
        """
        freeze_energy = {}
        loco_energy = {}
        freeze_index = {}

        columns = self.headers[column_id]
        N = len(self.fft_data[columns[0]])  # Length of FFT array
        freqs = numpy.fft.fftfreq(N, d=1.0 / fs)
        pos_mask = freqs >= 0
        freqs = freqs[pos_mask]

        # --- Optional totals  ---
        if self.FeatureManagement.Has(Feature.FREEZE_ENERGY_TOTAL):
            tot_freeze = 0.0
        if self.FeatureManagement.Has(Feature.LOCOMOTORY_ENERGY_TOTAL):
            tot_loco = 0.0

        for column in columns:
            fft_vals = self.fft_data[column][pos_mask]
            ps = numpy.real(fft_vals) ** 2 + numpy.imag(fft_vals) ** 2

            freeze_mask = (freqs >= 3.0) & (freqs <= 8.0)
            walk_mask = (freqs >= 0.5) & (freqs < 3.0)

            e_freeze = float(numpy.sum(ps[freeze_mask]))
            e_walk = float(numpy.sum(ps[walk_mask]))
            idx = 0.0 if e_walk == 0 else e_freeze / e_walk

            # per-axis values
            freeze_energy[column] = e_freeze
            loco_energy[column] = e_walk
            freeze_index[column] = idx

            # accumulate totals only if requested
            if self.FeatureManagement.Has(Feature.FREEZE_ENERGY_TOTAL):
                tot_freeze += e_freeze
            if self.FeatureManagement.Has(Feature.LOCOMOTORY_ENERGY_TOTAL):
                tot_loco += e_walk

        # --- Totals per device (average across axes), only if requested ---
        if self.FeatureManagement.Has(Feature.FREEZE_ENERGY_TOTAL):
            freeze_energy[device + "_" + self.TOTAL_NAME] = tot_freeze / len(columns)
        if self.FeatureManagement.Has(Feature.LOCOMOTORY_ENERGY_TOTAL):
            loco_energy[device + "_" + self.TOTAL_NAME] = tot_loco / len(columns)
        if self.FeatureManagement.Has(Feature.FREEZING_INDEX_TOTAL):
            freeze_index[device + "_" + self.TOTAL_NAME] = 0.0 if tot_loco == 0 else tot_freeze / tot_loco

        self.freezing_energy.update(freeze_energy)
        self.locomotory_energy.update(loco_energy)
        self.freezing_index.update(freeze_index)

    # ---------- NEW: absolute-value features & amount-of-change (per axis) ----------
    def _extract_abs_mean(self, data, column_id, device):
        """Mean of absolute value per axis, optional total."""
        res = {}
        columns = self.headers[column_id]
        for column in columns:
            vals = data[column]
            mean_abs = float(sum(abs(v) for v in vals)) / len(vals)
            res[column] = mean_abs
        self.abs_mean.update(res)

    def _extract_abs_std(self, data, column_id, device):
        """Std of absolute value per axis, optional total (population std)."""
        res = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.ABS_STD_TOTAL):
            tot = 0.0
        for column in columns:
            vals = data[column]
            abs_vals = [abs(v) for v in vals]
            mu = float(sum(abs_vals)) / len(abs_vals)
            var = float(sum((a - mu) ** 2 for a in abs_vals)) / len(abs_vals)
            std_abs = math.sqrt(var)
            res[column] = std_abs
            if self.FeatureManagement.Has(Feature.ABS_STD_TOTAL):
                tot += std_abs
        if self.FeatureManagement.Has(Feature.ABS_STD_TOTAL):
            res[device + "_" + self.TOTAL_NAME] = tot / len(columns)
        self.abs_std.update(res)

    def _extract_amount_change(self, data, column_id, device):
        """
        Amount of changes per axis, optional total:
        average absolute first difference = (1/(N-1)) * sum_{i=1..N-1} |x[i] - x[i-1]|
        """
        res = {}
        columns = self.headers[column_id]
        if self.FeatureManagement.Has(Feature.AMOUNT_CHANGE_TOTAL):
            tot = 0.0
        for column in columns:
            vals = data[column]
            if len(vals) <= 1:
                amt = 0.0
            else:
                diffs = (abs(vals[i] - vals[i-1]) for i in range(1, len(vals)))
                amt = float(sum(diffs)) / (len(vals) - 1)
            res[column] = amt
            if self.FeatureManagement.Has(Feature.AMOUNT_CHANGE_TOTAL):
                tot += amt
        if self.FeatureManagement.Has(Feature.AMOUNT_CHANGE_TOTAL):
            res[device + "_" + self.TOTAL_NAME] = tot / len(columns)
        self.amount_change.update(res)

    # ---------- pack everything ----------
    def _build_features(self):
        items = []

        # original
        if self.FeatureManagement.Has(Feature.AVERAGE):
            items.append({"name":"Average","tab":self.avg})
        if self.FeatureManagement.Has(Feature.STANDARD_DEVIATION):
            items.append({"name":"Deviation","tab":self.deviation})
        if self.FeatureManagement.Has(Feature.SKEWNESS):
            items.append({"name":"Skewness","tab":self.skewness})
        if self.FeatureManagement.Has(Feature.KURTOSIS):
            items.append({"name":"Kurtosis","tab":self.kurtosis})
        if self.FeatureManagement.Has(Feature.ZERO_CROSSING_RATE):
            items.append({"name":"ZCR","tab":self.zcr})
        if self.FeatureManagement.Has(Feature.CORRELATION):
            items.append({"name":"Correlation","tab":self.correlations})

        if self.FeatureManagement.Has(Feature.DC_COMPONENT):
            items.append({"name":"DC_Component","tab":self.fft_dc})
        if self.FeatureManagement.Has(Feature.ENERGY):
            items.append({"name":"Energy","tab":self.fft_energy})
        if self.FeatureManagement.Has(Feature.ENTROPY):
            items.append({"name":"Entropy","tab":self.fft_entropy})

        # NEW: first-table-only axis features
        if self.FeatureManagement.Has(Feature.VARIANCE):
            items.append({"name": "Variance", "tab": self.variance})
        if self.FeatureManagement.Has(Feature.MIN_MAX):
            items.append({"name":"Min","tab":self.min_v})
            items.append({"name":"Max","tab":self.max_v})
        if self.FeatureManagement.Has(Feature.MEDIAN):
            items.append({"name":"Median","tab":self.median_v})
        if self.FeatureManagement.Has(Feature.HARMONIC_MEAN):
            items.append({"name":"HarmMean","tab":self.harmmean_v})
        if self.FeatureManagement.Has(Feature.RMS):
            items.append({"name":"RMS","tab":self.rms_v})
        if self.FeatureManagement.Has(Feature.GEOMETRIC_MEAN):
            items.append({"name":"GeoMean","tab":self.geomean_v})
        if self.FeatureManagement.Has(Feature.MODE):
            items.append({"name":"Mode","tab":self.mode_v})
        if self.FeatureManagement.Has(Feature.TRIM_MEAN):
            items.append({"name":"TrimMean","tab":self.trimmean_v})
        if self.FeatureManagement.Has(Feature.ASYMMETRY_COEFF):
            items.append({"name":"AsymmetryCoeff","tab":self.asymmetry_v})
        if self.FeatureManagement.Has(Feature.RANGE):
            items.append({"name":"Range","tab":self.range_v})
        if self.FeatureManagement.Has(Feature.MEAN_CROSSING_RATE):
            items.append({"name":"MCR","tab":self.mcr_v})

        # NEW: per-device (3-axis) features
        if self.FeatureManagement.Has(Feature.SMV):
            items.append({"name":"SMV","tab":self.smv})
        if self.FeatureManagement.Has(Feature.SMA):
            items.append({"name":"SMA","tab":self.sma})
        if self.FeatureManagement.Has(Feature.EVA):
            items.append({"name":"EVA","tab":self.eva})

        # NEW: absolute-value features & amount-of-change
        if self.FeatureManagement.Has(Feature.ABS_MEAN):
            items.append({"name": "AbsMean", "tab": self.abs_mean})
        if self.FeatureManagement.Has(Feature.ABS_STD):
            items.append({"name": "AbsStd", "tab": self.abs_std})
        if self.FeatureManagement.Has(Feature.AMOUNT_CHANGE):
            items.append({"name": "AmountChange", "tab": self.amount_change})

        # NEW: freezing-related exports
        if self.FeatureManagement.Has(Feature.FREEZE_ENERGY) or self.FeatureManagement.Has(Feature.LOCOMOTORY_ENERGY) or self.FeatureManagement.Has(Feature.FREEZING_INDEX):
            items.append({"name":"FreezeEnergy","tab":self.freezing_energy})
            items.append({"name":"LocoEnergy","tab":self.locomotory_energy})
            items.append({"name":"FreezeIndex","tab":self.freezing_index})

        for item in items:
            for attr in item["tab"]:
                self.features[item["name"]+"_"+attr] = item["tab"][attr]

    def MergeFiles(self, folder,output_file=None):
        list_files = os.listdir(folder)
        headers = []
        data = []
        for file in list_files:
            full_path = folder + file
            with open(full_path,"r") as filename:
                reader = csv.reader(filename)
                start = True
                for row in reader:
                    if start:
                        if len(headers)==0:
                            headers = row
                        start = False
                        continue
                    data.append(row)
        full_data = [headers] + data
        if output_file is not None:
            if output_file == "auto":
                output_file = folder+"merging.csv"
            with open(output_file,"w+",newline='') as filename:
                writer = csv.writer(filename)
                writer.writerows(full_data)
        return full_data

from enum import Enum

class ReturnType(Enum):
    BIN = 0
    HEX = 1
    TAB = 2

class Feature(Enum):
    # Time-domain statistical features
    AVERAGE = 0x1
    AVERAGE_TOTAL = 0x2
    STANDARD_DEVIATION = 0x4
    STANDARD_DEVIATION_TOTAL = 0x8
    SKEWNESS = 0x10
    SKEWNESS_TOTAL = 0x20
    KURTOSIS = 0x40
    KURTOSIS_TOTAL = 0x80
    ZERO_CROSSING_RATE = 0x100
    ZERO_CROSSING_RATE_TOTAL = 0x200
    CORRELATION = 0x400
    CORRELATION_TOTAL = 0x800

    # Frequency-domain features
    DC_COMPONENT = 0x1000
    DC_COMPONENT_TOTAL = 0x2000
    ENERGY = 0x4000
    ENERGY_TOTAL = 0x8000
    ENTROPY = 0x10000
    ENTROPY_TOTAL = 0x20000

    # NEW: absolute-value features & amount-of-change
    ABS_MEAN = 0x40000
    ABS_MEAN_TOTAL = 0x80000
    ABS_STD = 0x100000
    ABS_STD_TOTAL = 0x200000
    AMOUNT_CHANGE = 0x400000
    AMOUNT_CHANGE_TOTAL = 0x800000

    # Freezing-related features
    FREEZE_ENERGY = 0x1000000
    FREEZE_ENERGY_TOTAL = 0x2000000
    LOCOMOTORY_ENERGY = 0x4000000
    LOCOMOTORY_ENERGY_TOTAL = 0x8000000
    FREEZING_INDEX = 0x10000000
    FREEZING_INDEX_TOTAL = 0x20000000

    # === Newly added features ===
    VARIANCE = 0x40000000
    VARIANCE_TOTAL = 0x80000000
    MIN_MAX = 0x100000000
    MEDIAN = 0x200000000
    HARMONIC_MEAN = 0x400000000
    HARMONIC_MEAN_TOTAL = 0x800000000
    RMS = 0x1000000000
    RMS_TOTAL = 0x2000000000
    GEOMETRIC_MEAN = 0x4000000000
    GEOMETRIC_MEAN_TOTAL = 0x8000000000
    MODE = 0x10000000000
    TRIM_MEAN = 0x20000000000
    TRIM_MEAN_TOTAL = 0x40000000000
    ASYMMETRY_COEFF = 0x80000000000
    ASYMMETRY_COEFF_TOTAL = 0x100000000000
    RANGE = 0x200000000000
    MEAN_CROSSING_RATE = 0x400000000000
    MEAN_CROSSING_RATE_TOTAL = 0x800000000000

    # ======= NEW: multi-axis features (per device) =======
    SMV = 0x1000000000000
    SMA = 0x2000000000000
    EVA = 0x4000000000000

    @staticmethod
    def GetAll():
        return (Feature.EVA.value * 2) - 1

    @staticmethod
    def GetEveryFeature():
        return [
            Feature.AVERAGE, Feature.AVERAGE_TOTAL,
            Feature.VARIANCE,
            Feature.STANDARD_DEVIATION, Feature.STANDARD_DEVIATION_TOTAL,
            Feature.SKEWNESS, Feature.SKEWNESS_TOTAL,
            Feature.KURTOSIS, Feature.KURTOSIS_TOTAL,
            Feature.ZERO_CROSSING_RATE, Feature.ZERO_CROSSING_RATE_TOTAL,
            Feature.CORRELATION, Feature.CORRELATION_TOTAL,
            Feature.DC_COMPONENT, Feature.DC_COMPONENT_TOTAL,
            Feature.ENERGY, Feature.ENERGY_TOTAL,
            Feature.ENTROPY, Feature.ENTROPY_TOTAL,

            # Freezing-related features
            Feature.FREEZE_ENERGY, Feature.LOCOMOTORY_ENERGY, Feature.FREEZING_INDEX,
            Feature.FREEZE_ENERGY_TOTAL, Feature.LOCOMOTORY_ENERGY_TOTAL, Feature.FREEZING_INDEX_TOTAL,

            # Newly added features
            Feature.VARIANCE,
            Feature.MIN_MAX,
            Feature.MEDIAN,
            Feature.HARMONIC_MEAN,
            Feature.RMS,
            Feature.GEOMETRIC_MEAN,
            Feature.MODE,
            Feature.TRIM_MEAN,
            Feature.ASYMMETRY_COEFF,
            Feature.RANGE,
            Feature.MEAN_CROSSING_RATE,

            Feature.VARIANCE_TOTAL,
            Feature.HARMONIC_MEAN_TOTAL,
            Feature.RMS_TOTAL,
            Feature.GEOMETRIC_MEAN_TOTAL,
            Feature.TRIM_MEAN_TOTAL,
            Feature.ASYMMETRY_COEFF_TOTAL,
            Feature.MEAN_CROSSING_RATE_TOTAL,

            # NEW: multi-axis features
            Feature.SMV,
            Feature.SMA,
            Feature.EVA,
        ]


class FeatureManagement():
    value = 0

    def __init__(self):
        # By default, enable all features
        self.value = Feature.GetAll()

    def Add(self, feature):
        """Enable a feature flag."""
        try:
            f = feature.value
        except AttributeError:
            f = feature

        self.value |= f

        # If a TOTAL feature is added, ensure the base feature is also added
        if f == Feature.AVERAGE_TOTAL.value:
            self.Add(Feature.AVERAGE)
        if f == Feature.STANDARD_DEVIATION_TOTAL.value:
            self.Add(Feature.STANDARD_DEVIATION)
        if f == Feature.SKEWNESS_TOTAL.value:
            self.Add(Feature.SKEWNESS)
        if f == Feature.KURTOSIS_TOTAL.value:
            self.Add(Feature.KURTOSIS)
        if f == Feature.ZERO_CROSSING_RATE_TOTAL.value:
            self.Add(Feature.ZERO_CROSSING_RATE)
        if f == Feature.CORRELATION_TOTAL.value:
            self.Add(Feature.CORRELATION)
        if f == Feature.DC_COMPONENT_TOTAL.value:
            self.Add(Feature.DC_COMPONENT)
        if f == Feature.ENERGY_TOTAL.value:
            self.Add(Feature.ENERGY)
        if f == Feature.ENTROPY_TOTAL.value:
            self.Add(Feature.ENTROPY)

        # >>> NEW: absolute-value features & amount-of-change
        if f == Feature.ABS_STD_TOTAL.value:
            self.Add(Feature.ABS_STD)
        if f == Feature.AMOUNT_CHANGE_TOTAL.value:
            self.Add(Feature.AMOUNT_CHANGE)

    def Remove(self, feature):
        """Disable a feature flag."""
        try:
            f = feature.value
        except AttributeError:
            f = feature

        self.value ^= f

        # If a base feature is removed, also remove the TOTAL version
        if f == Feature.AVERAGE.value:
            self.Remove(Feature.AVERAGE_TOTAL)
        if f == Feature.STANDARD_DEVIATION.value:
            self.Remove(Feature.STANDARD_DEVIATION_TOTAL)
        if f == Feature.SKEWNESS.value:
            self.Remove(Feature.SKEWNESS_TOTAL)
        if f == Feature.KURTOSIS.value:
            self.Remove(Feature.KURTOSIS_TOTAL)
        if f == Feature.ZERO_CROSSING_RATE.value:
            self.Remove(Feature.ZERO_CROSSING_RATE_TOTAL)
        if f == Feature.CORRELATION.value:
            self.Remove(Feature.CORRELATION_TOTAL)
        if f == Feature.DC_COMPONENT.value:
            self.Remove(Feature.DC_COMPONENT_TOTAL)
        if f == Feature.ENERGY.value:
            self.Remove(Feature.ENERGY_TOTAL)
        if f == Feature.ENTROPY.value:
            self.Remove(Feature.ENTROPY_TOTAL)

        # >>> NEW: absolute-value features & amount-of-change
        if f == Feature.ABS_STD.value:
            self.Remove(Feature.ABS_STD_TOTAL)
        if f == Feature.AMOUNT_CHANGE.value:
            self.Remove(Feature.AMOUNT_CHANGE_TOTAL)

    def GetAll(self, return_type=ReturnType.BIN):
        """Return all enabled features in BIN, HEX, or TAB format."""
        if return_type == ReturnType.HEX:
            return hex(self.value)
        if return_type == ReturnType.BIN:
            return bin(self.value)
        if return_type == ReturnType.TAB:
            d = []
            alls = Feature.GetEveryFeature()
            for a in alls:
                if self.Has(a):
                    d.append(a)
            return d

    def Has(self, a):
        """Check if a feature is enabled."""
        return (self.value & a.value) != 0

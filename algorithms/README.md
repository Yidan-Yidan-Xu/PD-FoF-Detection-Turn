# Turn algorithms

| Module | Description |
|--------|-------------|
| `turn_detection.py` | Detect turn intervals from filtered gyroscope (Savitzky–Golay + threshold) |
| `turn_step_detection.py` | Detect turn steps (strides) from angular-velocity extrema |
| `midstance_stride_detection.py` | Midstance stride detection and stride length / velocity |
| `turn_reversal_crossing.py` | Detect small-loop crossings on the yaw–angular-velocity phase plane |

```python
from algorithms import (
    turn_detection_algorithms,
    detect_strides_from_gyrz_extrema_original,
    detect_small_loop_crossings_phase_plane,
    generate_stride_feature,
)
```

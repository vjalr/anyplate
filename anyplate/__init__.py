"""anyplate - read any plate reader file, then analyse it, offline.

Typical use:

    import anyplate as ap

    plate = ap.read_plate("whatever_the_machine_gave_me.csv")
    wells = ap.apply_layout(plate.data, ap.read_layout("my_plate_map.csv"))
    print(ap.check_all(wells)[0].as_table())

    wells = ap.normalise(wells)
    print(ap.fit_dose_response(wells))
"""

from .read import PlateFile, PlateReadError, read_plate
from .layout import apply_layout, read_layout
from .qc import Check, PlateReport, check_all, check_plate, find_outliers, z_prime
from .fit import (CurveFit, compare_readouts, curve_points, fit_dose_response,
                  four_parameter_logistic, normalise)

__version__ = "0.1.0"

__all__ = [
    "PlateFile", "PlateReadError", "read_plate",
    "read_layout", "apply_layout",
    "Check", "PlateReport", "check_plate", "check_all", "find_outliers", "z_prime",
    "CurveFit", "normalise", "fit_dose_response", "four_parameter_logistic",
    "curve_points", "compare_readouts",
    "__version__",
]

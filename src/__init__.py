"""Global earthquake activity forecasting. Thread caps are set before numpy or OpenMP load."""
import os

# OpenMP barriers stall badly when the laptop is busy; one thread per process is faster there.
# Parallelism comes from running several model groups as separate processes.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

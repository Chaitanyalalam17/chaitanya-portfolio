
from pathlib import Path
import runpy
import subprocess
import sys

import streamlit as st


# ==========================================
# 1. PROJECT PATHS
# ==========================================

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parents[1]

PREPARE_SCRIPT = PROJECT_ROOT / "prepare_deployment.py"
MAIN_DASHBOARD = DASHBOARD_DIR / "dashboard.py"


# ==========================================
# 2. PREPARE DATA FOR CLOUD
# ==========================================

@st.cache_resource
def prepare_cloud_data():

    subprocess.run(
        [sys.executable, str(PREPARE_SCRIPT)],
        cwd=PROJECT_ROOT,
        check=True,
    )

    return True


try:
    prepare_cloud_data()

except subprocess.CalledProcessError as error:

    st.error(
        "FinSight AI data preparation failed. "
        "Please check the deployment logs."
    )

    st.exception(error)
    st.stop()


# ==========================================
# 3. START EXISTING DASHBOARD
# ==========================================

runpy.run_path(
    str(MAIN_DASHBOARD),
    run_name="__main__",
)

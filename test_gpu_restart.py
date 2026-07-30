import os
import sys
import glob

if 'nvidia/cudnn' not in os.environ.get('LD_LIBRARY_PATH', ''):
    venv_path = "/home/jep/Projects/CODE/.venv"
    site_packages_dir = f"{venv_path}/lib/python3.11/site-packages"
    nv_libs = glob.glob(f"{site_packages_dir}/nvidia/*/lib")
    if nv_libs:
        new_ld = ":".join(nv_libs)
        os.environ['LD_LIBRARY_PATH'] = new_ld
        # Restart
        os.execv(sys.executable, [sys.executable] + sys.argv)

import tensorflow as tf
print("TEST GPU RESTART: ", tf.config.list_physical_devices('GPU'))

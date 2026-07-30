import os
import glob

# Construct LD_LIBRARY_PATH dynamically
venv_path = "/home/jep/Projects/CODE/.venv"
site_packages_dir = f"{venv_path}/lib/python3.11/site-packages"
nv_libs = glob.glob(f"{site_packages_dir}/nvidia/*/lib")

if nv_libs:
    existing_ld = os.environ.get('LD_LIBRARY_PATH', '')
    new_ld = ":".join(nv_libs)
    if existing_ld:
        new_ld += ":" + existing_ld
    os.environ['LD_LIBRARY_PATH'] = new_ld

import tensorflow as tf
print("TEST GPU: ", tf.config.list_physical_devices('GPU'))

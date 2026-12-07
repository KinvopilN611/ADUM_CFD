# hook-pyarrow.py
from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_submodules

# Collect all data files associated with the pyarrow package
datas = collect_data_files('pyarrow')

# Sometimes submodules are missed during analysis, particularly C extensions
# or dynamic imports common in scientific libraries.
hiddenimports = collect_submodules('pyarrow')
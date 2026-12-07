from PyInstaller.utils.hooks import collect_data_files

# Collect all data files from jaraco.text package
# This includes 'Lorem ipsum.txt' which is required at runtime
datas = collect_data_files('jaraco.text')

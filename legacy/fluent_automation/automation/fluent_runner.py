import subprocess
import os
import time
import datetime
from pathlib import Path

def run_fluent(journal_file, fluent_path, n_cores=4):
    """
    Runs a Fluent simulation using the provided journal file.
    Yields log lines for real-time feedback.
    """
    journal_file = Path(journal_file)
    
    cmd = [
        fluent_path,
        "3ddp",
        f"-t{n_cores}",
        "-double",
        "-wait",
        "-i",
        str(journal_file)
    ]

    startupinfo = None
    if os.name == 'nt':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

    process = subprocess.Popen(
        cmd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.STDOUT, 
        text=True,
        startupinfo=startupinfo
    )

    log_path = journal_file.with_suffix(".log")
    
    with open(log_path, "w", encoding="utf-8") as log_file:
        for line in process.stdout:
            timestamp = datetime.datetime.now().strftime("%H:%M:%S")
            log_line = f"[{timestamp}] {line}"
            log_file.write(log_line)
            yield line.strip() # Yield for Streamlit to display
    
    process.wait()
    
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, cmd)

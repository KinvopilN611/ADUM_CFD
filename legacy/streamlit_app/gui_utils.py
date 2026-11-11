import subprocess
import os

def _run_powershell_script(script):
    """
    Helper to run a PowerShell command and capture output.
    Returns (output_string, error_string)
    """
    # Wrap in try/catch for robust execution
    wrapped_script = f"""
    try {{
        Add-Type -AssemblyName System.Windows.Forms
        {script}
    }} catch {{
        Write-Error $_
    }}
    """
    
    # Hide the console window
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE

    try:
        # We use a high timeout because the user needs time to pick a file
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", wrapped_script],
            capture_output=True,
            text=True,
            timeout=300, # 5 minutes timeout for user to pick file
            startupinfo=startupinfo
        )
        return result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired:
        return "", "Timeout: Dialog was open for too long."
    except Exception as e:
        return "", str(e)

def pick_file(title="Select File", file_types=None, multiple=False, initial_dir=None):
    """
    Opens a native file picker dialog using PowerShell.
    Returns: (selected_path(s), error_message)
    If multiple is True, returns a list of paths.
    """
    if file_types is None:
        file_types = [("All files", "*.*")]
    
    # Format filters for WinForms: "Name (*.ext)|*.ext|Name2 (*.ext2)|*.ext2"
    filter_parts = []
    for name, pattern in file_types:
        # cleanup pattern if it has multiple extensions like "*.cas;*.cas.h5"
        # The filter string needs just the pattern part.
        # "Fluent Case (*.cas;*.cas.h5)|*.cas;*.cas.h5"
        filter_parts.append(f"{name} ({pattern})|{pattern}")
    
    filter_str = "|".join(filter_parts)
    multiselect_str = "$true" if multiple else "$false"
    
    # Handle initial directory
    if initial_dir and os.path.exists(initial_dir):
        # Escape backslashes for PowerShell string
        initial_dir_str = f"'{initial_dir}'" 
    else:
        initial_dir_str = "[System.Environment]::GetFolderPath('MyDocuments')"

    # Explicitly iterate to ensure consistent output format
    script = f"""
    $f = New-Object System.Windows.Forms.OpenFileDialog
    $f.Title = "{title}"
    $f.Filter = "{filter_str}"
    $f.Multiselect = {multiselect_str}
    $f.InitialDirectory = {initial_dir_str}
    
    if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{
        if ($f.Multiselect) {{
            $f.FileNames | ForEach-Object {{ Write-Output $_ }}
        }} else {{
            Write-Output $f.FileName
        }}
    }}
    """
    
    stdout, stderr = _run_powershell_script(script)
    
    if stderr:
        return None, stderr
    
    if stdout:
        # PowerShell returns newline separated paths
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        if multiple:
            return lines, None
        else:
            return lines[0] if lines else None, None
    return None, None

def pick_folder(title="Select Folder", initial_dir=None):
    """
    Opens a native folder picker dialog using PowerShell and WinForms FolderBrowserDialog.
    This uses the 'classic' style folder picker but is much more stable than P/Invoking IFileOpenDialog.
    Returns: (selected_path, error_message)
    """
    
    # Handle initial directory
    if initial_dir and os.path.exists(initial_dir):
        safe_initial = initial_dir.replace("'", "''") 
        initial_dir_str = f"'{safe_initial}'"
    else:
        initial_dir_str = "$null"

    script = f"""
    $f = New-Object System.Windows.Forms.FolderBrowserDialog
    $f.Description = "{title}"
    $f.ShowNewFolderButton = $true
    
    $initialDir = {initial_dir_str}
    if ($initialDir) {{
        $f.SelectedPath = $initialDir
    }}
    
    if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{
        Write-Output $f.SelectedPath
    }}
    """
    
    stdout, stderr = _run_powershell_script(script)
    
    if stderr:
        return None, stderr
    return stdout if stdout else None, None

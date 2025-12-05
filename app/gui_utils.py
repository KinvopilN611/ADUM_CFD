import subprocess
import os

def _run_powershell_script(script):
    """
    Helper to run a PowerShell command and capture output.
    Returns (output_string, error_string)
    """
    # Use -Command - to read from stdin to avoid argument escaping hell
    # or just pass the command string if it's simple enough.
    # We'll use encoded command or just a carefully constructed string.
    # Since we need to use multiline/complex objects, we'll try passing the script as a single argument.
    
    # Wrap in try/catch for robust execution
    wrapped_script = f"""
    try {{
        Add-Type -AssemblyName System.Windows.Forms
        {script}
    }} catch {{
        Write-Error $_
    }}
    """
    
    try:
        # We use a high timeout because the user needs time to pick a file
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", wrapped_script],
            capture_output=True,
            text=True,
            timeout=300 # 5 minutes timeout for user to pick file
        )
        return result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired:
        return "", "Timeout: Dialog was open for too long."
    except Exception as e:
        return "", str(e)

def pick_file(title="Select File", file_types=None):
    """
    Opens a native file picker dialog using PowerShell.
    Returns: (selected_path, error_message)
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
    
    script = f"""
    $f = New-Object System.Windows.Forms.OpenFileDialog
    $f.Title = "{title}"
    $f.Filter = "{filter_str}"
    $f.InitialDirectory = [System.Environment]::GetFolderPath('MyDocuments')
    
    if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{
        $f.FileName
    }}
    """
    
    stdout, stderr = _run_powershell_script(script)
    
    if stderr:
        return None, stderr
    return stdout if stdout else None, None

def pick_folder(title="Select Folder"):
    """
    Opens a native folder picker dialog using PowerShell.
    Returns: (selected_path, error_message)
    """
    script = f"""
    $f = New-Object System.Windows.Forms.FolderBrowserDialog
    $f.Description = "{title}"
    $f.ShowNewFolderButton = $true
    $f.SelectedPath = [System.Environment]::GetFolderPath('MyDocuments')
    
    if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {{
        $f.SelectedPath
    }}
    """
    
    stdout, stderr = _run_powershell_script(script)
    
    if stderr:
        return None, stderr
    return stdout if stdout else None, None

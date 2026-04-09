import subprocess
import os

def _run_powershell_script(script):
    """
    Helper to run a PowerShell command and capture output.
    Returns (output_string, error_string)
    """
<<<<<<< HEAD
=======
    # Use -Command - to read from stdin to avoid argument escaping hell
    # or just pass the command string if it's simple enough.
    # We'll use encoded command or just a carefully constructed string.
    # Since we need to use multiline/complex objects, we'll try passing the script as a single argument.
    
>>>>>>> 165b3bb337f7b527ffe7eff311f52b5f37ab6252
    # Wrap in try/catch for robust execution
    wrapped_script = f"""
    try {{
        Add-Type -AssemblyName System.Windows.Forms
        {script}
    }} catch {{
        Write-Error $_
    }}
    """
    
<<<<<<< HEAD
    # Hide the console window
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE

=======
>>>>>>> 165b3bb337f7b527ffe7eff311f52b5f37ab6252
    try:
        # We use a high timeout because the user needs time to pick a file
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", wrapped_script],
            capture_output=True,
            text=True,
<<<<<<< HEAD
            timeout=300, # 5 minutes timeout for user to pick file
            startupinfo=startupinfo
=======
            timeout=300 # 5 minutes timeout for user to pick file
>>>>>>> 165b3bb337f7b527ffe7eff311f52b5f37ab6252
        )
        return result.stdout.strip(), result.stderr.strip()
    except subprocess.TimeoutExpired:
        return "", "Timeout: Dialog was open for too long."
    except Exception as e:
        return "", str(e)

<<<<<<< HEAD
def pick_file(title="Select File", file_types=None, multiple=False, initial_dir=None):
    """
    Opens a native file picker dialog using PowerShell.
    Returns: (selected_path(s), error_message)
    If multiple is True, returns a list of paths.
=======
def pick_file(title="Select File", file_types=None):
    """
    Opens a native file picker dialog using PowerShell.
    Returns: (selected_path, error_message)
>>>>>>> 165b3bb337f7b527ffe7eff311f52b5f37ab6252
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
<<<<<<< HEAD
    multiselect_str = "$true" if multiple else "$false"
    
    # Handle initial directory
    if initial_dir and os.path.exists(initial_dir):
        # Escape backslashes for PowerShell string
        initial_dir_str = f"'{initial_dir}'" 
    else:
        initial_dir_str = "[System.Environment]::GetFolderPath('MyDocuments')"

    # Explicitly iterate to ensure consistent output format
=======
    
>>>>>>> 165b3bb337f7b527ffe7eff311f52b5f37ab6252
    script = f"""
    $f = New-Object System.Windows.Forms.OpenFileDialog
    $f.Title = "{title}"
    $f.Filter = "{filter_str}"
<<<<<<< HEAD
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
=======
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
    Opens a native folder picker dialog using PowerShell with C# injection for modern style.
    Returns: (selected_path, error_message)
    """
    # Powershell script to use IFileOpenDialog via C# reflection
    # This gives the modern "Vista/Win7+" style folder picker instead of the old TreeView
    
    script = f"""
    $code = @'
    using System;
    using System.Runtime.InteropServices;
    using System.Windows.Forms;

    namespace FolderBrowser {{
        [ComImport, Guid("DC1C5A9C-E88A-4dde-A5A1-60F82A20AEF7")]
        class FileOpenDialog {{ }}

        [ComImport, Guid("d57c7288-d4ad-4768-be02-9d969532d960"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        interface IFileOpenDialog
        {{
            [PreserveSig] int Show(IntPtr parent);
            void SetFileTypes(); 
            void SetFileTypeIndex(uint iFileType);
            void GetFileTypeIndex(out uint piFileType);
            void Advise(); 
            void Unadvise();
            void SetOptions(uint fos);
            void GetOptions(out uint fos);
            void SetDefaultFolder(IShellItem psi);
            void SetFolder(IShellItem psi);
            void GetFolder(out IShellItem ppsi);
            void GetCurrentSelection(out IShellItem ppsi);
            void SetFileName([MarshalAs(UnmanagedType.LPWStr)] string pszName);
            void GetFileName([MarshalAs(UnmanagedType.LPWStr)] out string pszName);
            void SetTitle([MarshalAs(UnmanagedType.LPWStr)] string pszTitle);
            void SetOkButtonLabel([MarshalAs(UnmanagedType.LPWStr)] string pszText);
            void SetFileNameLabel([MarshalAs(UnmanagedType.LPWStr)] string pszLabel);
            void GetResult(out IShellItem ppsi);
            void AddPlace(IShellItem psi, int fdap);
            void SetDefaultExtension([MarshalAs(UnmanagedType.LPWStr)] string pszDefaultExtension);
            void Close(int hr);
            void SetClientGuid();
            void ClearClientData();
            void SetFilter(IntPtr pFilter);
        }}

        [ComImport, Guid("43826d1e-e718-42ee-bc55-a1e261c37bfe"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
        interface IShellItem
        {{
            void BindToHandler(IntPtr pbc, [MarshalAs(UnmanagedType.LPStruct)] Guid bhid, [MarshalAs(UnmanagedType.LPStruct)] Guid riid, out IntPtr ppv);
            void GetParent(out IShellItem ppsi);
            void GetDisplayName(uint sigdnName, [MarshalAs(UnmanagedType.LPWStr)] out string ppszName);
            void GetAttributes(uint sfgaoMask, out uint psfgaoAttribs);
            void Compare(IShellItem psi, uint hint, out int piOrder);
        }}

        public class Dialog
        {{
            public static string Show(string title)
            {{
                var dialog = new FileOpenDialog();
                var openDialog = (IFileOpenDialog)dialog;
                
                // FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM
                uint options;
                openDialog.GetOptions(out options);
                options |= 0x00000020 | 0x00000040; 
                openDialog.SetOptions(options);
                
                if (!string.IsNullOrEmpty(title)) {{
                    openDialog.SetTitle(title);
                }}

                IntPtr parentHandle = System.Diagnostics.Process.GetCurrentProcess().MainWindowHandle;
                
                int hr = openDialog.Show(parentHandle);
                
                if (hr == 0) // S_OK
                {{
                    IShellItem result;
                    openDialog.GetResult(out result);
                    string path;
                    result.GetDisplayName(0x80058000, out path); // SIGDN_FILESYSPATH
                    return path;
                }}
                
                return null;
            }}
        }}
    }}
'@

    try {{
        Add-Type -TypeDefinition $code -Language CSharp -ReferencedAssemblies System.Windows.Forms
        $path = [FolderBrowser.Dialog]::Show("{title}")
        if ($path) {{
            Write-Output $path
        }}
    }} catch {{
        Write-Error $_
>>>>>>> 165b3bb337f7b527ffe7eff311f52b5f37ab6252
    }}
    """
    
    stdout, stderr = _run_powershell_script(script)
    
    if stderr:
        return None, stderr
    return stdout if stdout else None, None

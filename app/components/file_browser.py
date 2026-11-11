import streamlit as st
import os
from pathlib import Path

def file_browser(title="File Browser", key_prefix="fb", type="file", file_types=None, default_path=None):
    """
    Renders a file/folder browser in Streamlit.
    
    Args:
        title (str): Title of the expander/section.
        key_prefix (str): Unique key prefix for widget state.
        type (str): 'file' or 'folder'
        file_types (list): List of extensions for files (e.g. ['.cas', '.h5']). None for all.
        default_path (str): Starting directory.
        
    Returns:
        str or None: Selected path if confirmed, else None.
    """
    
    # Initialize State for this specific browser instance
    current_dir_key = f"{key_prefix}_cwd"
    selected_item_key = f"{key_prefix}_selected"
    
    if current_dir_key not in st.session_state:
        # Default to provided path or user's home/documents if invalid
        start_dir = default_path if default_path and os.path.exists(default_path) else os.path.expanduser("~")
        if os.path.isfile(start_dir):
            start_dir = os.path.dirname(start_dir)
        st.session_state[current_dir_key] = start_dir
        
    current_dir = st.session_state[current_dir_key]
    
    # UI Layout
    # Use an expander that stays open if we are browsing? 
    # Or just a container. Let's use a container with a border header.
    
    # UI Layout: Compact Mode
    
    # 1. Path Display / Manual Entry
    # Allow user to type path directly for speed
    new_path = st.text_input("Path", value=current_dir, key=f"{key_prefix}_path_input")
    if new_path != current_dir:
        if os.path.exists(new_path) and os.path.isdir(new_path):
            st.session_state[current_dir_key] = new_path
            st.rerun()
        else:
            st.error("Invalid Directory")

    try:
        items = os.listdir(current_dir)
        # Separate items
        folders = [d for d in items if os.path.isdir(os.path.join(current_dir, d))]
        folders.sort()
        folders.insert(0, ".. (Up One Level)")
        
        files = [f for f in items if os.path.isfile(os.path.join(current_dir, f))]
        
        # Filter files
        if type == 'file' and file_types:
             files = [f for f in files if any(f.endswith(ext) for ext in file_types)]
        files.sort()
        
    except Exception as e:
        st.error(f"Error reading directory: {e}")
        folders = [".. (Up One Level)"]
        files = []

    # 2. Navigation (Selectbox)
    # Use callback to ensure state updates reliably before rerun
    nav_key = f"{key_prefix}_nav_box_{current_dir}"

    def on_nav_change():
        selection = st.session_state[nav_key]
        if selection and selection != "":
            if selection == ".. (Up One Level)":
                 new_target = os.path.dirname(current_dir)
            else:
                 new_target = os.path.join(current_dir, selection)
            
            if new_target != current_dir:
                st.session_state[current_dir_key] = new_target
                # No manual rerun needed in callback, Streamlit handles it
    
    # We default index to 0 ("") because key changes every time current_dir changes
    st.selectbox(
        "Go over to Folder...", 
        [""] + folders, 
        index=0, 
        key=nav_key, 
        on_change=on_nav_change
    )
            
    # 3. Selection
    selected_path = None
    
    if type == 'folder':
        st.caption("Click to select current folder")
        if st.button(f"Select Current Folder", key=f"{key_prefix}_confirm_folder"):
            return current_dir
            
    else: # File mode
        if not files:
            st.caption("No files found.")
        else:
            target_file = st.selectbox("Select File", files, key=f"{key_prefix}_file_box")
            if st.button("Confirm Selection", key=f"{key_prefix}_confirm_file"):
                return os.path.join(current_dir, target_file)

    return None

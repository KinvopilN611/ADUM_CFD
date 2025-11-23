echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\tell.exe" DESKTOP-O8PBIM3 56964 CLEANUP_EXITING
timeout /t 1
"D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 30688) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 10680) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 2232) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 29960) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 26300) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 25568)
del "C:\Users\Uporabnik\Documents\ADUM\Code\cleanup-fluent-DESKTOP-O8PBIM3-26300.bat"

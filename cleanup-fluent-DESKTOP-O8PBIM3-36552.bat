echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\tell.exe" DESKTOP-O8PBIM3 59533 CLEANUP_EXITING
timeout /t 1
"D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 27372) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 35624) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 18444) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 26904) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 36552) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 34652)
del "C:\Users\Uporabnik\Documents\ADUM\Code\cleanup-fluent-DESKTOP-O8PBIM3-36552.bat"

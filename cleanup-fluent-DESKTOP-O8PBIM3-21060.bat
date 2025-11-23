echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\tell.exe" DESKTOP-O8PBIM3 53653 CLEANUP_EXITING
timeout /t 1
"D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 30264) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 27840) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 27772) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 30648) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 21060) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 28808)
del "C:\Users\Uporabnik\Documents\ADUM\Code\cleanup-fluent-DESKTOP-O8PBIM3-21060.bat"

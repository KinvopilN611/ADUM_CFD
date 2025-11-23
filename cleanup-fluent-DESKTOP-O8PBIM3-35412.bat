echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\tell.exe" DESKTOP-O8PBIM3 64581 CLEANUP_EXITING
timeout /t 1
"D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 21844) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 20908) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 13900) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 32332) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 35412) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 29424)
del "C:\Users\Uporabnik\Documents\ADUM\Code\cleanup-fluent-DESKTOP-O8PBIM3-35412.bat"

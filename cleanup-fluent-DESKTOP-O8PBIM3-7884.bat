echo off
set LOCALHOST=%COMPUTERNAME%
set KILL_CMD="D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent/ntbin/win64/winkill.exe"

start "tell.exe" /B "D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\tell.exe" DESKTOP-O8PBIM3 57380 CLEANUP_EXITING
timeout /t 1
"D:\Programi\ANSYS Inc\ANSYS Student\v252\fluent\ntbin\win64\kill.exe" tell.exe
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 7964) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 33996) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 10360) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 36212) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 7884) 
if /i "%LOCALHOST%"=="DESKTOP-O8PBIM3" (%KILL_CMD% 9852)
del "C:\Users\Uporabnik\Documents\ADUM\Code\cleanup-fluent-DESKTOP-O8PBIM3-7884.bat"

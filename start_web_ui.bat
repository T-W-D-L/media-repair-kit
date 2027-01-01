@echo off
chcp 65001 >nul
title media-repair-kit 地端網頁版
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
cd /d "%~dp0"

netstat -ano | findstr ":8765 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
    echo 偵測到伺服器已在執行中，正在開啟瀏覽器...
    start "" "http://127.0.0.1:8765"
    timeout /t 2 /nobreak >nul
    exit /b 0
)

echo 正在啟動 media-repair-kit 地端網頁伺服器...
echo 請勿關閉此視窗，關閉視窗即停止伺服器。
echo.
start "" /b cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8765"
uv run mediarepair web --host 127.0.0.1 --port 8765
pause

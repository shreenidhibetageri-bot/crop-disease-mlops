# CropAI demo launcher.
# Usage (from the project folder):
#   powershell -ExecutionPolicy Bypass -File .\start_demo.ps1            # new model (v1)
#   powershell -ExecutionPolicy Bypass -File .\start_demo.ps1 -Model v0  # old model (v0)
# It opens two PowerShell windows (the API on port 8000 and the web pages on port 5500),
# waits until the API answers, then opens the login page. If the API crashes or does not answer
# within 90 seconds it is killed and started again, up to 3 attempts.
# Stop everything with stop_demo.ps1.
param(
    [ValidateSet('v0', 'v1')]
    [string]$Model = 'v1'
)

$py          = 'C:\Users\shree\AppData\Local\Programs\Python\Python310\python.exe'
$root        = $PSScriptRoot
$maxAttempts = 3
$waitSeconds = 90
$log         = Join-Path $env:TEMP 'cropai_api_start.log'

if (-not (Test-Path $py)) { Write-Host "Python not found at $py" -ForegroundColor Red; exit 1 }

# 0. Free memory. Loading the models needs several GB; with too little RAM the API can crash while starting.
$os = Get-CimInstance Win32_OperatingSystem
$freeGb = [math]::Round($os.FreePhysicalMemory / 1MB, 1)
Write-Host "Free RAM: $freeGb GB"
if ($freeGb -lt 4) {
    Write-Host 'WARNING: less than 4 GB of free RAM. The API may crash while loading the model.' -ForegroundColor Yellow
    Write-Host '         Close Edge/Chrome tabs and other programs (restart VS Code if it uses a lot), then try again.' -ForegroundColor Yellow
}

# 1. Both ports must be free. If not, say what holds them and stop (nothing is killed here).
$busy = $false
foreach ($port in 8000, 5500) {
    $held = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue
    foreach ($c in $held) {
        $busy = $true
        $p = Get-CimInstance Win32_Process -Filter "ProcessId=$($c.OwningProcess)"
        $what = if ($p) { ($p.CommandLine -replace '\s+', ' ') } else { 'unknown process' }
        if ($what.Length -gt 110) { $what = $what.Substring(0, 110) + '...' }
        Write-Host "Port $port is already in use by process $($c.OwningProcess): $what" -ForegroundColor Yellow
    }
}
if ($busy) {
    Write-Host 'Run .\stop_demo.ps1 first, or close that program, then start again.' -ForegroundColor Yellow
    exit 1
}

# 2. The web pages (frontend folder), in their own window. Started once.
$webCmd = "`$host.UI.RawUI.WindowTitle = 'CropAI pages - port 5500'; Set-Location '$root'; " +
          "& '$py' -m http.server 5500 --bind 127.0.0.1 --directory frontend"
Start-Process powershell -ArgumentList '-NoExit', '-NoProfile', '-Command', $webCmd | Out-Null

# 3. The API, in its own window. MODEL_VERSION picks v0 or v1. PYTHONUTF8 stops a startup crash on emoji output.
#    cmd.exe merges the API's error output into the normal output so that it is shown and also saved to $log.
$inner  = "$py -m uvicorn api.main:app --host 127.0.0.1 --port 8000 2>&1"
$apiCmd = "`$host.UI.RawUI.WindowTitle = 'CropAI API ($Model) - port 8000'; Set-Location '$root'; " +
          "`$env:PYTHONUTF8 = '1'; `$env:MODEL_VERSION = '$Model'; " +
          "& cmd.exe /c '$inner' | Tee-Object -FilePath '$log'; exit `$LASTEXITCODE"

function Stop-ApiAttempt($proc) {
    # kills the API window and everything it started (the python server)
    if ($proc -and -not $proc.HasExited) { & taskkill.exe /PID $proc.Id /T /F 2>&1 | Out-Null }
    Get-NetTCPConnection -State Listen -LocalPort 8000 -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Seconds 3
}

$ready = $false
for ($attempt = 1; $attempt -le $maxAttempts -and -not $ready; $attempt++) {
    Write-Host "Starting the API with model $Model (attempt $attempt of $maxAttempts) ..."
    $api = Start-Process powershell -ArgumentList '-NoExit', '-NoProfile', '-Command', $apiCmd -PassThru
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $why = ''
    while ($true) {
        if ($api.HasExited) { $why = "the API process exited (code $($api.ExitCode))"; break }
        $answer = & curl.exe -s -m 2 http://localhost:8000/health
        if ($answer -match '"status"\s*:\s*"ok"') { $ready = $true; break }
        if ($sw.Elapsed.TotalSeconds -ge $waitSeconds) { $why = "no answer from /health after $waitSeconds seconds"; break }
        Start-Sleep -Seconds 2
    }
    if ($ready) { Write-Host ("API ready after {0:N0} s." -f $sw.Elapsed.TotalSeconds) -ForegroundColor Green; break }
    Write-Host "Attempt $attempt failed: $why." -ForegroundColor Yellow
    Stop-ApiAttempt $api
}

if (-not $ready) {
    # leave nothing half-running
    Get-NetTCPConnection -State Listen -LocalPort 5500 -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
    Write-Host ''
    Write-Host "The API did not start after $maxAttempts attempts. The pages server was stopped too." -ForegroundColor Red
    Write-Host 'Most likely causes: too little free RAM or free space on C:, or an error in the API itself.' -ForegroundColor Red
    Write-Host "  1. Close Edge/Chrome and other programs, restart VS Code, and run this script again."
    Write-Host "  2. Look at the end of the API output: $log"
    exit 1
}

# 4. Open the login page.
Start-Process 'http://localhost:5500/login.html'
Write-Host 'Opened http://localhost:5500/login.html'
Write-Host 'To stop: .\stop_demo.ps1'

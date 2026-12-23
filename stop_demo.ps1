# Stops only the programs that are listening on ports 8000 (API) and 5500 (web pages).
# Usage: powershell -ExecutionPolicy Bypass -File .\stop_demo.ps1
$stoppedAny = $false
foreach ($port in 8000, 5500) {
    $ids = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue |
           Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($id in $ids) {
        $p = Get-Process -Id $id -ErrorAction SilentlyContinue
        $name = if ($p) { $p.ProcessName } else { 'unknown' }
        Stop-Process -Id $id -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped $name (process $id) on port $port"
        $stoppedAny = $true
    }
}
if (-not $stoppedAny) { Write-Host 'Nothing was listening on ports 8000 or 5500.' }
Start-Sleep -Seconds 2
$left = Get-NetTCPConnection -State Listen -LocalPort 8000, 5500 -ErrorAction SilentlyContinue
if ($left) { Write-Host 'Warning: something is still listening on port(s):' ($left.LocalPort -join ', ') -ForegroundColor Yellow }
else { Write-Host 'Ports 8000 and 5500 are free.' -ForegroundColor Green }
Write-Host 'The two PowerShell windows can now be closed.'

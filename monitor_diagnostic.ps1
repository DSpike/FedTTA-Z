# Monitor diagnostic output from the running process
# Run this script to watch for diagnostic output

$logFile = "run_with_diagnostic.log"
$checkInterval = 30  # seconds

Write-Host "Monitoring $logFile for diagnostic output..." -ForegroundColor Green
Write-Host "Press Ctrl+C to stop monitoring`n" -ForegroundColor Yellow

while ($true) {
    if (Test-Path $logFile) {
        $content = Get-Content $logFile -Raw -ErrorAction SilentlyContinue
        
        # Check for diagnostic output
        if ($content -match "DISTANCE-BASED CLASSIFICATION DIAGNOSTIC") {
            Write-Host "`n✅ DIAGNOSTIC OUTPUT FOUND!`n" -ForegroundColor Green
            
            # Extract diagnostic section
            $lines = Get-Content $logFile
            $inDiagnostic = $false
            $diagnosticLines = @()
            
            foreach ($line in $lines) {
                if ($line -match "DISTANCE-BASED CLASSIFICATION DIAGNOSTIC") {
                    $inDiagnostic = $true
                    $diagnosticLines += $line
                }
                elseif ($inDiagnostic) {
                    if ($line -match "^\s{3,}" -or $line -match "closer to|classification accuracy|Mean distances|CRITICAL|Distance-based") {
                        $diagnosticLines += $line
                    }
                    elseif ($line.Trim() -ne "" -and $line -notmatch "^\s{3,}") {
                        # End of diagnostic section
                        break
                    }
                }
            }
            
            Write-Host ($diagnosticLines -join "`n") -ForegroundColor Cyan
            Write-Host "`n✅ Diagnostic output captured!" -ForegroundColor Green
            break
        }
        elseif ($content -match "Base Model Results|ROC AUC|AUC-PR") {
            Write-Host "Evaluation phase detected, waiting for diagnostic..." -ForegroundColor Yellow
        }
        else {
            $size = (Get-Item $logFile).Length
            Write-Host "Waiting... (Log size: $([math]::Round($size/1KB, 2)) KB)" -ForegroundColor Gray
        }
    }
    else {
        Write-Host "Log file not found, waiting..." -ForegroundColor Yellow
    }
    
    Start-Sleep -Seconds $checkInterval
}


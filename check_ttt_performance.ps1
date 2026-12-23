# Quick script to check TTT performance results

$logFile = "test_ttt_stratified_support_fix.log"

if (Test-Path $logFile) {
    Write-Output "=== TTT PERFORMANCE CHECK ==="
    Write-Output ""
    
    Write-Output "1. TTT SUPPORT SET (Check if stratified):"
    Get-Content $logFile | Select-String -Pattern "TTT.*Support.*Set|TTT.*Stratified|TTT.*support set" -CaseSensitive:$false | Select-Object -Last 5
    Write-Output ""
    
    Write-Output "2. EMBEDDING QUALITY:"
    Get-Content $logFile | Select-String -Pattern "Attack samples.*closer to Attack proto|Normal samples.*closer to Normal proto" | Select-Object -Last 2
    Write-Output ""
    
    Write-Output "3. ZERO-DAY DETECTION (KEY METRIC):"
    Get-Content $logFile | Select-String -Pattern "Zero-Day.*Detection|zero-day.*recall.*0\.|DEBUG.*MODEL.*zero-day" -CaseSensitive:$false | Select-Object -Last 8
    Write-Output ""
    
    Write-Output "4. TTT MODEL METRICS:"
    Get-Content $logFile | Select-String -Pattern "TTT.*ROC.*0\.|TTT.*AUC-PR.*0\.|TTT.*F1.*0\." | Select-Object -Last 5
    Write-Output ""
    
    Write-Output "5. BASE MODEL METRICS (for comparison):"
    Get-Content $logFile | Select-String -Pattern "Base.*ROC.*0\.|Base.*AUC-PR.*0\.|DEBUG BASE MODEL.*zero-day" | Select-Object -Last 5
    
    Write-Output ""
    Write-Output "=== QUICK SUMMARY ==="
    $baseZDR = Get-Content $logFile | Select-String -Pattern "DEBUG BASE MODEL.*zero-day.*recall=0\." | Select-Object -Last 1
    $tttZDR = Get-Content $logFile | Select-String -Pattern "DEBUG TTT MODEL.*zero-day.*recall=0\." | Select-Object -Last 1
    
    if ($baseZDR) { 
        Write-Output "Base Zero-Day Recall: $baseZDR"
    }
    if ($tttZDR) {
        Write-Output "TTT Zero-Day Recall: $tttZDR"
    }
    
} else {
    Write-Output "Log file not found: $logFile"
}


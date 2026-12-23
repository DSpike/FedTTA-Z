# Script to extract key performance metrics from log file

$logFile = "test_ttt_focal_loss_fix.log"

if (Test-Path $logFile) {
    Write-Output "=== PERFORMANCE METRICS EXTRACTION ==="
    Write-Output ""
    
    # 1. Embedding Quality
    Write-Output "1. EMBEDDING QUALITY:"
    Get-Content $logFile | Select-String -Pattern "closer to.*proto|Attack samples.*closer|Normal samples.*closer|DISTANCE-BASED" | Select-Object -Last 10
    Write-Output ""
    
    # 2. Base Model Performance
    Write-Output "2. BASE MODEL PERFORMANCE:"
    Get-Content $logFile | Select-String -Pattern "Base.*ROC|Base.*AUC|Base.*Recall|Base.*F1|Base Model Results" | Select-Object -Last 15
    Write-Output ""
    
    # 3. TTT Model Performance
    Write-Output "3. TTT MODEL PERFORMANCE:"
    Get-Content $logFile | Select-String -Pattern "TTT.*ROC|TTT.*AUC|TTT.*Recall|TTT.*F1|TTT Model Results" | Select-Object -Last 15
    Write-Output ""
    
    # 4. Zero-Day Detection
    Write-Output "4. ZERO-DAY DETECTION:"
    Get-Content $logFile | Select-String -Pattern "Zero-Day.*Detection|Zero-Day.*Recall|Zero-Day.*Precision|zero-day.*recall" | Select-Object -Last 10
    Write-Output ""
    
    # 5. Stratified Support Set
    Write-Output "5. STRATIFIED SUPPORT SET:"
    Get-Content $logFile | Select-String -Pattern "Stratified support set|Oversampled rare attack" | Select-Object -Last 5
    Write-Output ""
    
    # 6. Overall Performance Summary
    Write-Output "6. OVERALL PERFORMANCE SUMMARY:"
    Get-Content $logFile | Select-String -Pattern "Overall Performance|Overall.*Accuracy|Overall.*Recall|Overall.*F1" | Select-Object -Last 10
    Write-Output ""
    
    # 7. Comparison Table
    Write-Output "7. KEY METRICS FOR COMPARISON:"
    Write-Output "   (Extracting specific values...)"
    $baseROC = Get-Content $logFile | Select-String -Pattern "Base.*ROC.*0\." | Select-Object -Last 1
    $tttROC = Get-Content $logFile | Select-String -Pattern "TTT.*ROC.*0\." | Select-Object -Last 1
    $baseRecall = Get-Content $logFile | Select-String -Pattern "Base.*Recall.*0\." | Select-Object -Last 1
    $tttRecall = Get-Content $logFile | Select-String -Pattern "TTT.*Recall.*0\." | Select-Object -Last 1
    $embedding = Get-Content $logFile | Select-String -Pattern "Attack samples.*closer to Attack proto" | Select-Object -Last 1
    
    if ($baseROC) { Write-Output "   Base ROC-AUC: $baseROC" }
    if ($tttROC) { Write-Output "   TTT ROC-AUC: $tttROC" }
    if ($baseRecall) { Write-Output "   Base Recall: $baseRecall" }
    if ($tttRecall) { Write-Output "   TTT Recall: $tttRecall" }
    if ($embedding) { Write-Output "   Embedding Quality: $embedding" }
    
} else {
    Write-Output "Log file not found: $logFile"
}


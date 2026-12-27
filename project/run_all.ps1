param([string]$Heart = '', [string]$Logs = '', [int]$Seed = 1322)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $heartArg = @(); $logArg = @()
    if ($Heart) { $heartArg = @('--heart', $Heart) }
    if ($Logs) { $logArg = @('--logs', $Logs) }
    python -X utf8 src/test_agent.py
    if ($LASTEXITCODE -ne 0) { throw 'Regression tests failed' }
    python -X utf8 src/evaluate.py --seed $Seed @heartArg
    if ($LASTEXITCODE -ne 0) { throw 'Benchmark failed' }
    python -X utf8 src/real_cases.py @heartArg @logArg
    if ($LASTEXITCODE -ne 0) { throw 'Real-case scan failed' }
    python -X utf8 src/agent.py --input .work/benchmark/files/dirty_00.csv --out .work/demo
    if ($LASTEXITCODE -ne 0) { throw 'Demo failed' }
    Write-Host 'Completed. See results/ and .work/demo/report.html.'
} finally { Pop-Location }

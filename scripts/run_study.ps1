[CmdletBinding()]
param(
    [switch]$FinalizeOnly
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
$trainingPython = '.venv/Scripts/python.exe'
$exportPython = 'artifacts/.venv-export/Scripts/python.exe'
$study = 'artifacts/feature_study'
$bundle = "$study/export"

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable exited with status $LASTEXITCODE. Arguments: $($Arguments -join ' ')"
    }
}

if (-not $FinalizeOnly) {
    New-Item -ItemType Directory -Force $study | Out-Null
    Invoke-Checked $trainingPython @('-m', 'pytest', '-q', "--junitxml=$study/feature-unit-tests.xml")
    Invoke-Checked $trainingPython @('-m', 'kazus8.prepare')
    Invoke-Checked $trainingPython @('-m', 'kazus8.plots')
    Invoke-Checked $trainingPython @('-m', 'kazus8.quality')
    Invoke-Checked $trainingPython @('-m', 'kazus8.bulgaria')
    Invoke-Checked $trainingPython @('-m', 'kazus8.svm_study')
    Invoke-Checked $trainingPython @('-m', 'kazus8.cnn_study')
}
Invoke-Checked $trainingPython @('-m', 'kazus8.directional')
Invoke-Checked $trainingPython @('-m', 'kazus8.audit', 'fixtures')
Invoke-Checked $exportPython @('-m', 'kazus8.tf_export', $bundle)
Invoke-Checked 'npm.cmd' @('test', '--', $bundle)
Invoke-Checked $trainingPython @('-m', 'kazus8.audit', 'audit')
Invoke-Checked $trainingPython @('-m', 'kazus8.result_plots')
Invoke-Checked $trainingPython @('-m', 'kazus8.package')
Invoke-Checked $trainingPython @('-m', 'kazus8.report')
Invoke-Checked $trainingPython @('-m', 'ipykernel', 'install', '--prefix', '.venv', '--name', 'kazus8', '--display-name', 'Python (Kazus 8 .venv)')
$notebook = 'assignment/kazus_8_landscape_human_impact_map.ipynb'
$sourceHash = (Get-FileHash -LiteralPath $notebook -Algorithm SHA256).Hash
Invoke-Checked $trainingPython @(
    '-m', 'nbconvert', '--to', 'notebook', '--execute',
    '--ExecutePreprocessor.kernel_name=kazus8', '--ExecutePreprocessor.timeout=300',
    '--output', 'kazus_8_landscape_human_impact_map.executed.ipynb',
    '--output-dir', $study, $notebook
)

Invoke-Checked $trainingPython @('-m', 'kazus8.verify')
if ((Get-FileHash -LiteralPath $notebook -Algorithm SHA256).Hash -eq $sourceHash) {
    Copy-Item -LiteralPath "$study/kazus_8_landscape_human_impact_map.executed.ipynb" -Destination $notebook
}
Invoke-Checked $trainingPython @('-m', 'kazus8.report')

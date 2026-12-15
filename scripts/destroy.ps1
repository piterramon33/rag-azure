<#
.SYNOPSIS
    Deletes everything deploy.ps1 created by deleting the resource group.

.DESCRIPTION
    All rag-azure resources live in a single resource group, so one delete removes
    the search service, the storage account, the registry, the Container App, its
    environment and the logs. Nothing here is soft-deleted in a way that keeps
    billing, so there is no purge step.

    Works on Windows PowerShell 5.1 and PowerShell 7.

.EXAMPLE
    .\scripts\destroy.ps1

.EXAMPLE
    .\scripts\destroy.ps1 -ResourceGroup rg-rag-azure -Force -NoWait
#>
[CmdletBinding()]
param(
    [string]$ResourceGroup = "rg-rag-azure",
    [switch]$Force,
    [switch]$NoWait
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

if (-not (Get-Command az -ErrorAction SilentlyContinue)) {
    throw "Azure CLI not found. Install it from https://aka.ms/installazurecliwindows and run 'az login'."
}

$exists = & az group exists --name $ResourceGroup
if ($LASTEXITCODE -ne 0) { throw "az group exists failed. Are you logged in? Run 'az login'." }
if ("$exists".Trim() -ne "true") {
    Write-Host "Resource group $ResourceGroup does not exist. Nothing to delete."
    exit 0
}

$subscription = & az account show --query name --output tsv
if ($LASTEXITCODE -ne 0) { throw "az account show failed." }

Write-Host "Subscription:   $subscription"
Write-Host "Resource group: $ResourceGroup"
Write-Host "Resources that will be deleted:"
& az resource list --resource-group $ResourceGroup --query "[].{name:name, type:type}" --output table
if ($LASTEXITCODE -ne 0) { throw "az resource list failed." }

if (-not $Force) {
    $answer = Read-Host "Type the resource group name to confirm"
    if ($answer -ne $ResourceGroup) {
        Write-Host "Cancelled. Nothing was deleted."
        exit 1
    }
}

$arguments = @("group", "delete", "--name", $ResourceGroup, "--yes")
if ($NoWait) { $arguments += "--no-wait" }

Write-Host "Deleting $ResourceGroup ..."
& az @arguments
if ($LASTEXITCODE -ne 0) { throw "az group delete failed with exit code $LASTEXITCODE" }

$repoRoot = Split-Path -Parent $PSScriptRoot
foreach ($suffix in @("adminkey", "querykey")) {
    $keyFile = Join-Path (Join-Path $repoRoot ".deploy") "$ResourceGroup.$suffix"
    if (Test-Path $keyFile) { Remove-Item -Path $keyFile -Force }
}

if ($NoWait) {
    Write-Host "Deletion started. Check progress with: az group exists --name $ResourceGroup"
}
else {
    Write-Host "Deleted. Nothing from rag-azure is left running." -ForegroundColor Green
}

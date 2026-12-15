<#
.SYNOPSIS
    Deploys rag-azure to Azure: AI Search (free tier), Storage and Container Apps (scale to zero).

.DESCRIPTION
    1. Creates the resource group.
    2. Deploys infra/main.bicep without the app (search, storage, registry, environment).
    3. Builds the image in the cloud with "az acr build" (no local Docker needed).
    4. Deploys again with the image, which creates the Container App.
    5. Uploads the documents to the blob container and calls POST /ingest.

    Model keys are read from environment variables, never from arguments, so they
    do not end up in your shell history:
        $env:AZURE_OPENAI_API_KEY   when -ModelProvider azure_openai
        $env:OPENROUTER_API_KEY     when -ModelProvider openrouter

    Works on Windows PowerShell 5.1 and PowerShell 7. Requires the Azure CLI and "az login".

.EXAMPLE
    .\scripts\deploy.ps1
    Cheapest setup: local embeddings and extractive answers, no model account.

.EXAMPLE
    $env:AZURE_OPENAI_API_KEY = "<key>"
    .\scripts\deploy.ps1 -ModelProvider azure_openai -AzureOpenAiEndpoint https://my-aoai.openai.azure.com

.EXAMPLE
    .\scripts\deploy.ps1 -Image ghcr.io/someone/rag-azure:latest
    Uses a public image and skips the Container Registry (and its monthly cost).
#>
[CmdletBinding()]
param(
    [string]$ResourceGroup = "rg-rag-azure",
    [string]$Location = "westeurope",
    [ValidatePattern("^[a-z][a-z0-9]{2,9}$")]
    [string]$NamePrefix = "ragazure",
    [ValidateSet("local", "azure_openai", "openrouter")]
    [string]$ModelProvider = "local",
    [ValidateSet("", "local", "azure_openai", "openrouter")]
    [string]$EmbeddingProvider = "",
    [string]$AzureOpenAiEndpoint = "",
    [string]$AzureOpenAiChatDeployment = "gpt-4o-mini",
    [string]$AzureOpenAiEmbeddingDeployment = "text-embedding-3-small",
    [string]$Image = "",
    [ValidateRange(0, 100000)]
    [int]$QueryRateLimitPerMinute = 30,
    [string]$DocsPath = "",
    [switch]$SkipIngest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
# Windows PowerShell 5.1 may default to TLS 1.0, which Azure endpoints reject.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Template = Join-Path $RepoRoot "infra\main.bicep"
if ($DocsPath -eq "") { $DocsPath = Join-Path $RepoRoot "sample_docs" }

function Invoke-Az {
    # Runs the Azure CLI and stops the script if it fails. Returns stdout as one string.
    param([Parameter(Mandatory = $true)][string[]]$Arguments)
    $output = & az @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "az $($Arguments[0]) $($Arguments[1]) failed with exit code $LASTEXITCODE"
    }
    return ($output -join "`n")
}

function Write-Step {
    param([string]$Message)
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

# --- Preconditions -----------------------------------------------------------

if (-not (Get-Command az -ErrorAction SilentlyContinue)) {
    throw "Azure CLI not found. Install it from https://aka.ms/installazurecliwindows and run 'az login'."
}
if (-not (Test-Path $Template)) { throw "Template not found: $Template" }
if (-not (Test-Path $DocsPath)) { throw "Documents folder not found: $DocsPath" }

$account = Invoke-Az @("account", "show", "--output", "json") | ConvertFrom-Json
Write-Host "Subscription: $($account.name)"

# A new subscription often has some of these providers unregistered, and the
# deployment then fails. Registering is free and only needed once per subscription.
$providers = @(
    "Microsoft.Search", "Microsoft.App", "Microsoft.ContainerRegistry",
    "Microsoft.OperationalInsights", "Microsoft.ManagedIdentity", "Microsoft.Storage"
)
foreach ($ns in $providers) {
    $state = Invoke-Az @("provider", "show", "--namespace", $ns, "--query", "registrationState", "--output", "tsv")
    if ($state.Trim() -eq "Registered") { continue }
    Write-Host "Registering resource provider $ns ..."
    # The REST call proved more reliable than "az provider register" on some networks.
    $uri = "https://management.azure.com/subscriptions/$($account.id)/providers/$ns/register?api-version=2021-04-01"
    Invoke-Az @("rest", "--method", "post", "--url", $uri, "--output", "none") | Out-Null
    for ($i = 0; $i -lt 40; $i++) {
        $state = Invoke-Az @("provider", "show", "--namespace", $ns, "--query", "registrationState", "--output", "tsv")
        if ($state.Trim() -eq "Registered") { break }
        Start-Sleep -Seconds 15
    }
    if ($state.Trim() -ne "Registered") { throw "Resource provider $ns is still '$state' after 10 minutes." }
}

$usesAzureOpenAi = ($ModelProvider -eq "azure_openai") -or ($EmbeddingProvider -eq "azure_openai")
$usesOpenRouter = ($ModelProvider -eq "openrouter") -or ($EmbeddingProvider -eq "openrouter")

$azureOpenAiKey = ""
if ($usesAzureOpenAi) {
    if ($AzureOpenAiEndpoint -eq "") { throw "-AzureOpenAiEndpoint is required with azure_openai." }
    if (-not $env:AZURE_OPENAI_API_KEY) { throw "Set `$env:AZURE_OPENAI_API_KEY before running." }
    $azureOpenAiKey = $env:AZURE_OPENAI_API_KEY
}
$openRouterKey = ""
if ($usesOpenRouter) {
    if (-not $env:OPENROUTER_API_KEY) { throw "Set `$env:OPENROUTER_API_KEY before running." }
    $openRouterKey = $env:OPENROUTER_API_KEY
}

# Two generated keys: the admin key protects POST /ingest, the query key protects
# POST /query. They are kept in git-ignored files so a second run reuses them.
$stateDir = Join-Path $RepoRoot ".deploy"

function Get-OrCreateKey {
    param([string]$Path)
    if (Test-Path $Path) { return (Get-Content -Path $Path -Raw).Trim() }
    $key = [guid]::NewGuid().ToString("N") + [guid]::NewGuid().ToString("N")
    New-Item -ItemType Directory -Force -Path $stateDir | Out-Null
    Set-Content -Path $Path -Value $key -Encoding ascii
    return $key
}

$keyFile = Join-Path $stateDir "$ResourceGroup.adminkey"
$queryKeyFile = Join-Path $stateDir "$ResourceGroup.querykey"
$adminKey = Get-OrCreateKey -Path $keyFile
$queryKey = Get-OrCreateKey -Path $queryKeyFile

$useAcr = "true"
if ($Image -ne "") { $useAcr = "false" }

function Get-TemplateParameters {
    # Empty values are left out so the template defaults apply.
    param([string]$ContainerImage)
    $values = [ordered]@{
        namePrefix                     = $NamePrefix
        containerImage                 = $ContainerImage
        useAcr                         = $useAcr
        modelProvider                  = $ModelProvider
        embeddingProvider              = $EmbeddingProvider
        azureOpenAiEndpoint            = $AzureOpenAiEndpoint
        azureOpenAiChatDeployment      = $AzureOpenAiChatDeployment
        azureOpenAiEmbeddingDeployment = $AzureOpenAiEmbeddingDeployment
        azureOpenAiApiKey              = $azureOpenAiKey
        openRouterApiKey               = $openRouterKey
        adminApiKey                    = $adminKey
        queryApiKey                    = $queryKey
        queryRateLimitPerMinute        = "$QueryRateLimitPerMinute"
    }
    $result = @()
    foreach ($key in $values.Keys) {
        if ("$($values[$key])" -ne "") { $result += "$key=$($values[$key])" }
    }
    return $result
}

function Invoke-Deployment {
    param([string]$Name, [string]$ContainerImage)
    $arguments = @(
        "deployment", "group", "create",
        "--resource-group", $ResourceGroup,
        "--name", $Name,
        "--template-file", $Template,
        "--query", "properties.outputs",
        "--output", "json",
        "--parameters"
    ) + (Get-TemplateParameters -ContainerImage $ContainerImage)
    return (Invoke-Az $arguments | ConvertFrom-Json)
}

# --- 1. Resource group -------------------------------------------------------

Write-Step "Resource group $ResourceGroup ($Location)"
Invoke-Az @("group", "create", "--name", $ResourceGroup, "--location", $Location, "--output", "none") | Out-Null

# --- 2. Infrastructure without the app ----------------------------------------

Write-Step "Deploying search, storage and the Container Apps environment (a few minutes)"
$outputs = Invoke-Deployment -Name "rag-azure-infra" -ContainerImage ""

# --- 3. Image ----------------------------------------------------------------

if ($Image -eq "") {
    $tag = Get-Date -Format "yyyyMMddHHmmss"
    $acrName = $outputs.acrName.value
    $Image = "$($outputs.acrLoginServer.value)/rag-azure:$tag"
    Write-Step "Building $Image in Azure Container Registry"
    Invoke-Az @(
        "acr", "build",
        "--registry", $acrName,
        "--image", "rag-azure:$tag",
        "--file", (Join-Path $RepoRoot "Dockerfile"),
        "--no-logs",
        "--only-show-errors",
        $RepoRoot
    ) | Out-Null
}

# --- 4. Container App ----------------------------------------------------------

Write-Step "Deploying the Container App"
$outputs = Invoke-Deployment -Name "rag-azure-app" -ContainerImage $Image
$appUrl = $outputs.appUrl.value

# --- 5. Documents and index ----------------------------------------------------

if (-not $SkipIngest) {
    Write-Step "Uploading documents from $DocsPath"
    Invoke-Az @(
        "storage", "blob", "upload-batch",
        "--account-name", $outputs.storageAccountName.value,
        "--destination", $outputs.docsContainer.value,
        "--source", $DocsPath,
        "--auth-mode", "key",
        "--overwrite", "true",
        "--only-show-errors",
        "--output", "none"
    ) | Out-Null

    Write-Step "Building the index (the first call wakes the app up from zero replicas)"
    $ingested = $null
    for ($attempt = 1; $attempt -le 10; $attempt++) {
        try {
            $ingested = Invoke-RestMethod -Method Post -Uri "$appUrl/ingest" -Headers @{ "X-Admin-Key" = $adminKey } -TimeoutSec 180
            break
        }
        catch {
            Write-Host "  attempt $attempt failed: $($_.Exception.Message)"
            Start-Sleep -Seconds 15
        }
    }
    if ($null -eq $ingested) { throw "POST $appUrl/ingest did not succeed. Check the app logs in the portal." }
    Write-Host "Indexed $($ingested.chunks) chunks."
}

Write-Host ""
Write-Host "Done." -ForegroundColor Green
Write-Host "API:        $appUrl"
Write-Host "Docs:       $appUrl/docs"
Write-Host "Admin key:  stored in $keyFile (git-ignored)"
Write-Host "Query key:  stored in $queryKeyFile (git-ignored), send it as the X-API-Key header"
Write-Host "Rate limit: $QueryRateLimitPerMinute queries per minute in total (0 = no limit)"
Write-Host ""
Write-Host "Try it:"
Write-Host "  `$key = (Get-Content $queryKeyFile -Raw).Trim()"
Write-Host "  Invoke-RestMethod -Method Post -Uri $appUrl/query -Headers @{ 'X-API-Key' = `$key } -ContentType application/json -Body '{`"question`": `"What does alarm code D-315 mean?`"}'"
Write-Host ""
Write-Host "Remove everything with: .\scripts\destroy.ps1 -ResourceGroup $ResourceGroup"

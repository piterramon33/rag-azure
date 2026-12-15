// rag-azure: everything lives in one resource group, so deleting the group removes it all.
//
//   Azure AI Search (free tier)   vector + keyword index
//   Storage account               blob container with the source documents
//   Container Apps                the FastAPI app, scaling to zero when idle
//   Container Registry (Basic)    optional: skipped when you bring a public image
//
// Deployed in two passes by scripts/deploy.ps1: first without the app (so the
// registry exists and the image can be built), then with `containerImage` set.

targetScope = 'resourceGroup'

@description('Azure region for every resource.')
param location string = resourceGroup().location

@description('Short lowercase prefix for resource names.')
@minLength(3)
@maxLength(10)
param namePrefix string = 'ragazure'

@description('Full image reference. Leave empty on the first pass: the Container App is created only when it is set.')
param containerImage string = ''

@description('Create an Azure Container Registry (Basic, about 5 USD/month). Set to false when containerImage is a public image.')
param useAcr bool = true

@description('Which chat model answers. "local" needs no model account at all.')
@allowed([
  'local'
  'azure_openai'
  'openrouter'
])
param modelProvider string = 'local'

@description('Which provider embeds text. Empty means: same as modelProvider.')
@allowed([
  ''
  'local'
  'azure_openai'
  'openrouter'
])
param embeddingProvider string = ''

param azureOpenAiEndpoint string = ''
param azureOpenAiChatDeployment string = 'gpt-4o-mini'
param azureOpenAiEmbeddingDeployment string = 'text-embedding-3-small'
param openRouterChatModel string = 'openai/gpt-4o-mini'
param openRouterEmbeddingModel string = 'openai/text-embedding-3-small'

@secure()
param azureOpenAiApiKey string = ''

@secure()
param openRouterApiKey string = ''

@description('Shared secret required by POST /ingest (header X-Admin-Key).')
@secure()
param adminApiKey string

@description('Shared secret required by POST /query (header X-API-Key).')
@secure()
param queryApiKey string

@description('Global cap on POST /query per minute, across all callers. Bounds model spend. 0 disables it.')
@minValue(0)
param queryRateLimitPerMinute int = 30

var suffix = uniqueString(resourceGroup().id)
var docsContainerName = 'docs'
var deployApp = !empty(containerImage)

// Built-in role definition IDs
var acrPullRoleId = '7f951dda-4ed3-4680-a7ca-43fe172d538d'
var storageBlobDataReaderRoleId = '2a2b9908-6ea1-4ae2-8e65-a410df84e7d1'

// ---------------------------------------------------------------------------
// Identity used by the app to pull its image and read the documents (no keys)
// ---------------------------------------------------------------------------

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${namePrefix}-id-${suffix}'
  location: location
}

// ---------------------------------------------------------------------------
// Azure AI Search, free tier: 50 MB, 3 indexes, one free service per subscription
// ---------------------------------------------------------------------------

resource search 'Microsoft.Search/searchServices@2023-11-01' = {
  name: '${namePrefix}-search-${suffix}'
  location: location
  sku: {
    name: 'free'
  }
  properties: {
    replicaCount: 1
    partitionCount: 1
    hostingMode: 'default'
  }
}

// ---------------------------------------------------------------------------
// Storage: source documents
// ---------------------------------------------------------------------------

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: '${namePrefix}${suffix}'
  location: location
  kind: 'StorageV2'
  sku: {
    name: 'Standard_LRS'
  }
  properties: {
    accessTier: 'Hot'
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
    allowBlobPublicAccess: false
  }
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' = {
  parent: storage
  name: 'default'
}

resource docsContainer 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = {
  parent: blobService
  name: docsContainerName
  properties: {
    publicAccess: 'None'
  }
}

resource blobReader 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage.id, identity.id, storageBlobDataReaderRoleId)
  scope: storage
  properties: {
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', storageBlobDataReaderRoleId)
  }
}

// ---------------------------------------------------------------------------
// Container Registry (optional)
// ---------------------------------------------------------------------------

resource acr 'Microsoft.ContainerRegistry/registries@2023-07-01' = if (useAcr) {
  name: '${namePrefix}acr${suffix}'
  location: location
  sku: {
    name: 'Basic'
  }
  properties: {
    adminUserEnabled: false
  }
}

resource acrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (useAcr) {
  name: guid(resourceGroup().id, identity.id, acrPullRoleId)
  scope: acr
  properties: {
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', acrPullRoleId)
  }
}

// ---------------------------------------------------------------------------
// Container Apps: consumption plan, scale to zero
// ---------------------------------------------------------------------------

resource logs 'Microsoft.OperationalInsights/workspaces@2022-10-01' = {
  name: '${namePrefix}-logs-${suffix}'
  location: location
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
    workspaceCapping: {
      dailyQuotaGb: 1
    }
  }
}

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${namePrefix}-env-${suffix}'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logs.properties.customerId
        sharedKey: logs.listKeys().primarySharedKey
      }
    }
  }
}

// Secrets cannot be empty, so the optional provider keys are added only when given.
var baseSecrets = [
  {
    name: 'search-api-key'
    value: search.listAdminKeys().primaryKey
  }
  {
    name: 'admin-api-key'
    value: adminApiKey
  }
  {
    name: 'query-api-key'
    value: queryApiKey
  }
]
var azureOpenAiSecrets = empty(azureOpenAiApiKey) ? [] : [
  {
    name: 'azure-openai-api-key'
    value: azureOpenAiApiKey
  }
]
var openRouterSecrets = empty(openRouterApiKey) ? [] : [
  {
    name: 'openrouter-api-key'
    value: openRouterApiKey
  }
]

var baseEnv = [
  {
    name: 'MODEL_PROVIDER'
    value: modelProvider
  }
  {
    name: 'EMBEDDING_PROVIDER'
    value: empty(embeddingProvider) ? modelProvider : embeddingProvider
  }
  {
    name: 'SEARCH_BACKEND'
    value: 'azure_search'
  }
  {
    name: 'AZURE_SEARCH_ENDPOINT'
    value: 'https://${search.name}.search.windows.net'
  }
  {
    name: 'AZURE_SEARCH_API_KEY'
    secretRef: 'search-api-key'
  }
  {
    name: 'ADMIN_API_KEY'
    secretRef: 'admin-api-key'
  }
  {
    name: 'QUERY_API_KEY'
    secretRef: 'query-api-key'
  }
  {
    name: 'QUERY_RATE_LIMIT_PER_MINUTE'
    value: string(queryRateLimitPerMinute)
  }
  {
    name: 'DOCS_STORAGE_ACCOUNT_URL'
    value: storage.properties.primaryEndpoints.blob
  }
  {
    name: 'DOCS_CONTAINER'
    value: docsContainerName
  }
  {
    // Tells DefaultAzureCredential which user-assigned identity to use.
    name: 'AZURE_CLIENT_ID'
    value: identity.properties.clientId
  }
  {
    name: 'AZURE_OPENAI_ENDPOINT'
    value: azureOpenAiEndpoint
  }
  {
    name: 'AZURE_OPENAI_CHAT_DEPLOYMENT'
    value: azureOpenAiChatDeployment
  }
  {
    name: 'AZURE_OPENAI_EMBEDDING_DEPLOYMENT'
    value: azureOpenAiEmbeddingDeployment
  }
  {
    name: 'OPENROUTER_CHAT_MODEL'
    value: openRouterChatModel
  }
  {
    name: 'OPENROUTER_EMBEDDING_MODEL'
    value: openRouterEmbeddingModel
  }
]
var azureOpenAiEnv = empty(azureOpenAiApiKey) ? [] : [
  {
    name: 'AZURE_OPENAI_API_KEY'
    secretRef: 'azure-openai-api-key'
  }
]
var openRouterEnv = empty(openRouterApiKey) ? [] : [
  {
    name: 'OPENROUTER_API_KEY'
    secretRef: 'openrouter-api-key'
  }
]

resource app 'Microsoft.App/containerApps@2024-03-01' = if (deployApp) {
  name: '${namePrefix}-api'
  location: location
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${identity.id}': {}
    }
  }
  properties: {
    environmentId: environment.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'auto'
        allowInsecure: false
      }
      registries: useAcr ? [
        {
          server: acr!.properties.loginServer
          identity: identity.id
        }
      ] : []
      secrets: concat(baseSecrets, azureOpenAiSecrets, openRouterSecrets)
    }
    template: {
      containers: [
        {
          name: 'api'
          image: containerImage
          resources: {
            cpu: json('0.25')
            memory: '0.5Gi'
          }
          env: concat(baseEnv, azureOpenAiEnv, openRouterEnv)
          probes: [
            {
              type: 'Readiness'
              httpGet: {
                path: '/health'
                port: 8000
              }
              initialDelaySeconds: 3
              periodSeconds: 10
            }
          ]
        }
      ]
      scale: {
        // minReplicas 0 = no compute charge while nobody calls the API.
        // maxReplicas 1 also makes the in-memory query rate limit a true global limit.
        minReplicas: 0
        maxReplicas: 1
        rules: [
          {
            name: 'http'
            http: {
              metadata: {
                concurrentRequests: '20'
              }
            }
          }
        ]
      }
    }
  }
  dependsOn: [
    acrPull
    blobReader
  ]
}

// No secrets in outputs: deployment outputs are readable by anyone with read access to the group.
output appUrl string = deployApp ? 'https://${app!.properties.configuration.ingress.fqdn}' : ''
output searchEndpoint string = 'https://${search.name}.search.windows.net'
output storageAccountName string = storage.name
output docsContainer string = docsContainerName
output acrName string = useAcr ? acr!.name : ''
output acrLoginServer string = useAcr ? acr!.properties.loginServer : ''

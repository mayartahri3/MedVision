<#
.SYNOPSIS
  Deploy, check and roll back MedVision environments (local Docker). Used by hand and by the CD workflow.

.EXAMPLE
  ./deploy/deploy.ps1 deploy staging sha-1a2b3c4     # pull that image tag, start it, wait until healthy
  ./deploy/deploy.ps1 deploy prod sha-1a2b3c4
  ./deploy/deploy.ps1 rollback prod                  # back to the previously deployed tag
  ./deploy/deploy.ps1 status

  Secrets (MLflow, Groq) come from deploy/.secrets.env (git-ignored), see deploy/secrets.env.example.
  MEDVISION_HOME (environment variable) = your project folder. The CD runner works in its own checkout, which has
  no secrets, no reference library and is cleaned before every job, so secrets, the reference library
  (data/knowledge/index) and the deployment state (deploy/state) are read from MEDVISION_HOME when it is set.
  If an environment does not become healthy, the script rolls it back to its previous tag.
#>
param(
  [Parameter(Mandatory = $true)][ValidateSet("deploy", "rollback", "status")] [string]$Action,
  [ValidateSet("staging", "prod")] [string]$Env = "staging",
  [string]$Tag = "latest",
  [string]$Image = "ghcr.io/mayartahri3/medvision"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Compose = Join-Path $PSScriptRoot "docker-compose.app.yml"
$EnvFile = Join-Path $PSScriptRoot "env/$Env.env"
$AppHome = if ($env:MEDVISION_HOME) { $env:MEDVISION_HOME } else { $Root }
$Secrets = Join-Path $AppHome "deploy/.secrets.env"
$StateDir = Join-Path $AppHome "deploy/state"
$env:KNOWLEDGE_INDEX = Join-Path $AppHome "data/knowledge/index"
$State = Join-Path $StateDir "$Env.json"
$Port = if ($Env -eq "prod") { 8000 } else { 8001 }

function Read-State { if (Test-Path $State) { Get-Content $State | ConvertFrom-Json } else { [pscustomobject]@{ current = $null; previous = $null } } }

function Start-Env([string]$t) {
  $env:IMAGE = $Image; $env:TAG = $t
  $files = @("--env-file", $EnvFile)
  if (Test-Path $Secrets) { $files += @("--env-file", $Secrets) } else { Write-Warning "no secrets file at $Secrets (set MEDVISION_HOME): no Groq reports" }
  if (-not (Test-Path $env:KNOWLEDGE_INDEX)) { Write-Warning "no reference library at $($env:KNOWLEDGE_INDEX)" }
  docker compose -f $Compose @files pull
  docker compose -f $Compose @files up -d --force-recreate
  if ($LASTEXITCODE -ne 0) { throw "docker compose failed" }
}

function Wait-Healthy {
  for ($i = 0; $i -lt 60; $i++) {
    try { $r = Invoke-RestMethod "http://localhost:$Port/health" -TimeoutSec 5; if ($r.status -eq "ok" -and $r.modes.Count -gt 0) { return $true } } catch {}
    Start-Sleep -Seconds 5
  }
  return $false
}

switch ($Action) {
  "status" {
    foreach ($e in "staging", "prod") { $f = Join-Path $StateDir "$e.json"; if (Test-Path $f) { "$e : " + (Get-Content $f -Raw) } else { "$e : not deployed" } }
  }
  "deploy" {
    $s = Read-State
    Write-Host "Deploying $Image`:$Tag to $Env (port $Port)"
    Start-Env $Tag
    if (Wait-Healthy) {
      New-Item -ItemType Directory -Force $StateDir | Out-Null
      @{ current = $Tag; previous = $(if ($s.current -and $s.current -ne $Tag) { $s.current } else { $s.previous }); deployed_at = (Get-Date -Format o) } | ConvertTo-Json | Set-Content $State
      Write-Host "$Env is healthy on $Tag"
    } else {
      Write-Warning "$Env did not become healthy on $Tag"
      if ($s.current) { Write-Warning "Rolling back to $($s.current)"; Start-Env $s.current; [void](Wait-Healthy) }
      exit 1
    }
  }
  "rollback" {
    $s = Read-State
    if (-not $s.previous) { throw "No previous tag recorded for $Env" }
    Write-Host "Rolling $Env back from $($s.current) to $($s.previous)"
    Start-Env $s.previous
    if (-not (Wait-Healthy)) { throw "Rollback target $($s.previous) is not healthy either" }
    @{ current = $s.previous; previous = $s.current; deployed_at = (Get-Date -Format o); rolled_back = $true } | ConvertTo-Json | Set-Content $State
  }
}

Param(
    [string]$FrontendDir = "frontend"
)

# Move to project root (script location)
Set-Location -Path (Split-Path -Parent $MyInvocation.MyCommand.Definition)

# Ensure frontend directory exists
$frontendPath = Join-Path -Path (Get-Location) -ChildPath $FrontendDir
if (-not (Test-Path $frontendPath)) {
    Write-Error "Frontend directory not found: $frontendPath"
    exit 1
}

Push-Location $frontendPath

Write-Host "1/4 Removing node_modules and package-lock.json..."
if (Test-Path "node_modules") {
    Remove-Item -Recurse -Force "node_modules"
}
if (Test-Path "package-lock.json") {
    Remove-Item -Force "package-lock.json"
}

Write-Host "2/4 Installing dependencies (npm install)..."
$install = Start-Process -FilePath "npm" -ArgumentList "install" -NoNewWindow -Wait -PassThru
if ($install.ExitCode -ne 0) {
    Write-Error "npm install failed with exit code $($install.ExitCode). Check logs above."
    Pop-Location
    exit $install.ExitCode
}

Write-Host "3/4 Running build (npm run build)..."
$build = Start-Process -FilePath "npm" -ArgumentList "run build" -NoNewWindow -Wait -PassThru
if ($build.ExitCode -ne 0) {
    Write-Error "npm run build failed with exit code $($build.ExitCode). Check logs above."
    Pop-Location
    exit $build.ExitCode
}

Write-Host "4/4 Build successful."
Pop-Location
exit 0

$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
  throw 'LOCALAPPDATA is not available.'
}

$projectDirectory = Split-Path -Parent $PSScriptRoot
$certificateDirectory = Join-Path $projectDirectory 'certs'
$caDirectory = Join-Path $env:LOCALAPPDATA 'GalaxySim\https-ca'
$caKey = Join-Path $caDirectory 'galaxy-sim-local-ca-key.pem'
$caCertificate = Join-Path $caDirectory 'galaxy-sim-local-ca-cert.pem'
$caCertificateDer = Join-Path $caDirectory 'galaxy-sim-local-ca-cert.cer'
$serverKey = Join-Path $certificateDirectory 'localhost-key.pem'
$serverCertificate = Join-Path $certificateDirectory 'localhost-cert.pem'

$opensslCommand = Get-Command openssl.exe -ErrorAction SilentlyContinue
if ($opensslCommand) {
  $openssl = $opensslCommand.Source
} else {
  $openssl = 'C:\Program Files\Git\usr\bin\openssl.exe'
}

if (-not (Test-Path -LiteralPath $openssl)) {
  throw 'OpenSSL was not found. Install Git for Windows or add openssl.exe to PATH.'
}

New-Item -ItemType Directory -Path $certificateDirectory,$caDirectory -Force | Out-Null

$hasCaKey = Test-Path -LiteralPath $caKey
$hasCaCertificate = Test-Path -LiteralPath $caCertificate
if ($hasCaKey -xor $hasCaCertificate) {
  throw "The local CA is incomplete in $caDirectory. Restore or remove its files before retrying."
}

if (-not $hasCaKey) {
  & $openssl req -x509 -newkey rsa:2048 -nodes -sha256 -days 3650 `
    -keyout $caKey -out $caCertificate `
    -subj '/CN=Galaxy Sim Local Development CA' `
    -addext 'basicConstraints=critical,CA:TRUE' `
    -addext 'keyUsage=critical,keyCertSign,cRLSign'
  if ($LASTEXITCODE -ne 0) {
    throw 'Failed to create the local development CA.'
  }
}

if (-not (Test-Path -LiteralPath $serverKey) -or -not (Test-Path -LiteralPath $serverCertificate)) {
  $request = Join-Path $certificateDirectory 'localhost.csr'
  $extensions = Join-Path $env:TEMP ("galaxy-sim-https-" + [guid]::NewGuid().ToString('N') + '.cnf')
  @'
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
extendedKeyUsage=serverAuth
subjectAltName=DNS:localhost,IP:127.0.0.1
'@ | Set-Content -LiteralPath $extensions -Encoding ASCII

  try {
    & $openssl req -new -newkey rsa:2048 -nodes -sha256 `
      -keyout $serverKey -out $request -subj '/CN=localhost'
    if ($LASTEXITCODE -ne 0) {
      throw 'Failed to create the localhost certificate request.'
    }

    & $openssl x509 -req -in $request -CA $caCertificate -CAkey $caKey `
      -CAcreateserial -out $serverCertificate -days 397 -sha256 -extfile $extensions
    if ($LASTEXITCODE -ne 0) {
      throw 'Failed to sign the localhost certificate.'
    }
  } finally {
    Remove-Item -LiteralPath $request,$extensions -Force -ErrorAction SilentlyContinue
  }
}

& $openssl x509 -in $caCertificate -outform DER -out $caCertificateDer
if ($LASTEXITCODE -ne 0) {
  throw 'Failed to export the local CA certificate.'
}

$fingerprintLine = & $openssl x509 -in $caCertificate -noout -fingerprint -sha1
if ($LASTEXITCODE -ne 0) {
  throw 'Failed to read the local CA fingerprint.'
}
$caThumbprint = (($fingerprintLine -split '=')[1] -replace ':','').Trim()
$certutil = Join-Path $env:SystemRoot 'System32\certutil.exe'
if (-not (Test-Path -LiteralPath $certutil)) {
  throw 'certutil.exe was not found.'
}

$trustedRootOutput = & $certutil -user -store Root $caThumbprint 2>&1
if (($trustedRootOutput -join "`n") -notmatch [regex]::Escape($caThumbprint)) {
  & $certutil -user -addstore -f Root $caCertificateDer
  if ($LASTEXITCODE -ne 0) {
    throw 'Failed to trust the local development CA for the current user.'
  }
}

& $openssl verify -CAfile $caCertificate -verify_hostname localhost $serverCertificate
if ($LASTEXITCODE -ne 0) {
  throw 'The localhost certificate did not verify for localhost.'
}

Write-Output 'Local HTTPS certificate is ready and trusted for the current Windows user.'

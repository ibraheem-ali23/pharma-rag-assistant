# PharmaLens: OCR one image with the built-in Windows OCR engine (Windows.Media.Ocr, no download needed).
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File windows_ocr.ps1 -ImagePath <png/jpg> -Languages ar-SA,en-US
# Output (UTF-8 JSON on stdout), one entry per language:
#   [{"language": "ar-SA", "lines": [{"words": [{"text": "...", "x": 10, "y": 20, "h": 18}, ...]}, ...]}, ...]
param(
    [Parameter(Mandatory = $true)][string]$ImagePath,
    [string[]]$Languages = @("ar-SA", "en-US")
)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]

function Await($operation, [Type]$resultType) {
    $task = $asTaskGeneric.MakeGenericMethod($resultType).Invoke($null, @($operation))
    $task.Wait(-1) | Out-Null
    $task.Result
}

[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime] | Out-Null

$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync((Resolve-Path $ImagePath).Path)) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])

$results = @()
# With -File, "ar-SA,en-US" arrives as one string: split it here.
foreach ($tag in @($Languages | ForEach-Object { $_ -split "," } | Where-Object { $_.Trim() })) {
    $tag = $tag.Trim()
    $language = New-Object Windows.Globalization.Language $tag
    if (-not [Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($language)) { continue }
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
    $ocr = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    # Words keep their boxes: Arabic lines come back in left-to-right word order and are re-ordered in Python.
    $lines = @($ocr.Lines | ForEach-Object {
        [pscustomobject]@{ words = @($_.Words | ForEach-Object {
            [pscustomobject]@{ text = $_.Text; x = [int]$_.BoundingRect.X; y = [int]$_.BoundingRect.Y;
                               h = [int]$_.BoundingRect.Height } }) }
    })
    $results += [pscustomobject]@{ language = $tag; lines = $lines }
}
$stream.Dispose()
ConvertTo-Json -InputObject @($results) -Depth 8 -Compress

param(
    [string]$MarkdownPath = "G:\NCVD_Tez\article_full_draft_v10.md",
    [string]$OutputDir = "G:\NCVD_Tez\outputs\article_package"
)

$ErrorActionPreference = "Stop"

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$baseName = [System.IO.Path]::GetFileNameWithoutExtension($MarkdownPath)
$docxPath = Join-Path $OutputDir ($baseName + ".docx")
$pdfPath = Join-Path $OutputDir ($baseName + ".pdf")

python "G:\NCVD_Tez\scripts\export_article_docx.py" --input $MarkdownPath --output $docxPath

$word = $null
$document = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $document = $word.Documents.Open($docxPath)
    $document.SaveAs([string]$pdfPath, 17)
}
finally {
    if ($document -ne $null) {
        $document.Close()
    }
    if ($word -ne $null) {
        $word.Quit()
    }
}

Write-Output "DOCX: $docxPath"
Write-Output "PDF: $pdfPath"

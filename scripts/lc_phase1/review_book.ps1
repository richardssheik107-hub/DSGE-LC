param([Parameter(Mandatory=$true)][string]$Xlsx,[Parameter(Mandatory=$true)][string]$OutputPDF,[Parameter(Mandatory=$true)][string]$CheckCSV)
$ErrorActionPreference="Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$src=(Resolve-Path -LiteralPath $Xlsx).Path
if ([IO.Path]::GetExtension($src) -ne '.xlsx' -or [IO.Path]::GetExtension($OutputPDF) -ne '.pdf' -or [IO.Path]::GetExtension($CheckCSV) -ne '.csv') { throw 'Specify .xlsx, .pdf and .csv files' }
$OutputPDF=[IO.Path]::GetFullPath($OutputPDF)
$CheckCSV=[IO.Path]::GetFullPath($CheckCSV)
$inventory=$CheckCSV+'.calculated.json'
if (Test-Path -LiteralPath $inventory) { throw 'New formula check required' }
$inputHash=(Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant()
if (Test-Path -LiteralPath $OutputPDF) { throw "New review PDF required" }
if (Test-Path -LiteralPath $CheckCSV) { throw "New review CSV required" }
$book=$null;$app=$null;$books=$null;$sheets=$null;$calc=$null;$target=$null;$mth=$null;$cells=$null
$old=@(Get-Process -Name EXCEL -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
Add-Type -TypeDefinition @"
using System.Runtime.InteropServices;
public class LcExcelReview {
  [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(System.IntPtr hwnd, out uint pid);
}
"@
function Release-LCExcelObject([object]$o) {
 if ($null -ne $o -and [System.Runtime.InteropServices.Marshal]::IsComObject($o)){[void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($o)}
}
function Set-LCCalcValue([string]$name,[object]$value) {
 $rng=$null
 try {$rng=$calc.Range($name);$rng.Value2=$value} finally {Release-LCExcelObject $rng}
}
function Read-LCCalcValue([string]$name) {
 $rng=$null
 try {$rng=$calc.Range($name);return $rng.Value2} finally {Release-LCExcelObject $rng}
}
[uint32]$ownedId=0
$own=$false
try {
    $app=New-Object -ComObject Excel.Application
    [void][LcExcelReview]::GetWindowThreadProcessId([IntPtr]$app.Hwnd,[ref]$ownedId)
    if($ownedId -eq 0 -or $old -contains $ownedId){throw 'Refusing to alter an existing Excel instance'}
    $own=$true
    $app.Visible=$false;$app.DisplayAlerts=$false;$app.EnableEvents=$false;$app.AskToUpdateLinks=$false;$app.AutomationSecurity=3
    $books=$app.Workbooks
    $book=$books.Open($src,0,$true)
    $sheets=$book.Worksheets
    $app.CalculateFullRebuild()
    $count=$sheets.Count
    Write-Output ("Excel "+$app.Version+"  sheets="+$count+"  owner="+$ownedId)
    $book.ExportAsFixedFormat(0,$OutputPDF,0,$true,$false,[System.Type]::Missing,[System.Type]::Missing,$false)
    if($count -ne 15){throw 'Unexpected sheet count'}
    # One range read per sheet. Values and monthly scenarios are for the local owner only.
    $cache=@()
    for ($j=1;$j -le $count;$j++) {
        $page=$null
        $used=$null
        try {
            $page=$sheets.Item($j)
            $used=$page.UsedRange
            $valuesBefore=$used.Value2
            $formulas=$used.Formula
            $firstRow=$used.Row
            $firstColumn=$used.Column
            $tab=$page.Name
            for ($r=1;$r -le $formulas.GetLength(0);$r++) {
                for ($col=1;$col -le $formulas.GetLength(1);$col++) {
                    if ($formulas[$r,$col] -is [string] -and $formulas[$r,$col].StartsWith('=')) {
                        $cache+=[pscustomobject]@{sheet=$tab;row=($firstRow+$r-1);column=($firstColumn+$col-1);value=$valuesBefore[$r,$col]}
                    }
                }
            }
        } finally {
            Release-LCExcelObject $used
            Release-LCExcelObject $page
        }
    }
    [pscustomobject]@{sha256=$inputHash;version=$app.Version;cells=$cache} | ConvertTo-Json -Depth 5 | Out-File -LiteralPath $inventory -Encoding utf8 -NoClobber
    Write-Output ('Recalculated '+$cache.Count+' formula cells')
    $calc=$sheets.Item(2)
    $target=$sheets.Item(4)
    $mth=$target.Range("A6:N40")
    $values=$mth.Value2
    Write-Output ("baseline="+(Read-LCCalcValue 'G19')+"  d="+(Read-LCCalcValue 'G22'))
    $rows=@()
    Set-LCCalcValue 'C9' ([double]100)
    Set-LCCalcValue 'C10' ([double]0.1)
    Set-LCCalcValue 'C11' ([double]10)
    Set-LCCalcValue 'C12' ([double]20)
    Set-LCCalcValue 'C13' ([double]30)
    Set-LCCalcValue 'C14' ([double]0.01)
    Set-LCCalcValue 'C15' ([double]0.10)
    $cells=$calc.Range('A5')
    $cells.NumberFormat='@'
    for ($i=1;$i -le 35;$i++) {
        $mm=[string]$values[$i,1]
        $cells.Formula="'"+$mm
        $app.Calculate()
        $rows+=[pscustomobject]@{month=$mm; quote_count=(Read-LCCalcValue 'C5');days=(Read-LCCalcValue 'K5');base=(Read-LCCalcValue 'G19');delta3=(Read-LCCalcValue 'G20');new3=(Read-LCCalcValue 'G21');delta_all=(Read-LCCalcValue 'G22');proxy=(Read-LCCalcValue 'G23');note=(Read-LCCalcValue 'A25')}
    }
    $rows | Export-Csv -LiteralPath $CheckCSV -Encoding utf8 -NoClobber
    Write-Output ("Changed 35 dates in memory only. Output "+$OutputPDF)
} catch {
    Write-Output $_.InvocationInfo.PositionMessage
    Write-Output $_.ScriptStackTrace
    throw
} finally {
    if($null -ne $book){try{$book.Close($false)}catch{}}
    if($null -ne $app -and $own){try{$app.Quit()}catch{}}
    foreach($o in @($cells,$mth,$target,$calc,$sheets,$book,$books,$app)){Release-LCExcelObject $o}
    $o=$null;$book=$null;$app=$null;$books=$null;$sheets=$null;$calc=$null;$target=$null;$mth=$null;$cells=$null
    [GC]::Collect();[GC]::WaitForPendingFinalizers();[GC]::Collect();[GC]::WaitForPendingFinalizers()
    if($own){
        $process=Get-Process -Id $ownedId -ErrorAction SilentlyContinue
        if($null -ne $process){[void]$process.WaitForExit(4500)}
        if(Get-Process -Id $ownedId -ErrorAction SilentlyContinue){throw "Check Excel instance $ownedId before ending."}
    }
}
if ((Get-FileHash -LiteralPath $src -Algorithm SHA256).Hash.ToLowerInvariant() -ne $inputHash){throw 'Input workbook changed'}

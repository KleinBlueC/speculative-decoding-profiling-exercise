$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject PowerPoint.Application
$app.Visible = -1
$app.DisplayAlerts = 1
$source = '\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\output\Simulator Calibration and EAGLE-3 Profiling - Combined.pptx'
$output = '\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\output\Simulator Calibration and EAGLE-3 Profiling - Combined-CUDA-Graph-Appendix-final.pptx'
$pdf = '\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\output\Simulator Calibration and EAGLE-3 Profiling - Combined-CUDA-Graph-Appendix-final.pdf'
$pres = $app.Presentations.Open($source, $false, $false, $false)

function C([int]$r,[int]$g,[int]$b) { return ($r + ($g -shl 8) + ($b -shl 16)) }
$Purple = C 112 41 166
$Purple2 = C 152 103 190
$PurpleLight = C 221 207 235
$Gray = C 98 92 101
$GrayLight = C 198 194 201
$Dark = C 34 32 36
$Orange = C 205 118 65
$White = C 255 255 255
$Font = 'Cambria'

function Set-Txt($slide,[string]$name,[string]$text) {
    $slide.Shapes.Item($name).TextFrame.TextRange.Text = $text
}
function Add-Txt($slide,[string]$text,[double]$x,[double]$y,[double]$w,[double]$h,[double]$size=13,[int]$color=$Dark,[bool]$bold=$false,[int]$align=1) {
    $tb = $slide.Shapes.AddTextbox(1,$x,$y,$w,$h)
    $tb.Fill.Visible = 0; $tb.Line.Visible = 0
    $tb.TextFrame.MarginLeft = 0; $tb.TextFrame.MarginRight = 0
    $tb.TextFrame.MarginTop = 0; $tb.TextFrame.MarginBottom = 0
    $tb.TextFrame.WordWrap = -1; $tb.TextFrame.VerticalAnchor = 1
    $tb.TextFrame.TextRange.Text = $text
    $tb.TextFrame.TextRange.Font.Name = $Font
    $tb.TextFrame.TextRange.Font.Size = $size
    $tb.TextFrame.TextRange.Font.Color.RGB = $color
    $tb.TextFrame.TextRange.Font.Bold = [int]$bold
    $tb.TextFrame.TextRange.ParagraphFormat.Alignment = $align
}
function Add-Rect($slide,[double]$x,[double]$y,[double]$w,[double]$h,[int]$fill,[int]$line=$fill) {
    $sh = $slide.Shapes.AddShape(1,$x,$y,$w,$h)
    $sh.Fill.ForeColor.RGB = $fill; $sh.Line.ForeColor.RGB = $line; $sh.Line.Weight = 0.5
}
function Add-Line($slide,[double]$x1,[double]$y1,[double]$x2,[double]$y2,[int]$color,[double]$weight=1) {
    $sh = $slide.Shapes.AddLine($x1,$y1,$x2,$y2)
    $sh.Line.ForeColor.RGB = $color; $sh.Line.Weight = $weight
}
function Add-BaseSlide([string]$title,[string]$subtitle,[int]$page) {
    $base = $pres.Slides.Item(22)
    $copy = $base.Duplicate().Item(1)
    $copy.MoveTo($pres.Slides.Count)
    $keep = @('TextBox 1','TextBox 2','Straight Connector 5','TextBox 20','TextBox 21')
    for ($i=$copy.Shapes.Count; $i -ge 1; $i--) {
        $shape = $copy.Shapes.Item($i)
        if ($keep -notcontains $shape.Name) { $shape.Delete() }
    }
    Set-Txt $copy 'TextBox 1' $title
    Set-Txt $copy 'TextBox 2' $subtitle
    Set-Txt $copy 'TextBox 21' "$page"
    return $copy
}

# L0: show paired end-to-end throughput, keeping the negative B8K8 result visible.
$s28=Add-BaseSlide 'CUDA Graphs preserve the B2 gain; B8K8 remains unfavorable' 'InstructCoder · 48-token cap · three warmup batches · five measured repeats · FULL_DECODE_ONLY.' 28
Add-Rect $s28 626 188 12 12 $Purple $Purple; Add-Txt $s28 'CUDA Graph' 644 184 92 18 11 $Purple $true
Add-Rect $s28 746 188 12 12 $GrayLight $GrayLight; Add-Txt $s28 'No graph' 764 184 82 18 11 $Gray $true
$rows=@(
    @{Label='B2 · AR';Graph=90.17;Control=71.34},
    @{Label='B2K2 · EAGLE-3';Graph=120.44;Control=97.09},
    @{Label='B8 · AR';Graph=268.86;Control=222.65},
    @{Label='B8K8 · EAGLE-3';Graph=111.37;Control=115.35}
)
$ys=@(222,282,348,408)
for($i=0;$i -lt $rows.Count;$i++){
    $r=$rows[$i];$y=$ys[$i]
    Add-Txt $s28 $r.Label 58 ($y+8) 170 20 13 $Dark ($i%2 -eq 1)
    $wg=1.95*$r.Graph;$wc=1.95*$r.Control
    Add-Rect $s28 238 $y $wg 17 $Purple $Purple
    Add-Txt $s28 ('{0:N1}' -f $r.Graph) (246+$wg) ($y+1) 60 16 10.5 $Dark $true
    Add-Rect $s28 238 ($y+22) $wc 17 $GrayLight $GrayLight
    Add-Txt $s28 ('{0:N1}' -f $r.Control) (246+$wc) ($y+23) 60 16 10.5 $Dark $true
}
Add-Txt $s28 'tokens/s' 58 463 110 18 10 $Gray $false
Add-Txt $s28 'EAGLE-3 / AR: B2K2 1.34× with graphs vs. 1.36× without; B8K8 0.41× vs. 0.52×.' 184 461 700 20 12 $Dark $true
Add-Txt $s28 'All paired runs produce the same token count and length. Graph and eager greedy IDs differ for 2/8 B8K8 prompts (first mismatch at tokens 22 and 25); each mode is repeat-stable.' 58 484 844 24 9.5 $Gray $false

# L1: report acceptance as a robust paired metric and label phase-hook boundaries.
$s29=Add-BaseSlide 'L1 · Acceptance is similar; phase timings need a boundary caveat' 'Three profile repeats · same prompt cohort · phase hooks adapt their timing boundary under CUDA Graph capture.' 29
Add-Txt $s29 'Draft acceptance' 58 190 330 20 15 $Dark $true
Add-Rect $s29 214 219 12 12 $Purple $Purple; Add-Txt $s29 'CUDA Graph' 232 215 90 16 10 $Purple $true
Add-Rect $s29 326 219 12 12 $GrayLight $GrayLight; Add-Txt $s29 'No graph' 344 215 72 16 10 $Gray $true
foreach($r in @(@{Label='B2K2';G=58.89;C=58.89;Y=248},@{Label='B8K8';G=14.82;C=15.37;Y=304})){
    Add-Txt $s29 $r.Label 58 ($r.Y+2) 100 18 12 $Dark $true
    $scale=3.15
    Add-Rect $s29 155 $r.Y ($scale*$r.G) 15 $Purple $Purple
    Add-Txt $s29 ('{0:N1}%' -f $r.G) (164+$scale*$r.G) ($r.Y-1) 48 16 10 $Dark $true
    Add-Rect $s29 155 ($r.Y+20) ($scale*$r.C) 15 $GrayLight $GrayLight
    Add-Txt $s29 ('{0:N1}%' -f $r.C) (164+$scale*$r.C) ($r.Y+19) 48 16 10 $Dark $true
}
Add-Line $s29 496 188 496 438 $GrayLight 1
Add-Txt $s29 'B8K8 phase-hook sums (mean, seconds)' 528 190 370 20 14 $Dark $true
Add-Txt $s29 'Phase' 528 226 135 18 11 $Gray $true
Add-Txt $s29 'Graph' 690 226 80 18 11 $Purple $true
Add-Txt $s29 'No graph' 790 226 90 18 11 $Gray $true
Add-Txt $s29 'Target verification' 528 260 150 18 11 $Dark $false
Add-Txt $s29 '2.026' 690 260 70 18 11 $Dark $true
Add-Txt $s29 '1.469' 790 260 70 18 11 $Dark $true
Add-Txt $s29 'Drafting' 528 294 150 18 11 $Dark $false
Add-Txt $s29 '1.314' 690 294 70 18 11 $Dark $true
Add-Txt $s29 '1.992' 790 294 70 18 11 $Dark $true
Add-Txt $s29 'B2K2 acceptance: 58.89% in both modes. B8K8: 14.82% with Graph vs. 15.37% without.' 58 362 410 40 11 $Dark $true
Add-Txt $s29 'Do not interpret phase deltas as a direct Graph speedup: graph mode times synchronized execute_model; eager mode times model.forward. The timing scopes differ.' 528 345 370 68 10.5 $Orange $true
Add-Txt $s29 'Low B8K8 acceptance and nontrivial drafting work remain visible in either mode.' 58 458 840 22 11 $Gray $false

# L2-L4: summarize layer mapping limits and the matched NCU result.
$s30=Add-BaseSlide 'L2–L4 · Broad layer activity; matched launch is unchanged' 'CUDA Graph replay uses Nsight node tracing; NCU compares the same exact B8 Marlin signature and launch geometry.' 30
Add-Txt $s30 'L2 · Target-layer mapping' 58 190 385 20 14 $Dark $true
Add-Txt $s30 '97.2% of target-layer graph kernel time maps to layer ranges. Layers 0–34 remain broadly distributed (normalized-share CV 1.1–1.6%); no target layer is singled out.' 58 225 390 64 11 $Dark $false
Add-Txt $s30 'Draft mapping is incomplete (~35–37%), and the final target layer is only partially represented. These rows are not complete per-layer draft costs.' 58 314 390 64 10 $Gray $false
Add-Line $s30 476 188 476 438 $GrayLight 1
Add-Txt $s30 'L4 · B8 Marlin duration (µs)' 510 190 380 20 14 $Dark $true
Add-Rect $s30 690 219 12 12 $Purple $Purple; Add-Txt $s30 'CUDA Graph' 708 215 88 16 10 $Purple $true
Add-Rect $s30 806 219 12 12 $GrayLight $GrayLight; Add-Txt $s30 'No graph' 824 215 75 16 10 $Gray $true
foreach($r in @(@{Label='AR';G=155.65;C=155.49;Y=252},@{Label='EAGLE-3';G=307.65;C=307.42;Y=318})){
    Add-Txt $s30 $r.Label 510 ($r.Y+8) 100 18 12 $Dark $true
    $scale=0.55
    Add-Rect $s30 610 $r.Y ($scale*$r.G) 16 $Purple $Purple
    Add-Txt $s30 ('{0:N1}' -f $r.G) (618+$scale*$r.G) ($r.Y+1) 52 16 9.5 $Dark $true
    Add-Rect $s30 610 ($r.Y+21) ($scale*$r.C) 16 $GrayLight $GrayLight
    Add-Txt $s30 ('{0:N1}' -f $r.C) (618+$scale*$r.C) ($r.Y+22) 52 16 9.5 $Dark $true
}
Add-Txt $s30 'DRAM throughput: AR 33.4% vs. 33.5% of peak; EAGLE-3 17.60% vs. 17.63%.' 510 386 390 32 10.5 $Gray $false
Add-Txt $s30 'L3 Nsight kernel sums are trace-sensitive and are not wall time. Use L0 for performance claims; this selected launch is ~2× longer for EAGLE-3 in both modes, not because of CUDA Graph.' 58 454 840 47 10.5 $Dark $false

$pres.SaveAs($output,24)
$pres.SaveAs($pdf,32)
foreach($n in @(28,29,30)) { $pngPath=[regex]::Replace($output, '\.pptx$', ("-slide{0}.png" -f $n)); $pres.Slides.Item($n).Export($pngPath, 'PNG', 1440, 810) }
$pres.Close(); $app.Quit()
Write-Output "CREATED=$output"
Write-Output "PDF=$pdf"

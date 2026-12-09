$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject PowerPoint.Application
$app.Visible = -1
$app.DisplayAlerts = 1

$sdBase = '\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\output\EAGLE-3 Profiling - warm3 B2K2 vs B8K8-final.pptx'
$simPath = 'C:\Users\Administrator\Desktop\Calibrating FlashGPU-Sim on the RTX 3070 Ti Laptop and RTX 4060.pptx'
$output = '\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\output\Simulator Calibration and EAGLE-3 Profiling - Combined.pptx'
$pdf = '\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\output\Simulator Calibration and EAGLE-3 Profiling - Combined.pdf'

if (Test-Path -LiteralPath $output) { Remove-Item -LiteralPath $output -Force }
if (Test-Path -LiteralPath $pdf) { Remove-Item -LiteralPath $pdf -Force }
$pres = $app.Presentations.Open($sdBase, $false, $false, $false)
$pres.SaveAs($output, 24)
for ($i = $pres.Slides.Count; $i -ge 3; $i--) { $pres.Slides.Item($i).Delete() }

function C([int]$r,[int]$g,[int]$b) { return ($r + ($g -shl 8) + ($b -shl 16)) }
$Purple = C 112 41 166
$Purple2 = C 152 103 190
$PurpleLight = C 221 207 235
$Gray = C 98 92 101
$GrayLight = C 198 194 201
$Dark = C 34 32 36
$Blue = C 64 120 180
$Orange = C 205 118 65
$Green = C 74 137 112
$Pale = C 246 242 249
$White = C 255 255 255
$Font = 'Cambria'

function Clear-Slide($slide) {
    for ($i = $slide.Shapes.Count; $i -ge 1; $i--) { $slide.Shapes.Item($i).Delete() }
    $slide.Background.Fill.ForeColor.RGB = $White
}
function Add-Txt($slide,[string]$text,[double]$x,[double]$y,[double]$w,[double]$h,[double]$size,[int]$color,[bool]$bold=$false) {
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
    return $tb
}
function Add-Rect($slide,[double]$x,[double]$y,[double]$w,[double]$h,[int]$fill) {
    $sh = $slide.Shapes.AddShape(1,$x,$y,$w,$h)
    $sh.Fill.ForeColor.RGB = $fill
    $sh.Line.Visible = 0
}
function Add-Line($slide,[double]$x1,[double]$y1,[double]$x2,[double]$y2,[int]$color,[double]$weight=1) {
    $sh = $slide.Shapes.AddLine($x1,$y1,$x2,$y2)
    $sh.Line.ForeColor.RGB = $color; $sh.Line.Weight = $weight
}
function Add-PageNumber($slide,[int]$n) {
    [void](Add-Txt $slide "$n" 907 514 24 17 10 $Gray $false)
}
function Add-SectionSlide([int]$index,[string]$part,[string]$title,[string]$subtitle,[string]$descriptor) {
    $s = $pres.Slides.Add($index,12)
    $s.Background.Fill.ForeColor.RGB = $White
    Add-Rect $s 58 77 7 365 $Purple
    [void](Add-Txt $s $part 88 112 260 35 17 $Purple $true)
    [void](Add-Txt $s $title 88 178 790 90 34 $Dark $true)
    [void](Add-Txt $s $subtitle 90 282 770 57 20 $Gray $false)
    Add-Line $s 90 373 850 373 $PurpleLight 1.4
    [void](Add-Txt $s $descriptor 90 394 760 33 14 $Purple $true)
    Add-PageNumber $s $index
    return $s
}
function Add-SummarySlide($s) {
    Clear-Slide $s
    [void](Add-Txt $s 'A two-part study of GPU execution' 52 38 850 42 26 $Purple $true)
    [void](Add-Txt $s 'Part 1 validates a cycle-level simulator; Part 2 follows speculative decoding from throughput down to GPU launches.' 54 90 850 42 15 $Gray $false)
    Add-Line $s 54 151 906 151 $PurpleLight 1.2
    [void](Add-Txt $s 'PART 1' 57 179 120 20 12 $Purple $true)
    [void](Add-Txt $s 'Simulator calibration' 57 211 390 30 21 $Dark $true)
    [void](Add-Txt $s 'Compare FlashGPU-Sim cycle predictions with hardware measurements on RTX 3070 Ti Laptop and RTX 4060.' 57 251 390 75 14 $Gray $false)
    [void](Add-Txt $s '64 / 64 outputs validated per GPU' 57 337 390 24 13 $Purple $true)
    [void](Add-Txt $s 'RTX 3070 Ti overall cycle MAPE: 13.43%' 57 365 390 20 11 $Gray $false)
    Add-Line $s 480 184 480 399 $PurpleLight 1.2
    [void](Add-Txt $s 'PART 2' 520 179 120 20 12 $Purple $true)
    [void](Add-Txt $s 'Hierarchical EAGLE-3 profiling' 520 211 390 30 21 $Dark $true)
    [void](Add-Txt $s 'Compare EAGLE-3 with AR from end-to-end behavior through phases, layer activity, exact kernels, and NCU counters.' 520 251 390 75 14 $Gray $false)
    [void](Add-Txt $s 'B2K2: 1.61x speedup; B8K8: 0.50x' 520 337 390 24 13 $Purple $true)
    [void](Add-Txt $s 'Acceptance falls from 48.7% to 15.7% at B8K8' 520 365 390 20 11 $Gray $false)
    Add-Line $s 54 431 906 431 $PurpleLight 1
    [void](Add-Txt $s 'Shared contribution: pair software-level predictions and measurements, then use profiling evidence to explain where GPU execution cost accumulates.' 57 449 845 42 13 $Dark $true)
    Add-PageNumber $s 2
}
function Add-FinalSlide($s) {
    Clear-Slide $s
    [void](Add-Txt $s 'What the two parts establish' 52 40 850 42 26 $Purple $true)
    [void](Add-Txt $s 'Two complementary views connect predicted cycles with measured execution behavior.' 54 91 840 28 15 $Gray $false)
    $rows = @(
      @{Y=159;Tag='PART 1';Title='Calibration makes cycle-level simulation more credible.';Detail='64/64 output checks passed on each GPU; RTX 3070 Ti overall cycle MAPE reached 13.43%.'},
      @{Y=242;Tag='PART 2';Title='Speculation helps only when saved target work repays draft and verification cost.';Detail='InstructCoder: EAGLE-3 is 1.61x at B2K2 and 0.50x at B8K8 vs. AR.'},
      @{Y=325;Tag='TOGETHER';Title='Use simulation to form hypotheses, then profiling to locate real execution costs.';Detail='Future work: calibrate richer workloads and test graph-enabled inference across both levels.'}
    )
    foreach($r in $rows){
      Add-Line $s 56 ($r.Y+62) 904 ($r.Y+62) $PurpleLight 0.8
      [void](Add-Txt $s $r.Tag 57 $r.Y 120 18 11 $Purple $true)
      [void](Add-Txt $s $r.Title 185 $r.Y 700 23 15 $Dark $true)
      [void](Add-Txt $s $r.Detail 185 ($r.Y+29) 700 25 11 $Gray $false)
    }
    Add-PageNumber $s 20
}
function Add-ThanksSlide($s) {
    Clear-Slide $s
    Add-Rect $s 58 90 7 360 $Purple
    [void](Add-Txt $s 'Thank you' 91 181 770 60 42 $Purple $true)
    [void](Add-Txt $s 'Questions and discussion' 93 263 700 34 21 $Dark $false)
    Add-Line $s 93 328 850 328 $PurpleLight 1.2
    [void](Add-Txt $s 'Simulator calibration  |  Hierarchical profiling of EAGLE-3' 94 351 720 28 14 $Gray $false)
    Add-PageNumber $s 21
}
function Restyle-ImportedSlide($slide,[int]$page) {
    $slide.Background.Fill.ForeColor.RGB = $White
    foreach($shape in $slide.Shapes){
      try {
        if($shape.HasTextFrame -and $shape.TextFrame.HasText){
          $range=$shape.TextFrame.TextRange
          $old=[int]$range.Font.Color.RGB
          $range.Font.Name=$Font
          if($shape.Top -lt 105 -and $range.Font.Size -ge 25){$range.Font.Color.RGB=$Purple;$range.Font.Bold=-1}
          elseif($old -eq (C 0 111 115) -or $old -eq (C 0 128 128) -or $old -eq (C 0 120 120)){$range.Font.Color.RGB=$Purple}
          elseif($range.Font.Size -lt 12){$range.Font.Color.RGB=$Gray}
          elseif($range.Font.Bold -ne 0){$range.Font.Color.RGB=$Dark}
          else{$range.Font.Color.RGB=$Gray}
        }
        if($shape.HasTable){
          $table=$shape.Table
          for($row=1;$row -le $table.Rows.Count;$row++){
            for($col=1;$col -le $table.Columns.Count;$col++){
              $cell=$table.Cell($row,$col)
              $cell.Shape.TextFrame.TextRange.Font.Name=$Font
              if($row -eq 1){
                $cell.Shape.Fill.ForeColor.RGB=$Purple
                $cell.Shape.TextFrame.TextRange.Font.Color.RGB=$White
                $cell.Shape.TextFrame.TextRange.Font.Bold=-1
              } else {
                $cell.Shape.Fill.ForeColor.RGB= $(if($row % 2 -eq 0){$Pale}else{$White})
                $cell.Shape.TextFrame.TextRange.Font.Color.RGB=$Dark
              }
            }
          }
        }
        if($shape.Type -eq 1 -or $shape.Type -eq 9){
          try {
            $fc=[int]$shape.Fill.ForeColor.RGB
            if($fc -eq (C 16 37 58)){$shape.Fill.ForeColor.RGB=$Purple}
            elseif($fc -eq (C 0 111 115)){$shape.Fill.ForeColor.RGB=$Purple}
            elseif($fc -eq (C 143 168 191)){$shape.Fill.ForeColor.RGB=$Purple2}
            elseif($fc -eq (C 230 238 243)){$shape.Fill.ForeColor.RGB=$Pale}
            elseif($fc -eq (C 221 241 239)){$shape.Fill.ForeColor.RGB=$PurpleLight}
          } catch {}
          try {
            $lc=[int]$shape.Line.ForeColor.RGB
            if($lc -eq (C 119 149 168)){$shape.Line.ForeColor.RGB=$Purple2}
          } catch {}
        }
      } catch {}
    }
    Add-PageNumber $slide $page
}

# Rebuild the opening, then place the two project parts in sequence.
Clear-Slide $pres.Slides.Item(1)
$cover=$pres.Slides.Item(1)
Add-Rect $cover 58 80 7 365 $Purple
[void](Add-Txt $cover 'GPU execution, from simulation to profiling' 91 129 785 78 32 $Purple $true)
[void](Add-Txt $cover 'Simulator calibration and hierarchical profiling of speculative decoding' 93 234 760 54 20 $Dark $false)
Add-Line $cover 93 322 850 322 $PurpleLight 1.3
[void](Add-Txt $cover 'FlashGPU-Sim  |  EAGLE-3 vs. autoregressive decoding' 94 345 760 25 14 $Gray $false)
[void](Add-Txt $cover 'RTX 3070 Ti Laptop and RTX 4060  |  December 2026' 94 389 760 25 12 $Gray $false)

Add-SummarySlide $pres.Slides.Item(2)
$part1=Add-SectionSlide 3 'PART 1' 'Simulator calibration' 'Can a cycle-level GPU simulator reproduce measured kernel cycles?' 'FlashGPU-Sim - RTX 3070 Ti Laptop and RTX 4060'
$pres.Slides.InsertFromFile($simPath,3,2,8) | Out-Null
for($i=4;$i -le 10;$i++){Restyle-ImportedSlide $pres.Slides.Item($i) $i}
$part2=Add-SectionSlide 11 'PART 2' 'Hierarchical profiling of EAGLE-3' 'When does speculative decoding help, and where does its execution cost accumulate?' 'AR vs. EAGLE-3 - L0 end-to-end through L4 hardware counters'
$pres.Slides.InsertFromFile($sdBase,11,2,9) | Out-Null
for($i=12;$i -le 19;$i++){
  $s=$pres.Slides.Item($i)
  foreach($sh in $s.Shapes){
    try { if($sh.Left -gt 880 -and $sh.Top -gt 500 -and $sh.TextFrame.HasText){$sh.TextFrame.TextRange.Text="$i"} } catch {}
  }
}
$final=$pres.Slides.Add(20,12); Add-FinalSlide $final
$thanks=$pres.Slides.Add(21,12); Add-ThanksSlide $thanks
$pres.Slides.InsertFromFile($sdBase,21,15,20) | Out-Null
for($i=22;$i -le $pres.Slides.Count;$i++){
  $s=$pres.Slides.Item($i)
  foreach($sh in $s.Shapes){
    try { if($sh.Left -gt 880 -and $sh.Top -gt 500 -and $sh.TextFrame.HasText){$sh.TextFrame.TextRange.Text="$i"} } catch {}
  }
}

$pres.Save()
$pres.SaveAs($pdf,32)
$pres.Close()
$app.Quit()
Write-Output "Created $output"
Write-Output "Created $pdf"

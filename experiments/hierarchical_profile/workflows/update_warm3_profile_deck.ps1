$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject PowerPoint.Application
$app.Visible = -1
$app.DisplayAlerts = 1
$source = '\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\output\EAGLE-3 Profiling - 10 Minute Talk v5_L0-L4-final.pptx'
$output = '\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\output\EAGLE-3 Profiling - warm3 B2K2 vs B8K8-final.pptx'
$pdf = '\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\output\EAGLE-3 Profiling - warm3 B2K2 vs B8K8-final.pdf'
$results = '\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\experiments\hierarchical_profile\results\repeatability\instructcoder_b8k8_warm3_20261209\B2_B8_comparison'
$pres = $app.Presentations.Open($source, $false, $false, $false)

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

function Set-Txt($slide,[string]$name,[string]$text) {
    $slide.Shapes.Item($name).TextFrame.TextRange.Text = $text
}
function Add-Txt($slide,[string]$text,[double]$x,[double]$y,[double]$w,[double]$h,[double]$size=13,[int]$color=$Dark,[bool]$bold=$false,[int]$align=1) {
    $tb = $slide.Shapes.AddTextbox(1,$x,$y,$w,$h)
    $tb.Fill.Visible = 0
    $tb.Line.Visible = 0
    $tb.TextFrame.MarginLeft = 0
    $tb.TextFrame.MarginRight = 0
    $tb.TextFrame.MarginTop = 0
    $tb.TextFrame.MarginBottom = 0
    $tb.TextFrame.WordWrap = -1
    $tb.TextFrame.VerticalAnchor = 1
    $tb.TextFrame.TextRange.Text = $text
    $tb.TextFrame.TextRange.Font.Name = $Font
    $tb.TextFrame.TextRange.Font.Size = $size
    $tb.TextFrame.TextRange.Font.Color.RGB = $color
    $tb.TextFrame.TextRange.Font.Bold = [int]$bold
    $tb.TextFrame.TextRange.ParagraphFormat.Alignment = $align
}
function Add-Rect($slide,[double]$x,[double]$y,[double]$w,[double]$h,[int]$fill,[int]$line=$fill) {
    $sh = $slide.Shapes.AddShape(1,$x,$y,$w,$h)
    $sh.Fill.ForeColor.RGB = $fill
    $sh.Line.ForeColor.RGB = $line
    $sh.Line.Weight = 0.5
}
function Add-Line($slide,[double]$x1,[double]$y1,[double]$x2,[double]$y2,[int]$color,[double]$weight=1) {
    $sh = $slide.Shapes.AddLine($x1,$y1,$x2,$y2)
    $sh.Line.ForeColor.RGB = $color
    $sh.Line.Weight = $weight
}
function Add-BaseSlide([string]$title,[string]$subtitle,[int]$page) {
    $base = $pres.Slides.Item(9)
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
    Set-Txt $copy 'TextBox 20' 'Qwen3-8B-AWQ on RTX 4060 8 GB · vLLM 0.32.0 · InstructCoder'
    return $copy
}

# Update the L3 slide with a larger cross-level kernel-time chart and explain the two vocabulary heads.
$s7 = $pres.Slides.Item(7)
Set-Txt $s7 'TextBox 5' 'L3: Batch size changes the kernel cost of EAGLE-3'
Set-Txt $s7 'TextBox 6' 'Warmup-controlled InstructCoder captures · same eight prompts · decode-only cumulative kernel time.'
for ($i=$s7.Shapes.Count; $i -ge 1; $i--) {
    $sh=$s7.Shapes.Item($i)
    if ($sh.Top -ge 110 -and $sh.Top -lt 490) { $sh.Delete() }
}
Add-Txt $s7 'Decode kernel time per output token (ms)' 56 120 500 22 16 $Dark $true
Add-Rect $s7 670 126 12 12 $Gray $Gray
Add-Txt $s7 'AR' 688 122 48 20 12 $Gray $true
Add-Rect $s7 748 126 12 12 $Purple $Purple
Add-Txt $s7 'EAGLE-3' 766 122 105 20 12 $Purple $true
$kernelRows = @(
    @{Label='B2K2 · AR'; Value=9.68; Color=$Gray},
    @{Label='B2K2 · EAGLE-3'; Value=7.00; Color=$Purple},
    @{Label='B8K8 · AR'; Value=2.53; Color=$Gray},
    @{Label='B8K8 · EAGLE-3'; Value=6.70; Color=$Purple}
)
$ys = @(165,220,275,330)
for ($i=0; $i -lt $kernelRows.Count; $i++) {
    $r=$kernelRows[$i]; $y=$ys[$i]
    Add-Txt $s7 $r.Label 58 ($y+4) 185 26 15 $Dark ($i % 2 -eq 1)
    $width=43.0*$r.Value
    Add-Rect $s7 260 $y $width 31 $r.Color $r.Color
    Add-Txt $s7 ('{0:N2} ms/token' -f $r.Value) (270+$width) ($y+5) 155 22 14 $Dark $true
}
Add-Line $s7 260 371 690 371 $GrayLight 1
foreach ($tick in @(0,2,4,6,8,10)) {
    $x=260+43*$tick
    Add-Line $s7 $x 368 $x 374 $GrayLight 0.75
    Add-Txt $s7 "$tick" ($x-9) 376 25 16 10 $Gray $false 2
}
Add-Txt $s7 'The vocabulary projection uses one CUTLASS symbol for two different heads: AR projects to the target vocab (151,936; grid 8×1187), while EAGLE-3 projects to its 32,000-token draft vocab (grid 8×250). In the B8 trace these were 47 vs. 192 launches, at 4.63 vs. 5.13 ms/launch. The cumulative gap is mainly repeated drafter-head work—not a 4.5× slower individual launch.' 56 410 856 74 12 $Dark $false
Add-Txt $s7 'Kernel sums are GPU activity duration; they are not end-to-end wall time.' 56 484 850 18 10 $Gray $false

# Refresh the matched B2 NCU slide with this warm3 run and cautious interpretation.
$s8=$pres.Slides.Item(8)
Set-Txt $s8 'TextBox 1' 'L4: A matched Marlin launch costs nearly the same at B2K2'
Set-Txt $s8 'TextBox 2' 'InstructCoder B2K2 · exact Marlin signature and 24×1×1 grid · one NCU launch per method.'
Set-Txt $s8 'TextBox 25' 'Matched Marlin GEMM · Grid 24×1×1 · Block 256×1×1'
Set-Txt $s8 'TextBox 28' '56.54 us'
Set-Txt $s8 'TextBox 30' '57.06 us'
Set-Txt $s8 'TextBox 38' '88.15%'
Set-Txt $s8 'TextBox 41' '87.56%'
Set-Txt $s8 'TextBox 50' '24.27%'
Set-Txt $s8 'TextBox 53' '24.05%'
Set-Txt $s8 'TextBox 58' 'At B2K2, the matched launch takes about 57 us in both methods. The counter mix is also close: DRAM throughput is near 88% of peak and SM throughput near 24%.'
Set-Txt $s8 'TextBox 59' 'This single Marlin launch is consistent with high DRAM pressure at B2K2. It does not explain the whole E2E result by itself.'
Set-Txt $s8 'TextBox 60' 'One NCU launch per method. The counters describe this selected kernel only; they do not classify the full decoding workload.'
# Update the horizontal bar fill lengths for the changed B2 measurements.
$s8.Shapes.Item('Rectangle 37').Width = 335*0.8815
$s8.Shapes.Item('Rectangle 40').Width = 335*0.8756
$s8.Shapes.Item('Rectangle 49').Width = 335*0.2427
$s8.Shapes.Item('Rectangle 52').Width = 335*0.2405

# Replace the final conclusion page with one qualitative sentence and one quantitative line per level.
$s9=$pres.Slides.Item(9)
Set-Txt $s9 'TextBox 2' 'Matched warm3 InstructCoder cohort · 48-token warmup × 3 · five paired L0 repeats.'
Set-Txt $s9 'TextBox 4' 'B8K8 reverses the EAGLE-3 throughput gain seen at B2K2.'
Set-Txt $s9 'TextBox 22' 'Same eight prompts, 384 outputs: B2K2 1.61×; B8K8 0.50× vs. AR.'
Set-Txt $s9 'TextBox 7' 'Target verification remains the largest phase; drafting adds measurable cost.'
Set-Txt $s9 'TextBox 23' 'Acceptance 48.7% → 15.7%; B8 AR/E3 each use 55 steps; E3 verify 2.04 s + draft 1.39 s.'
Set-Txt $s9 'TextBox 10' 'Target-layer GPU activity remains broadly distributed across all 36 layers.'
Set-Txt $s9 'TextBox 24' 'Normalized layer-share CV 6.4–8.7%; individual layer shares cluster around 2.5–4.1%.'
Set-Txt $s9 'TextBox 13' 'B8K8 raises EAGLE-3 decode kernel time despite fewer kernel launches.'
Set-Txt $s9 'TextBox 25' 'Kernel ms/output: B2 AR/E3 9.68/7.00; B8 AR/E3 2.53/6.70.'
Set-Txt $s9 'TextBox 16' 'The matched B8 Marlin launch is ~2× longer, without near-peak DRAM throughput.'
Set-Txt $s9 'TextBox 26' '155.7 → 307.7 us; DRAM 33.3% → 17.6%, SM 46.0% → 46.6% (one launch).'
Set-Txt $s9 'TextBox 18' 'Why B8K8 hurts: acceptance falls, draft work grows, and target verification is not amortized enough.'
Set-Txt $s9 'TextBox 19' 'L1 phase sums use three profile repeats; L2/L3 use selected traces; L4 profiles one matched launch. B2 sums four sequential microbatches of the same prompt set.'
# Reduce font a touch on long quantitative lines to keep them inside their rows.
foreach($name in @('TextBox 23','TextBox 24','TextBox 25','TextBox 26')) {
    $s9.Shapes.Item($name).TextFrame.TextRange.Font.Size=10.5
}

# Add five evidence slides, then one concise cross-level "why" summary, after the existing appendices.
$s15=Add-BaseSlide 'L0 · B8K8 erases the EAGLE-3 speedup' 'Same eight prompts · 48 output tokens per request · five paired warm3 repeats; B2 points sum four two-request batches.' 15
Add-Txt $s15 'Throughput for 384 generated tokens (tokens/s)' 56 190 500 22 15 $Dark $true
Add-Rect $s15 622 194 12 12 $Gray $Gray; Add-Txt $s15 'AR' 640 190 45 20 12 $Gray $true
Add-Rect $s15 696 194 12 12 $Purple $Purple; Add-Txt $s15 'EAGLE-3' 714 190 95 20 12 $Purple $true
$through=@(@{Label='B2K2 · AR';Val=68.8;Color=$Gray},@{Label='B2K2 · EAGLE-3';Val=111.0;Color=$Purple},@{Label='B8K8 · AR';Val=241.8;Color=$Gray},@{Label='B8K8 · EAGLE-3';Val=120.7;Color=$Purple})
$yy=@(230,278,342,390)
foreach($i in 0..3){$r=$through[$i];$y=$yy[$i];Add-Txt $s15 $r.Label 60 ($y+4) 190 24 14 $Dark ($i%2 -eq 1);$w=2.25*$r.Val;Add-Rect $s15 260 $y $w 30 $r.Color $r.Color;Add-Txt $s15 ('{0:N0}' -f $r.Val) (270+$w) ($y+5) 55 20 13 $Dark $true}
Add-Txt $s15 'EAGLE-3 / AR speed ratio' 58 443 190 22 12 $Gray $false
Add-Txt $s15 '1.61× at B2K2' 260 440 220 25 18 $Purple $true
Add-Txt $s15 '0.50× at B8K8' 536 440 245 25 18 $Purple $true
Add-Txt $s15 'AR throughput rises about 3.5× from B2 to B8; EAGLE-3 rises only about 1.1×. Every paired repeat generated 384 tokens and matched AR/EAGLE-3 output token IDs on all eight prompts.' 58 474 840 30 11 $Gray $false

$s16=Add-BaseSlide 'L1 · Drafting cost no longer pays back at B8K8' 'Phase totals across 384 output tokens; B2 values sum four sequential microbatches, B8 uses one eight-request batch.' 16
Add-Rect $s16 603 190 12 12 $Purple $Purple; Add-Txt $s16 'Target verification' 621 186 140 20 11 $Purple $true
Add-Rect $s16 765 190 12 12 $Orange $Orange; Add-Txt $s16 'Drafting' 783 186 70 20 11 $Orange $true
Add-Rect $s16 856 190 12 12 $GrayLight $GrayLight; Add-Txt $s16 'Other' 874 186 55 20 11 $Gray $true
$phaseRows=@(
 @{Label='B2K2 · AR';Target=5.52;Draft=0;Other=1.52},
 @{Label='B2K2 · EAGLE-3';Target=2.88;Draft=0.73;Other=0.91},
 @{Label='B8K8 · AR';Target=1.83;Draft=0;Other=0.46},
 @{Label='B8K8 · EAGLE-3';Target=2.04;Draft=1.39;Other=0.53}
)
$ys=@(228,282,342,396)
foreach($i in 0..3){$r=$phaseRows[$i];$y=$ys[$i];Add-Txt $s16 $r.Label 56 ($y+6) 170 24 13 $Dark ($i%2 -eq 1);$x=245
 foreach($part in @(@{V=$r.Target;C=$Purple},@{V=$r.Draft;C=$Orange},@{V=$r.Other;C=$GrayLight})){if($part.V -gt 0){$w=77*$part.V;Add-Rect $s16 $x $y $w 31 $part.C $part.C;$x+=$w}}
 Add-Txt $s16 ('{0:N2} s total' -f ($r.Target+$r.Draft+$r.Other)) ($x+8) ($y+6) 95 20 12 $Dark $true
}
Add-Txt $s16 'Proposal acceptance' 57 451 175 23 12 $Gray $false
Add-Txt $s16 '48.7% · B2K2' 245 448 205 25 17 $Purple $true
Add-Txt $s16 '15.7% · B8K8' 536 448 230 25 17 $Orange $true
Add-Txt $s16 'At B8K8, AR and EAGLE-3 both execute about 55 scheduler steps. Verification stays the largest EAGLE-3 phase, but drafting adds 1.39 s for the same 384 outputs.' 57 480 850 28 10.5 $Gray $false

$s17=Add-BaseSlide 'L2 · Target-layer activity stays broadly distributed' 'Normalized share of projected target-layer GPU activity across all 36 Qwen3 layers.' 17
Add-Txt $s17 'No single layer carries the B8K8 slowdown; all four traces remain close to an even per-layer share.' 56 184 850 24 14 $Dark $true
$layerData=Import-Csv -LiteralPath (Join-Path $results 'L2_layer_distribution.csv')
$series=@(
 @{Key='B2_AR';Label='B2K2 AR';Color=$Gray},
 @{Key='B2_EAGLE3';Label='B2K2 EAGLE-3';Color=$Purple},
 @{Key='B8_AR';Label='B8K8 AR';Color=$Blue},
 @{Key='B8_EAGLE3';Label='B8K8 EAGLE-3';Color=$Orange}
)
foreach($i in 0..3){$x=57+205*$i;Add-Line $s17 $x 218 ($x+18) 218 $series[$i].Color 2;Add-Txt $s17 $series[$i].Label ($x+26) 208 170 20 11 $series[$i].Color $true}
$x0=115;$x1=850;$y0=418;$y1=245;$ymin=2.2;$ymax=4.6
Add-Line $s17 $x0 $y0 $x1 $y0 $Gray 1
Add-Line $s17 $x0 $y1 $x0 $y0 $Gray 1
foreach($tick in @(2.5,3.0,3.5,4.0,4.5)){
 $y=$y0-(($tick-$ymin)/($ymax-$ymin))*($y0-$y1);Add-Line $s17 $x0 $y $x1 $y $GrayLight 0.6;Add-Txt $s17 ('{0:N1}%' -f $tick) 60 ($y-8) 45 16 9 $Gray $false 3
}
foreach($tick in @(0,9,18,27,35)){
 $x=$x0+($tick/35)*($x1-$x0);Add-Line $s17 $x $y0 $x ($y0+5) $Gray 0.7;Add-Txt $s17 "$tick" ($x-12) 423 28 16 9 $Gray $false 2
}
foreach($ser in $series){
 $pts=$layerData|Where-Object {$_.case_group -eq $ser.Key}|Sort-Object {[int]$_.layer}
 $prev=$null
 foreach($row in $pts){
  $x=$x0+([int]$row.layer/35)*($x1-$x0);$v=[double]$row.target_layer_share_pct;$y=$y0-(($v-$ymin)/($ymax-$ymin))*($y0-$y1)
  if($null -ne $prev){Add-Line $s17 $prev.X $prev.Y $x $y $ser.Color 1.4};$prev=@{X=$x;Y=$y}
 }
}
Add-Txt $s17 'Target layer index' 410 441 160 18 10 $Gray $false 2
Add-Txt $s17 'Across B2K2/B8K8 and AR/EAGLE-3, normalized layer-share CV is 6.4–8.7%; shares stay roughly within 2.5–4.1% per layer.' 56 472 850 28 11 $Gray $false

$s18=Add-BaseSlide 'L3 · Kernel cost shifts from AR to EAGLE-3 at B8K8' 'Decode-only CUDA kernel activity normalized by 384 generated tokens; grouped by exact demangled symbol.' 18
Add-Txt $s18 'Cumulative kernel time per output token (ms)' 56 186 450 22 15 $Dark $true
Add-Rect $s18 602 190 12 12 $Gray $Gray;Add-Txt $s18 'AR' 620 186 40 20 11 $Gray $true
Add-Rect $s18 672 190 12 12 $Purple $Purple;Add-Txt $s18 'EAGLE-3' 690 186 90 20 11 $Purple $true
$krows=@(@{Label='B2K2 AR';V=9.68;C=$Gray},@{Label='B2K2 EAGLE-3';V=7.00;C=$Purple},@{Label='B8K8 AR';V=2.53;C=$Gray},@{Label='B8K8 EAGLE-3';V=6.70;C=$Purple})
$ys=@(224,270,324,370)
foreach($i in 0..3){$r=$krows[$i];$y=$ys[$i];Add-Txt $s18 $r.Label 57 ($y+4) 165 20 12 $Dark $false;$w=42*$r.V;Add-Rect $s18 230 $y $w 26 $r.C $r.C;Add-Txt $s18 ('{0:N2}' -f $r.V) (238+$w) ($y+4) 60 18 12 $Dark $true}
Add-Txt $s18 'Vocabulary CUTLASS kernel: same demangled name, different heads' 57 414 840 20 13 $Dark $true
Add-Txt $s18 'AR grid 8×1187 maps to the target vocabulary (151,936). EAGLE-3 grid 8×250 maps to the drafter vocabulary (32,000). At B8 the trace records 47 vs. 192 launches; cumulative time is 218 vs. 985 ms (4.63 vs. 5.13 ms per launch). SD adds repeated draft-head work; these grids are not semantically identical GEMMs.' 57 440 840 66 11 $Gray $false
Add-Txt $s18 'B2K2 kernel sum: 9.68 ms/token AR vs. 7.00 EAGLE-3. B8K8: 2.53 vs. 6.70.' 57 490 840 16 10 $Gray $false

$s19=Add-BaseSlide 'L4 · The matched B8 Marlin launch nearly doubles' 'Exact demangled Marlin signature and grid (24×1×1), one NCU replay per method at each operating point.' 19
Add-Txt $s19 'B2K2 · Marlin launch' 58 190 330 23 15 $Dark $true
Add-Txt $s19 'B8K8 · Marlin launch' 506 190 330 23 15 $Dark $true
Add-Line $s19 470 190 470 439 $GrayLight 1
$cards=@(
 @{X=58;Title='B2K2 AR';Duration='56.54 μs';Dram='88.15%';Sm='24.27%';Stall='2.72'},
 @{X=246;Title='B2K2 EAGLE-3';Duration='57.06 μs';Dram='87.56%';Sm='24.05%';Stall='2.66'},
 @{X=506;Title='B8K8 AR';Duration='155.74 μs';Dram='33.31%';Sm='45.99%';Stall='0.23'},
 @{X=694;Title='B8K8 EAGLE-3';Duration='307.68 μs';Dram='17.59%';Sm='46.57%';Stall='0.21'}
)
foreach($c in $cards){
 Add-Txt $s19 $c.Title $c.X 226 175 20 12 $Purple $true
 Add-Txt $s19 $c.Duration $c.X 255 175 33 22 $Dark $true
 Add-Txt $s19 ('DRAM {0}' -f $c.Dram) $c.X 302 175 18 11 $Dark $false
 Add-Txt $s19 ('SM {0}' -f $c.Sm) $c.X 326 175 18 11 $Dark $false
 Add-Txt $s19 ('Long scoreboard {0}' -f $c.Stall) $c.X 350 175 20 10 $Gray $false
}
Add-Txt $s19 'Interpretation' 58 394 180 22 13 $Dark $true
Add-Txt $s19 'At B2K2 the selected launch takes about the same time in both methods and DRAM throughput is near 88% of peak. At B8K8, EAGLE-3 takes about 2× longer for this matched signature/grid, while DRAM throughput is lower, not saturated. This points to greater per-launch work, but one NCU sample cannot classify the full decode as compute-bound.' 58 420 836 76 11 $Gray $false

$s20=Add-BaseSlide 'Why B8K8 can make speculative decoding slower' 'One result, traced from throughput to phase cost, layer activity, exact kernels, and a matched NCU launch.' 20
$summary=@(
 @{L='L0 · E2E';Q='At B8K8, EAGLE-3 falls below AR throughput.';N='Speedup vs. AR: 1.61× at B2K2; 0.50× at B8K8.'},
 @{L='L1 · Phase';Q='Target verification remains largest, with added drafting cost.';N='Acceptance 48.7% → 15.7%; B8K8 E3: 2.04 s verify + 1.39 s draft.'},
 @{L='L2 · Layer';Q='Target-layer activity remains broadly distributed.';N='Across 36 layers, normalized share CV is 6.4–8.7%; no layer is singled out.'},
 @{L='L3 · Kernel';Q='At B8K8, EAGLE-3 accumulates more kernel time per output token.';N='6.70 vs. 2.53 ms/output token; draft vocabulary head has 192 launches.'},
 @{L='L4 · NCU';Q='The selected B8 Marlin launch is slower for EAGLE-3; DRAM is not saturated.';N='307.7 vs. 155.7 μs; DRAM 17.6% vs. 33.3% peak (one launch each).'}
)
$y=184
foreach($r in $summary){
 Add-Txt $s20 $r.L 58 $y 120 19 12 $Purple $true
 Add-Txt $s20 $r.Q 190 $y 710 19 13 $Dark $true
 Add-Txt $s20 $r.N 190 ($y+20) 710 18 10.5 $Gray $false
 Add-Line $s20 58 ($y+43) 900 ($y+43) $GrayLight 0.6
 $y+=57
}
Add-Txt $s20 'At B8K8, low acceptance and added drafting work outweigh the target work saved; AR benefits more from batching.' 58 473 845 40 12 $Dark $true

$pres.SaveAs($output,24)
$pres.Close()
$app.Quit()
Write-Output "SAVED $output"


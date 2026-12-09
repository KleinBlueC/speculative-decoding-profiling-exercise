$ErrorActionPreference='Stop'
$app=New-Object -ComObject PowerPoint.Application
$app.Visible=-1
$app.DisplayAlerts=1
$path='\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\output\Simulator Calibration and EAGLE-3 Profiling - Combined-CUDA-Graph-Appendix-final.pptx'
$pdf='\\wsl.localhost\Ubuntu\home\feelcoder\AAASecond\codes\speculative_decoding_profiling\output\Simulator Calibration and EAGLE-3 Profiling - Combined-CUDA-Graph-Appendix-final.pdf'
$pres=$app.Presentations.Open($path,$false,$false,$false)

# Slide 17 returns to the original B2K2-only kernel-time distribution.
$s=$pres.Slides.Item(17)
$s.Shapes.Item('TextBox 5').TextFrame.TextRange.Text='L3: Kernel-time distribution at B2K2'
$s.Shapes.Item('TextBox 6').TextFrame.TextRange.Text='Matched InstructCoder prompts · decode-only cumulative GPU kernel time per output token.'
foreach($name in @('TextBox 16','TextBox 19','TextBox 21')) { $s.Shapes.Item($name).Delete() }
foreach($name in @('Rectangle 17')) { if($s.Shapes.Name -contains $name){$s.Shapes.Item($name).Delete()} }
# Remove the B8 AR / EAGLE-3 bars and relabel the B2K2 rows as B2.
foreach($shape in @($s.Shapes)){ if($shape.Name -match '^(Rectangle|TextBox) ' -and $shape.Top -ge 270 -and $shape.Top -lt 365){$shape.Delete()} }
$s.Shapes.Item('TextBox 10').TextFrame.TextRange.Text='AR'
$s.Shapes.Item('TextBox 13').TextFrame.TextRange.Text='EAGLE-3'
$s.Shapes.Item('TextBox 35').TextFrame.TextRange.Text='At B2K2, EAGLE-3 reduces cumulative decode-kernel time per output token versus AR. The vocabulary projection is a single CUTLASS symbol but represents different heads: AR targets the 151,936-token vocabulary; EAGLE-3 uses its 32,000-token draft vocabulary.'
$s.Shapes.Item('TextBox 35').TextFrame.TextRange.Font.Size=11
$s.Shapes.Item('TextBox 36').TextFrame.TextRange.Text='Kernel sums are GPU activity duration, not end-to-end wall time.'

# Slide 19 keeps the cross-level takeaway and adds a small repository footnote.
$s=$pres.Slides.Item(19)
$s.Shapes.Item('TextBox 13').TextFrame.TextRange.Text='EAGLE-3 adds repeated draft-head work; B8K8 accumulates more kernel time per output token.'
$s.Shapes.Item('TextBox 25').TextFrame.TextRange.Text='Kernel ms/output: B2 AR/E3 9.68/7.00; B8 AR/E3 2.53/6.70.'
$s.Shapes.Item('TextBox 19').TextFrame.TextRange.Text='L1 uses three profile repeats; L2/L3 use selected traces; L4 profiles one matched launch. B2 sums four sequential microbatches.'
$note=$s.Shapes.AddTextbox(1,31,535,850,11)
$note.Fill.Visible=0; $note.Line.Visible=0
$note.TextFrame.MarginLeft=0; $note.TextFrame.MarginRight=0; $note.TextFrame.MarginTop=0; $note.TextFrame.MarginBottom=0
$note.TextFrame.TextRange.Text='Code: github.com/KleinBlueC/speculative-decoding-profiling-exercise'
$note.TextFrame.TextRange.Font.Name='Cambria'; $note.TextFrame.TextRange.Font.Size=7
$note.TextFrame.TextRange.Font.Color.RGB=(98 + (92 -shl 8) + (101 -shl 16))

# Slide 20 names concrete simulator/profiling integration and calibration targets.
$s=$pres.Slides.Item(20)
$s.Shapes.Item('TextBox 14').TextFrame.TextRange.Text="Future work`n1. Integrate vLLM with the simulator to model inference features such as KV-cache management and CUDA Graphs.`n2. Calibrate additional kernel families, including CUTLASS GEMM and Marlin GEMM."
$s.Shapes.Item('TextBox 14').TextFrame.TextRange.Font.Size=13

$pres.Save()
$pres.SaveAs($pdf,32)
$pres.Close(); $app.Quit()
Write-Output 'Updated slides 17, 19, and 20.'

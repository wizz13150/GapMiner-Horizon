param(
    [string]$StatePath = 'C:\Gapcoin\run\horizon-test-flag.json',
    [int]$VisibleSeconds = 15
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$state = [pscustomobject]@{ color = 'blue'; label = 'TEST START' }
if (Test-Path -LiteralPath $StatePath) {
    try {
        $state = [IO.File]::ReadAllText($StatePath) | ConvertFrom-Json
    } catch {
        $state = [pscustomobject]@{ color = 'red'; label = 'FLAG STATE ERROR' }
    }
}

$palette = @{
    blue  = [Drawing.Color]::FromArgb(0, 102, 204)
    green = [Drawing.Color]::FromArgb(0, 145, 80)
    red   = [Drawing.Color]::FromArgb(205, 35, 45)
}
$key = ([string]$state.color).ToLowerInvariant()
if (-not $palette.ContainsKey($key)) { $key = 'red' }

$form = New-Object Windows.Forms.Form
$form.FormBorderStyle = [Windows.Forms.FormBorderStyle]::None
$form.StartPosition = [Windows.Forms.FormStartPosition]::Manual
$form.TopMost = $true
$form.ShowInTaskbar = $false
$form.BackColor = $palette[$key]
$form.Size = New-Object Drawing.Size(620, 96)
$screen = [Windows.Forms.Screen]::PrimaryScreen.WorkingArea
$form.Location = New-Object Drawing.Point(($screen.Right - $form.Width - 24), 24)

$label = New-Object Windows.Forms.Label
$label.Dock = [Windows.Forms.DockStyle]::Fill
$label.ForeColor = [Drawing.Color]::White
$label.Font = New-Object Drawing.Font('Segoe UI', 22, [Drawing.FontStyle]::Bold)
$label.TextAlign = [Drawing.ContentAlignment]::MiddleCenter
$label.Text = [string]$state.label
$form.Controls.Add($label)

$timer = New-Object Windows.Forms.Timer
$timer.Interval = [Math]::Max(1000, $VisibleSeconds * 1000)
$timer.Add_Tick({ $timer.Stop(); $form.Close() })
$form.Add_Shown({ $form.Activate(); $timer.Start() })
[void]$form.ShowDialog()

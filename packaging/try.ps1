# Installe SimpleCut comme le ferait quelqu'un, s'en sert, le met à jour, puis le retire.
$ErrorActionPreference = "Stop"
$env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
Remove-Item Env:PYTHON*, Env:Python* -ErrorAction SilentlyContinue
$setup = (Get-ChildItem dist\*.exe).FullName
$folder = "$env:LOCALAPPDATA\Programs\SimpleCut"
$python = "$folder\python\python.exe"

function Install($more = "") {
    # Une machine GitHub est administratrice : /CURRENTUSER retrouve le cas d'un compte ordinaire.
    # Sans -Wait, qui attendrait aussi la fermeture de l'application rouverte par l'installateur.
    $done = Start-Process $setup "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /LOG=setup.log $more" -PassThru
    $null = $done.Handle  # sans quoi le code de sortie se perd
    if (-not $done.WaitForExit(300000)) { Get-Content setup.log -Tail 40; throw "l'installation ne finit pas" }
    if ($done.ExitCode -ne 0) { Get-Content setup.log -Tail 40; throw "l'installation a échoué" }
}
function Check($what) { if ($LASTEXITCODE -ne 0) { throw "échec : $what" } }
# Ce que fait une application qui ne montre pas sa fenêtre : ses fenêtres, puis où elle en est.
function Explain($app) {
    Add-Type -TypeDefinition @"
using System; using System.Text; using System.Runtime.InteropServices;
public static class Windows {
    delegate bool Seen(IntPtr window, IntPtr more);
    [DllImport("user32.dll")] static extern bool EnumWindows(Seen seen, IntPtr more);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr window, out uint process);
    [DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr window);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetWindowText(IntPtr window, StringBuilder text, int size);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)] static extern int GetClassName(IntPtr window, StringBuilder text, int size);
    public static void Show(uint wanted) {
        EnumWindows((window, more) => {
            uint process; GetWindowThreadProcessId(window, out process);
            if (process == wanted) {
                var title = new StringBuilder(200); GetWindowText(window, title, 200);
                var kind = new StringBuilder(200); GetClassName(window, kind, 200);
                Console.WriteLine("  fenêtre « " + title + " », " + kind + ", visible : " + IsWindowVisible(window));
            }
            return true;
        }, IntPtr.Zero);
    }
}
"@
    [Windows]::Show($app.Id)
    "  processeur : {0:N1} s, répond : {1}" -f $app.CPU, $app.Responding | Write-Host
    $app | Stop-Process -Force
    $code = "import faulthandler, runpy, sys; faulthandler.dump_traceback_later(25, exit=True); sys.argv = ['simplecut']; runpy.run_module('simplecut', run_name='__main__')"
    Start-Process $python "-c `"$code`"" -NoNewWindow -Wait -RedirectStandardError plainte.txt
    Get-Content plainte.txt -Tail 60 | Write-Host
}
function Open($arguments) {
    $app = Start-Process "$folder\python\SimpleCut.exe" $arguments -PassThru
    foreach ($i in 1..40) {
        Start-Sleep 1
        $app.Refresh()
        if ($app.HasExited) { throw "l'application s'est fermée" }
        if ($app.MainWindowTitle -match "SimpleCut|Accueil") { break }
    }
    if ($app.MainWindowTitle -notmatch "SimpleCut|Accueil") { Explain $app }
    if ($app.MainWindowTitle -notmatch "SimpleCut|Accueil") { throw "aucune fenêtre : $($app.MainWindowTitle)" }
    Write-Host "Fenêtre : $($app.MainWindowTitle)"
    $app | Stop-Process -Force
    $app.WaitForExit()
}

Install
"{0:N0} Mo installés" -f ((Get-ChildItem $folder -Recurse -File | Measure-Object Length -Sum).Sum / 1MB)
$links = "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\SimpleCut.lnk", "$env:USERPROFILE\Desktop\SimpleCut.lnk"
foreach ($link in $links) { if (-not (Test-Path $link)) { throw "raccourci absent : $link" } }
Open "-m simplecut"

& $python -c "import sys, simplecut, sounddevice, pillow_heif, moderngl; from PySide6 import QtSvg, QtOpenGLWidgets; assert all('SimpleCut' in p for p in sys.path), sys.path"
Check "les bibliothèques"
$formats = & $python -m simplecut formats  # coupé par un tube, il rendrait une erreur
Check "les formats"
$formats | Select-Object -First 3

# Une vraie conversion, par le processus que lance l'application.
@"
import wave
with wave.open('son.wav', 'wb') as f:
    f.setnchannels(1); f.setsampwidth(2); f.setframerate(48000); f.writeframes(bytes(96000))
"@ | & $python -
& $python -m simplecut convert son.wav --format son-flac --to sortie
Check "la conversion"
if (-not (Get-ChildItem sortie\*.flac)) { throw "pas de fichier converti" }

# Chaque encodeur vidéo : la carte graphique, celui de Windows, puis ceux du processeur.
& $python (Join-Path $PSScriptRoot "encoders.py")
Check "les encodeurs vidéo"

# Le programme sans console rend aussi ses réponses, et le module des sous-titres se télécharge.
$started = New-Object System.Diagnostics.ProcessStartInfo "$folder\python\SimpleCut.exe", "-m pip install --disable-pip-version-check faster-whisper"
$started.RedirectStandardOutput = $true; $started.UseShellExecute = $false
$run = [System.Diagnostics.Process]::Start($started)
$said = $run.StandardOutput.ReadToEnd(); $run.WaitForExit()
if ($run.ExitCode -ne 0 -or $said -notmatch "Successfully installed") { throw "pip : $said" }

# Un double-clic sur un projet passe par cette commande.
$command = (Get-ItemProperty "HKCU:\Software\Classes\SimpleCut.Projet\shell\open\command")."(default)"
if ($command -notmatch "SimpleCut.exe.*%1") { throw "association absente : $command" }

# Mise à jour : une vieille bibliothèque disparaît, un module téléchargé reste.
New-Item "$folder\python\Lib\site-packages\numpy-0.1.dist-info" -ItemType Directory | Out-Null
New-Item "$folder\python\Lib\site-packages\av.libs\libx264-165-ancien.dll" -ItemType File -Force | Out-Null
New-Item "$folder\python\Lib\site-packages\simplecut\vieux.py" -ItemType File | Out-Null
Install "/relaunch=1"
Start-Sleep 15
$back = Get-Process SimpleCut -ErrorAction SilentlyContinue
if (-not $back) { throw "l'application ne s'est pas rouverte après la mise à jour" }
$back | Stop-Process -Force
Start-Sleep 2
if (Test-Path "$folder\python\Lib\site-packages\numpy-0.1.dist-info") { throw "ancienne bibliothèque gardée" }
if (Test-Path "$folder\python\Lib\site-packages\simplecut\vieux.py") { throw "ancien code gardé" }
if (Get-ChildItem $folder -Recurse -Filter "*x26?*.dll") { throw "x264 ou x265 encore là" }
& $python -c "import faster_whisper, numpy, av"
Check "les modules après la mise à jour"
Open "-m simplecut"

$kept = "$env:LOCALAPPDATA\SimpleCut\temoin.txt"
New-Item $kept -ItemType File -Force | Out-Null
Start-Process "$folder\unins000.exe" "/VERYSILENT /SUPPRESSMSGBOXES /NORESTART" -Wait
foreach ($i in 1..30) { if (-not (Test-Path "$folder\python")) { break }; Start-Sleep 1 }
if (Test-Path "$folder\python") { throw "la désinstallation laisse des fichiers" }
if (-not (Test-Path $kept)) { throw "la désinstallation efface les réglages" }
Write-Host "Installation, utilisation, mise à jour et désinstallation : tout est bon."
exit 0

; Installateur Windows de SimpleCut. Voir build.py, qui prépare build\installer.
#define Build "..\build\installer"
#include Build + "\version.iss"
#include Build + "\clean.iss"

[Setup]
; Ne jamais changer : c'est ce qui reconnaît une version déjà installée.
AppId={{7E0B7F0E-5C0B-4B7C-9E57-2C3E8B0D5A41}
AppName=SimpleCut
AppVersion={#Version}
AppVerName=SimpleCut {#Version}
AppPublisher=Gaëtan Lecolloëc (g70333)
AppCopyright=Copyright © 2026 Gaëtan Lecolloëc (g70333)
VersionInfoVersion={#Version}
; Pour l'utilisateur seul : aucun mot de passe d'administrateur, et le dossier reste modifiable
; pour les modules téléchargés à la demande.
PrivilegesRequired=lowest
DefaultDirName={autopf}\SimpleCut
DisableProgramGroupPage=yes
DisableDirPage=auto
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=4
OutputDir=..\dist
OutputBaseFilename=SimpleCut-{#Version}-installation
SetupIconFile=simplecut.ico
UninstallDisplayIcon={app}\simplecut.ico
UninstallDisplayName=SimpleCut
WizardStyle=modern
ChangesAssociations=yes
CloseApplications=yes

[Languages]
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"

[Tasks]
Name: "desktop"; Description: "{cm:CreateDesktopIcon}"

[Files]
Source: "{#Build}\python\*"; DestDir: "{app}\python"; Flags: recursesubdirs ignoreversion
Source: "{#Build}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Build}\NOTICE.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Build}\licences\*"; DestDir: "{app}\licences"; Flags: recursesubdirs ignoreversion
Source: "{#Build}\NOUVEAUTES.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Build}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Build}\docs\*"; DestDir: "{app}\docs"; Flags: recursesubdirs ignoreversion
Source: "simplecut.ico"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\SimpleCut"; Filename: "{app}\python\SimpleCut.exe"; Parameters: "-m simplecut"; WorkingDir: "{userdocs}"; IconFilename: "{app}\simplecut.ico"; AppUserModelID: "SimpleCut"
Name: "{autodesktop}\SimpleCut"; Filename: "{app}\python\SimpleCut.exe"; Parameters: "-m simplecut"; WorkingDir: "{userdocs}"; IconFilename: "{app}\simplecut.ico"; AppUserModelID: "SimpleCut"; Tasks: desktop

[Registry]
Root: HKA; Subkey: "Software\Classes\.scut\OpenWithProgids"; ValueType: string; ValueName: "SimpleCut.Projet"; ValueData: ""; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\.scut"; ValueType: string; ValueData: "SimpleCut.Projet"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\SimpleCut.Projet"; ValueType: string; ValueData: "Projet SimpleCut"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\SimpleCut.Projet\DefaultIcon"; ValueType: string; ValueData: "{app}\simplecut.ico"
Root: HKA; Subkey: "Software\Classes\SimpleCut.Projet\shell\open\command"; ValueType: string; ValueData: """{app}\python\SimpleCut.exe"" -m simplecut ""%1"""

[Run]
Filename: "{app}\python\SimpleCut.exe"; Parameters: "-m simplecut"; WorkingDir: "{userdocs}"; Description: "{cm:LaunchProgram,SimpleCut}"; Flags: nowait postinstall skipifsilent
; Après une mise à jour demandée depuis l'application, qui s'est fermée pour cela.
Filename: "{app}\python\SimpleCut.exe"; Parameters: "-m simplecut"; WorkingDir: "{userdocs}"; Flags: nowait; Check: Relaunch

[UninstallDelete]
; Les modules téléchargés à la demande sont rangés là aussi. Les projets sont ailleurs.
Type: filesandordirs; Name: "{app}\python"

[Code]
function Relaunch: Boolean;
begin
  Result := ExpandConstant('{param:relaunch|0}') = '1';
end;

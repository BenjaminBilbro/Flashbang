; The Windows installer (Inno Setup 6): Flashbang for the current user, no administrator, into its own folder. Settings,
; logs and models live in %LOCALAPPDATA%\Flashbang, which an update or an uninstall leaves alone. The app updates
; itself by running a newer one of these silently; it starts the app again when it is done.
; Built by installer\build.bat, which passes the front end's version.
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{8F6B1C2E-4F7A-4C1B-9B53-2D1E6A9C0F11}
AppName=Flashbang
AppVersion={#AppVersion}
AppVerName=Flashbang {#AppVersion}
AppPublisher=Flashbang
DefaultDirName={localappdata}\Programs\Flashbang
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=Flashbang-Setup-{#AppVersion}
SetupIconFile=..\fe\flashbang.ico
UninstallDisplayIcon={app}\flashbang-desktop.exe
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=force
RestartApplications=no

[Tasks]
Name: "startup"; Description: "Start Flashbang when I sign in"; Flags: unchecked

[InstallDelete]
; the CUDA 11 runtime that earlier versions installed
Type: files; Name: "{app}\rt\cudart64_110.dll"

[Files]
Source: "..\fe\flashbang-desktop.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\rt\flashbang.exe"; DestDir: "{app}\rt"; Flags: ignoreversion
Source: "..\rt\cudart64_12.dll"; DestDir: "{app}\rt"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"; DestName: "LICENSE.txt"; Flags: ignoreversion
; QFN's, the 35B's, DSF's, GLM's and M5N's expert routing statistics to start from (copied beside the packages when the model first loads)
Source: "expert-stats.bin"; DestDir: "{app}"; Flags: ignoreversion
Source: "expert-stats-35b.bin"; DestDir: "{app}"; Flags: ignoreversion
Source: "expert-stats-dsf.bin"; DestDir: "{app}"; Flags: ignoreversion
Source: "expert-stats-glm.bin"; DestDir: "{app}"; Flags: ignoreversion
Source: "expert-stats-m5n.bin"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Flashbang"; Filename: "{app}\flashbang-desktop.exe"
Name: "{autostartup}\Flashbang"; Filename: "{app}\flashbang-desktop.exe"; Tasks: startup

[Run]
; also after a silent update: the app starts again
Filename: "{app}\flashbang-desktop.exe"; Description: "Start Flashbang"; Flags: nowait postinstall

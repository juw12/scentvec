; scentvec for Windows - per-user installer (no admin rights). build.py compiles it with:
;   iscc /DAppVersion=1.0.0 /DSourceDir=<dist\scentvec> /DOutputDir=<dist> /DIconFile=<build\scentvec.ico> scentvec.iss
; Installs to %LOCALAPPDATA%\Programs\scentvec, adds scentvec to the Start menu (and optionally the desktop) and lists it
; in Settings > Apps. The window keeps its data (what you saved in it) in %LOCALAPPDATA%\scentvec, which
; uninstalling leaves in place so a reinstall finds it again.

#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "dist\scentvec"
#endif
#ifndef OutputDir
  #define OutputDir "dist"
#endif
#ifndef IconFile
  #define IconFile "build\scentvec.ico"
#endif

[Setup]
AppId={{5EF8C0B5-0D9E-5F3C-81D6-1035DAF3AE04}
AppName=scentvec
AppVersion={#AppVersion}
AppVerName=scentvec {#AppVersion}
AppPublisher=Juwen Lie
AppPublisherURL=https://juw12.github.io/scentvec/
AppSupportURL=https://github.com/juw12/scentvec
DefaultDirName={autopf}\scentvec
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir={#OutputDir}
OutputBaseFilename=scentvec-Windows-Setup
SetupIconFile={#IconFile}
UninstallDisplayIcon={app}\scentvec.exe
UninstallDisplayName=scentvec
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=no
SetupLogging=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\scentvec"; Filename: "{app}\scentvec.exe"; Comment: "An embedding model for perfume, running in the page"
Name: "{userdesktop}\scentvec"; Filename: "{app}\scentvec.exe"; Comment: "An embedding model for perfume, running in the page"; Tasks: desktopicon

[Run]
Filename: "{app}\scentvec.exe"; Description: "{cm:LaunchProgram,scentvec}"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "{app}\scentvec.exe"; Parameters: "--stop"; Flags: runhidden waituntilterminated; RunOnceId: "Stopscentvec"

[Code]
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  ResultCode: Integer;
begin
  Result := '';
  { Updating: close an open scentvec window first so its files can be replaced. }
  if FileExists(ExpandConstant('{app}\scentvec.exe')) then
    Exec(ExpandConstant('{app}\scentvec.exe'), '--stop', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Attempt: Integer;
  Folder: String;
begin
  { scentvec.exe ran from this folder a moment ago (--stop above, or a window that was just closed). Windows can
    hold its runtime files for a second or two after it ends, and they would stay behind. Try again for up to
    ten seconds. Only the app's own _internal folder is removed this way, never anything else in the folder;
    what a person saved is kept outside this folder and stays. }
  if CurUninstallStep <> usPostUninstall then
    Exit;
  Folder := ExpandConstant('{app}');
  for Attempt := 1 to 20 do
  begin
    if not DirExists(Folder) then
      Break;
    Sleep(500);
    DelTree(Folder + '\_internal', True, True, True);
    RemoveDir(Folder);
  end;
end;

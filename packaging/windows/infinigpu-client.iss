; Inno Setup script for Infinibay Client (powered by InfiniGPU; per-user install by default, no admin required).
; Pass /DAppVersion=0.1.0 /DBinPath=...\infinigpu-client.exe /DOutputDir=...\dist
; Optional: /DDllsDir=...\dlls (for libusb-1.0.dll / usbredirhost.dll)

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef BinPath
  #define BinPath "..\..\target\release\infinigpu-client.exe"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif
#define AppName "Infinibay Client"
#define AppPublisher "Infinibay"
#define AppURL "https://infinibay.net"
#define AppExeName "infinigpu-client.exe"
#define UsbDkMsi "usbdk\UsbDk_1.0.22_x64.msi"
#define HasUsbDk FileExists(AddBackslash(SourcePath) + UsbDkMsi)

[Setup]
AppId={{8E9E4C4B-6D2C-4F1D-9B78-5B9C4D1E2F10}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
DefaultDirName={localappdata}\Infinibay\Client
DefaultGroupName=Infinibay
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir={#OutputDir}
OutputBaseFilename=Infinibay-Client-{#AppVersion}-win-x64
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible arm64
ArchitecturesInstallIn64BitMode=x64compatible arm64
ChangesAssociations=yes
UninstallDisplayIcon={app}\{#AppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
#if HasUsbDk
Name: "usbdk"; Description: "Install UsbDk driver for USB redirection (requires administrator privileges)"; GroupDescription: "Optional drivers:"; Flags: unchecked; Check: IsWin64
#endif

[Files]
Source: "{#BinPath}"; DestDir: "{app}"; Flags: ignoreversion
#ifdef DllsDir
Source: "{#DllsDir}\*.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
#endif
#if HasUsbDk
Source: "{#UsbDkMsi}"; DestDir: "{tmp}"; Flags: ignoreversion deleteafterinstall skipifsourcedoesntexist; Tasks: usbdk; Check: IsWin64
#endif

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExeName}"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; Tasks: desktopicon

[Registry]
; Canonical infinibay:// URI scheme
Root: HKA; Subkey: "Software\Classes\infinibay"; ValueType: string; ValueName: ""; ValueData: "URL:Infinibay Connection"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\infinibay"; ValueType: string; ValueName: "URL Protocol"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\infinibay\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExeName}"",0"
Root: HKA; Subkey: "Software\Classes\infinibay\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExeName}"" -- ""%1"""

; Legacy infinigpu:// URI scheme
Root: HKA; Subkey: "Software\Classes\infinigpu"; ValueType: string; ValueName: ""; ValueData: "URL:InfiniGPU Connection"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\infinigpu"; ValueType: string; ValueName: "URL Protocol"; ValueData: ""
Root: HKA; Subkey: "Software\Classes\infinigpu\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExeName}"",0"
Root: HKA; Subkey: "Software\Classes\infinigpu\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExeName}"" -- ""%1"""

; .infinibay connection file association
Root: HKA; Subkey: "Software\Classes\.infinibay"; ValueType: string; ValueName: ""; ValueData: "Infinibay.ConnectionFile"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\.infinibay"; ValueType: string; ValueName: "Content Type"; ValueData: "application/x-infinibay-connection"
Root: HKA; Subkey: "Software\Classes\Infinibay.ConnectionFile"; ValueType: string; ValueName: ""; ValueData: "Infinibay Connection File"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\Infinibay.ConnectionFile\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExeName}"",0"
Root: HKA; Subkey: "Software\Classes\Infinibay.ConnectionFile\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#AppExeName}"" -- ""%1"""

[Run]
#if HasUsbDk
Filename: "msiexec.exe"; Parameters: "/i ""{tmp}\UsbDk_1.0.22_x64.msi"" /passive /norestart"; StatusMsg: "Installing UsbDk USB redirection driver..."; Flags: waituntilterminated skipifdoesntexist; Tasks: usbdk; Check: IsWin64 and FileExists(ExpandConstant('{tmp}\UsbDk_1.0.22_x64.msi'))
#endif
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(AppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

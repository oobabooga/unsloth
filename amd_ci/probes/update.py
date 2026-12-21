import argparse, hashlib, json, os, subprocess, tempfile, urllib.request, zipfile
from pathlib import Path

p = argparse.ArgumentParser()
for key in ("state", "checkout", "out"):
    p.add_argument("--" + key)
a = p.parse_args()
hook = (Path(a.checkout)/"studio/src-tauri/windows/hooks.nsh").read_text(encoding="utf8")
hook = hook.split("!macroend",1)[0] + "!macroend\n"
hook = hook.replace("System::Call 'shell32::IsUserAnAdmin() i .r0'", "StrCpy $0 0")
hook = hook.replace('ExecShell "runas" "$EXEPATH" ', 'FileWrite $9 ')
assert "ExecShell" not in hook
with tempfile.TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as temp:
    d = Path(temp)
    z = d/"nsis.zip"
    urllib.request.urlretrieve("https://github.com/tauri-apps/binary-releases/releases/download/nsis-3.11/nsis-3.11.zip", z)
    assert hashlib.sha256(z.read_bytes()).hexdigest()=="c7d27f780ddb6cffb4730138cd1591e841f4b7edb155856901cdf5f214394fa1"
    zipfile.ZipFile(z).extractall(d)
    compiler = next(d.rglob("makensis.exe"))
    script = r'''
!include LogicLib.nsh
!include FileFunc.nsh
!define MAINBINARYNAME dummy
Name "Installer routing test"
OutFile "test.exe"
RequestExecutionLevel user
SilentInstall silent
Var UpdateMode
''' + hook + r'''
Section
  FileOpen $9 "$EXEDIR\trace.txt" w
  @GetOptions} $CMDLINE "/UPDATE" $UpdateMode
  @IfNot} @Errors}
    StrCpy $UpdateMode 1
  @EndIf}
  !insertmacro NSIS_HOOK_PREINSTALL
  ClearErrors
  FileOpen $2 "$INSTDIR\payload" w
  @If} @Errors}
    FileWrite $9 "denied"
  @Else}
    FileClose $2
    FileWrite $9 "written"
  @EndIf}
  FileClose $9
SectionEnd
'''.replace("@", "$"+"{")
    (d/"test.nsi").write_text(script,encoding="utf8")
    subprocess.run([compiler,"/V2","test.nsi"],cwd=d,check=True)
    results = {}
    for name, args in [("normal","/P /UPDATE"),("protected","/P /UPDATE"),("marked","/UNSLOTHRELAUNCH /P /UPDATE"),("manual","/P")]:
        target=d/("Test Folder "+name)
        target.mkdir()
        if name!="normal":
            subprocess.run(["icacls",target,"/deny","*S-1-1-0:(WD)"],check=True)
        try:
            proc=subprocess.run(f'"{d/"test.exe"}" {args} /D={target}',cwd=d,timeout=30)
            results[name+"_rc"]=proc.returncode
            results[name]=(d/"trace.txt").read_text().replace(str(target),"<dir>")
            (d/"trace.txt").unlink()
        finally:
            if name!="normal":
                subprocess.run(["icacls",target,"/remove:d","*S-1-1-0"],check=True)
    Path(a.out).write_text(json.dumps(results))

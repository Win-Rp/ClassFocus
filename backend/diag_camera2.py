"""Match PowerShell camera names to OpenCV indices via DirectShow device paths."""
import cv2
import subprocess
import re

# 1) Get camera names and device paths from PowerShell
cmd = [
    "powershell", "-NoProfile", "-Command",
    "Get-CimInstance Win32_PnPEntity | "
    "Where-Object { $_.PNPClass -eq 'Camera' -or $_.Service -eq 'usbvideo' } | "
    "Select-Object Name, DeviceID | "
    "ConvertTo-Csv -NoTypeInformation"
]
completed = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
print("=== PowerShell CSV ===")
print(completed.stdout)

ps_cameras = []
for line in completed.stdout.strip().splitlines()[1:]:
    parts = line.split('","')
    if len(parts) >= 2:
        name = parts[0].strip('"')
        devid = parts[1].strip('"')
        ps_cameras.append((name, devid))
        print(f"  PS: name=[{name}] devid=[{devid}]")

# 2) OpenCV scan
print("\n=== OpenCV scan ===")
for idx in range(5):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        continue
    ok, frame = cap.read()
    if ok:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"  idx={idx} res={w}x{h}")
    cap.release()

# 3) Try opening by moniker path constructed from DeviceID
print("\n=== Try moniker paths ===")
CLSID_VIDEO = "{E5323777-F976-4f5b-9B55-B94699C46E44}"
for name, devid in ps_cameras:
    # Try different moniker formats
    # Format: @device:pnp:<deviceid_with_backslash>#<instance>
    # WMI: USB\VID_046D&PID_082D&MI_00\8&30D5F64B&0&0000
    # DirectShow uses: USBVID_046D&PID_082D... (without backslash between VID and PID part)
    
    # Try replacing backslash
    path1 = devid.replace("\\", "#")
    moniker1 = f"@device:pnp:{path1}"
    
    cap = cv2.VideoCapture(moniker1, cv2.CAP_DSHOW)
    print(f"  [{name}] moniker1={moniker1} opened={cap.isOpened()}")
    if cap.isOpened():
        ok, _ = cap.read()
        print(f"    read={ok}")
        cap.release()
    
    # Try with forward slash
    path2 = devid.replace("\\", "/")
    moniker2 = f"@device:pnp:{path2}"
    cap = cv2.VideoCapture(moniker2, cv2.CAP_DSHOW)
    print(f"  [{name}] moniker2={moniker2} opened={cap.isOpened()}")
    if cap.isOpened():
        ok, _ = cap.read()
        print(f"    read={ok}")
        cap.release()
    
    # Try raw device path
    cap = cv2.VideoCapture(devid, cv2.CAP_DSHOW)
    print(f"  [{name}] raw={devid} opened={cap.isOpened()}")
    if cap.isOpened():
        ok, _ = cap.read()
        print(f"    read={ok}")
        cap.release()

# 4) Try to get DirectShow device list from registry
print("\n=== Registry DirectShow devices ===")
try:
    import winreg
    # Try to enumerate video input devices
    key_path = r"SOFTWARE\Microsoft\DirectShow\EnumDevices"
    try:
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path)
        print(f"  Found key: {key_path}")
        i = 0
        while True:
            try:
                subkey_name = winreg.EnumKey(key, i)
                print(f"  subkey: {subkey_name}")
                i += 1
            except OSError:
                break
        winreg.CloseKey(key)
    except FileNotFoundError:
        print(f"  Key not found: {key_path}")
except ImportError:
    print("  winreg not available")

"""Quick test: try to match cameras by USB VID/PID between WMI and OpenCV."""
import cv2
import subprocess
import re

# Get WMI camera info with DeviceID
cmd = [
    "powershell", "-NoProfile", "-Command",
    "Get-CimInstance Win32_PnPEntity | "
    "Where-Object { $_.PNPClass -eq 'Camera' -or $_.Service -eq 'usbvideo' } | "
    "Select-Object Name, DeviceID | ConvertTo-Json"
]
r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
import json
wmi_data = json.loads(r.stdout) if r.stdout.strip() else []
if not isinstance(wmi_data, list):
    wmi_data = [wmi_data]

print("=== WMI Cameras ===")
for cam in wmi_data:
    name = cam.get("Name", "")
    devid = cam.get("DeviceID", "")
    # Extract VID/PID
    vid_match = re.search(r'VID_([0-9A-Fa-f]+)', devid)
    pid_match = re.search(r'PID_([0-9A-Fa-f]+)', devid)
    vid = vid_match.group(1) if vid_match else "?"
    pid = pid_match.group(1) if pid_match else "?"
    print(f"  name=[{name}] VID={vid} PID={pid}")

# Now try to get OpenCV camera names via DirectShow property
# OpenCV CAP_DSHOW uses DirectShow internally
# Let's try to read the FriendlyName from the property bag
print("\n=== OpenCV Camera Properties ===")
for idx in range(5):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        continue
    ok, frame = cap.read()
    if not ok:
        cap.release()
        continue
    
    # Try various CAP_PROP to get camera name
    # CAP_PROP_FOURCC - codec
    # CAP_PROP_BACKEND - backend ID  
    backend = cap.get(cv2.CAP_PROP_BACKEND)
    
    # Try to get the camera name via the backend-specific property
    # CAP_DSHOW = 700
    # Try CAP_PROP_OPENCV_ENCODING (not useful but let's see)
    
    # Try setting resolution to max and see which camera supports what
    # C920 supports 1920x1080
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc('M','J','P','G'))
    
    # Try max resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Try reading actual max supported
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    max_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    max_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"  idx={idx}: current={w}x{h} max_attempt={max_w}x{max_h}")
    cap.release()

# Try to use PowerShell to get camera max resolution
print("\n=== Camera Max Resolution via WMI ===")
cmd2 = [
    "powershell", "-NoProfile", "-Command",
    "Get-CimInstance Win32_CameraSettings | Select-Object Name, MaxResolutionWidth, MaxResolutionHeight | ConvertTo-Json"
]
r2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=10)
print(f"  WMI CameraSettings: {r2.stdout[:500] if r2.stdout else 'empty'}")

# Alternative: use DirectShow to get camera friendly name via moniker display name
# Let's try using the graphedt approach
print("\n=== Trying to match by USB VID/PID ===")
# For each OpenCV index, try to read the USB device info
# On Windows, we can use the registry to map device index to USB device
for idx in range(5):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        continue
    ok, _ = cap.read()
    if not ok:
        cap.release()
        continue
    
    # Get current resolution as a fingerprint
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Try to set 1080p - C920 supports it
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    w2 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h2 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    supports_1080p = (w2 == 1920 and h2 == 1080)
    
    print(f"  idx={idx}: default={w}x{h}, 1080p_support={supports_1080p}")
    cap.release()

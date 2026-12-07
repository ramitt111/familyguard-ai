# FamilyGuard AI

FamilyGuard AI is a Raspberry Pi face-detection and recognition prototype with a FastAPI dashboard running on a PC. The Raspberry Pi performs camera capture and AI inference locally; the PC stores profiles and activity and serves the web interface.

> **Prototype notice:** facial recognition is probabilistic. This project should not be used as the sole basis for access control, emergency response, or other safety-critical decisions.

## Dashboard screenshots

The screenshots below show the V2 dashboard with **synthetic demo names, events, and a generated camera placeholder**. They are included to illustrate the interface; they are not real camera captures.

### Overview

![FamilyGuard AI dashboard overview](docs/screenshots/01-dashboard-overview.png)

### Registered identities

![Registered identities screen](docs/screenshots/02-registered-identities.png)

### Activity history

![Activity history screen](docs/screenshots/03-activity-history.png)

### Alerts and weekly rules

![Alerts and weekly rules screen](docs/screenshots/04-alerts-and-weekly-rules.png)

## 1. Choose the version

The two ZIP files contain the same general dashboard concept, but use different communication methods.

| | V1 — Without Firebase | V2 — With Firebase |
|---|---|---|
| Pi-to-PC communication | Direct HTTP requests over the local network | Firebase Realtime Database over HTTPS |
| Network requirement | Pi and PC must be on the same reachable LAN | Pi and PC can be on different networks; both need internet access |
| Profile synchronization | Pi downloads profiles from the PC `/profiles` endpoint | PC publishes profiles to Firebase; Pi downloads changed profile revisions |
| Recognition results | Pi posts results and a JPEG frame to the PC `/detect` endpoint | Pi uploads result data and periodic JPEG snapshots to Firebase |
| PC dependencies | `PC/requirements.txt` | Same, plus `requests` |
| Extra services | None | Firebase Authentication + Realtime Database |
| Setup complexity | Lower | Higher, because Firebase users and rules must be configured |

### V1 architecture

![V1 architecture diagram](docs/screenshots/architecture-v1.png)

The Raspberry Pi requests registered profiles from the PC and sends processed results directly to the PC. The PC dashboard and SQLite database remain local.

### V2 architecture

![V2 architecture diagram](docs/screenshots/architecture-v2.png)

The Raspberry Pi and PC communicate through Firebase. The PC still runs the FastAPI server and hosts the dashboard; **Firebase does not host the dashboard**.

### Which one should I deploy?

- Choose **V1** if the Raspberry Pi and PC will stay on the same private network and you want the simplest setup.
- Choose **V2** if the Raspberry Pi and PC may be on different networks and you are comfortable configuring Firebase Authentication and database rules.

Do not combine files from the two archives. Follow one version's folder structure and deployment steps.

## 2. What the application does

1. **Camera capture:** `Picamera2` captures images from the Raspberry Pi camera.
2. **Face detection:** OpenCV's YuNet model locates faces.
3. **Face recognition:** OpenCV's SFace model creates face features and compares them with registered profiles.
4. **Synchronization:** the Pi sends recognition results to the PC directly (V1) or through Firebase (V2).
5. **Dashboard and storage:** the PC serves the dashboard with FastAPI and stores face profiles, activity, and weekly rules in `familyguard_faces.sqlite3`.

The dashboard includes:

- Camera connection state and latest received image.
- Detected-face and recognized-person counters.
- Registered profile list and sample counts.
- Recent activity and a CSV export.
- Unknown-face and schedule-related alerts.
- Weekly rules for expected locations and time ranges.
- Optional browser voice announcements and light/dark theme controls.

A weekly rule is a **contextual alert**, not geolocation. For example, if a person is expected to be at university and the home camera recognizes them during that time, the app records a schedule-violation event. The code requires three consecutive recognitions and records at most one alert per rule per day. This does not prove where someone is or whether they attended the expected location.

## 3. Repository layout

This combined package contains both complete project versions:

```text
FamilyGuard-AI-Full/
  README.md
  docs/
    screenshots/
  V1-LAN/
    PC/
      dashboard.html
      familyguard_faces.sqlite3
      requirements.txt
      server.py
    PI/
      camera_client.py
      face_detection_yunet_2023mar.onnx       # download separately
      face_recognition_sface_2021dec.onnx     # download separately
  V2-Firebase/
    Firebase/
      database_rules.json
    PC/
      dashboard.html
      familyguard_faces.sqlite3
      firebase_config.json
      firebase_transport.py
      requirements.txt
      server.py
      server - Copie.py                       # extra copy; run server.py
    RaspberryPi/
      camera_client.py
      firebase_config.json
      firebase_transport.py
      pi_cloud.py
      requirements-firebase.txt
      face_detection_yunet_2023mar.onnx       # download separately
      face_recognition_sface_2021dec.onnx     # download separately
```

The ONNX model files are **not included** in either source version. The Pi code expects both files in the same folder as `camera_client.py`; download them using the commands in Section 4.

The package includes the SQLite database supplied in each original archive. Each PC server reads its database from the same folder as `server.py`. Back up the database before making changes and do not overwrite it if you need to preserve existing profile data.

**Credential safety:** the V2 PC `firebase_config.json` has been replaced with a placeholder template in this combined package. Enter your own Firebase project details and PC account credentials before starting V2. The Pi config already uses placeholders. Never publish real credentials or face-profile data.

## 4. Requirements

### PC

- Windows 10/11 or a recent Linux distribution.
- Python **3.10 or newer**.
- Network access to the Raspberry Pi for V1, or internet access to Firebase for V2.

### Raspberry Pi

- Raspberry Pi OS Bullseye or newer.
- A supported Raspberry Pi camera connected and working with Picamera2.
- Python 3 and the OpenCV Python bindings.
- Internet access for V2; same private LAN as the PC for V1.
- Optional: a 16×2 I2C LCD using a PCF8574 backpack at I2C address `0x27`. The camera program can run without the LCD.

### Face-recognition model files

Download the two exact model filenames expected by the code. Run these commands **inside the Pi folder** (`PI/` for V1 or `RaspberryPi/` for V2):

```bash
curl -L -o face_detection_yunet_2023mar.onnx \
  https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

curl -L -o face_recognition_sface_2021dec.onnx \
  https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
```

These model files are from the OpenCV Zoo. Check the model repository and its licence before redistributing the files.

## 5. Install the PC server

Choose one version and open a terminal in its PC directory: `V1-LAN/PC` for V1, or `V2-Firebase/PC` for V2. The combined ZIP already contains both extracted project folders.

### Windows PowerShell

```powershell
# For V1:
cd .\V1-LAN\PC

# For V2 instead, use:
# cd .\V2-Firebase\PC

py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual-environment activation, use Command Prompt and run:

```bat
.venv\Scripts\activate.bat
```

For V2, `PC/requirements.txt` also installs the `requests` package used by the Firebase transport code.

### Start the server

Keep the terminal in the `PC` directory and run:

```powershell
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```

Use `server.py`, not the extra `server - Copie.py` file in the V2 archive.

Open the dashboard on the PC:

```text
http://127.0.0.1:8000
```

Check the health endpoint:

```text
http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "online",
  "service": "FamilyGuard AI"
}
```

To open the dashboard from another device on the same LAN, use the PC's private IPv4 address:

```text
http://<PC_LAN_IP>:8000
```

Find the PC address with `ipconfig` on Windows. For V1, reserve the address in your router or use a stable LAN address so the Pi does not lose the connection.

The server must be started from the `PC` directory because it loads `dashboard.html` and `familyguard_faces.sqlite3` from that directory.

## 6. Prepare the Raspberry Pi

The V2 Pi archive includes `requirements-firebase.txt`, which installs `requests`. The V1 Pi folder does not include a requirements file. Both camera clients also need Picamera2, NumPy, and OpenCV.

Raspberry Pi recommends installing Picamera2 with `apt` so it stays compatible with the system camera and `libcamera` packages.

```bash
sudo apt update
sudo apt full-upgrade -y

sudo apt install -y \
  python3-picamera2 \
  python3-opencv \
  python3-numpy \
  python3-requests \
  python3-venv
```

Create a virtual environment that can see the system-installed Picamera2 and camera libraries:

```bash
cd ~/FamilyGuard/V1-LAN/PI       # V1; use ~/FamilyGuard/V2-Firebase/RaspberryPi for V2

python3 -m venv --system-site-packages .venv
source .venv/bin/activate

python -m pip install --upgrade pip
```

For **V1**:

```bash
python -m pip install requests
```

For **V2**:

```bash
python -m pip install -r requirements-firebase.txt
```

If you use the optional LCD, install its Python library in the same environment:

```bash
python -m pip install RPLCD
```

Enable I2C using `sudo raspi-config` → **Interface Options** → **I2C** if your LCD requires it.

### Check the OpenCV build

The Pi code needs `FaceDetectorYN` and `FaceRecognizerSF`. Check that the installed OpenCV build provides both:

```bash
python -c "import cv2; print(cv2.__version__); print('YuNet:', hasattr(cv2, 'FaceDetectorYN')); print('SFace:', hasattr(cv2, 'FaceRecognizerSF'))"
```

Both feature checks should print `True`. If they do not, install a compatible OpenCV Python wheel in the virtual environment and run the check again:

```bash
python -m pip install opencv-python==4.10.0.84
```

Keep the virtual environment's `--system-site-packages` option so it can still access the OS-installed Picamera2 libraries.

## 7. Deploy V1 — direct LAN connection

### Step 1 — Start the PC server

Complete [Install the PC server](#5-install-the-pc-server) and leave Uvicorn running.

### Step 2 — Find the PC's LAN address

On Windows:

```powershell
ipconfig
```

Find the IPv4 address of the network adapter connected to the same router as the Raspberry Pi.

### Step 3 — Update the Pi server address

Open:

```text
V1-LAN/PI/camera_client.py
```

Near the top of the file, change the `SERVER` value from the sample address to the actual PC address:

```python
SERVER = "http://<PC_LAN_IP>:8000"
```

Do not add a trailing path such as `/detect`; the code adds the endpoint paths itself.

### Step 4 — Check the Windows firewall

Allow inbound TCP port `8000` on the **Private** network profile so the Raspberry Pi can reach the PC. Do not create a public-internet port-forwarding rule.

### Step 5 — Start the camera client

On the Pi, from the `V1-LAN/PI` directory with the virtual environment activated:

```bash
python camera_client.py
```

The client should connect to the PC, download the existing face profiles, start Picamera2, and begin sending recognition results and frames.

**V1 data flow**

- Pi → PC: `POST /detect` with the processed JPEG and recognition results.
- Pi ← PC: `GET /profiles` to download registered face templates.
- Dashboard: served by the PC at port `8000`.

The Pi and PC must be able to reach each other directly over the private network.

## 8. Deploy V2 — Firebase connection

V2 uses Firebase Authentication and Firebase Realtime Database. The PC still runs FastAPI locally; Firebase is only the communication bridge between the PC and Pi.

### Step 1 — Create or select a Firebase project

In the Firebase Console:

1. Select or create a Firebase project.
2. Create a **Realtime Database** and note its database URL.
3. Enable **Email/Password** under Authentication → Sign-in method.
4. Create two separate Authentication users: one for the PC and one for the Raspberry Pi.
5. Copy the UID of each user.

Use separate accounts because the supplied database rules distinguish PC permissions from Pi permissions.

Official guides:
- [Firebase Realtime Database setup](https://firebase.google.com/docs/database/rest/start)
- [Firebase Authentication-aware database rules](https://firebase.google.com/docs/database/security/rules-conditions)

### Step 2 — Publish the database security rules

Open:

```text
V2-Firebase/Firebase/database_rules.json
```

Replace these placeholders with the actual Firebase Authentication UIDs:

- `REPLACE_PC_UID` → UID of the PC account.
- `REPLACE_PI_UID` → UID of the Raspberry Pi account.

Then paste the completed JSON into **Firebase Console → Realtime Database → Rules** and publish it.

The supplied rules are designed to grant:

| Database path | Read permission | Write permission |
|---|---|---|
| `familyguard/profiles` | PC and Pi | PC only |
| `familyguard/camera/latest` | PC only | Pi only |
| `familyguard/camera/frame` | PC only | Pi only |
| Everything else | Denied by default | Denied by default |

Do not replace these rules with public read/write access.

### Step 3 — Configure the PC Firebase account

Edit:

```text
V2-Firebase/PC/firebase_config.json
```

Use your own values. Do not copy credentials from another installation.

```json
{
  "database_url": "https://<YOUR_DATABASE_URL>",
  "api_key": "<YOUR_FIREBASE_WEB_API_KEY>",
  "email": "<PC_AUTH_EMAIL>",
  "password": "<PC_AUTH_PASSWORD>",
  "poll_interval_seconds": 1
}
```

The Web API key is available in the Firebase project settings. The database URL must be the root URL of the Realtime Database, not a child path.

### Step 4 — Configure the Raspberry Pi Firebase account

Edit:

```text
V2-Firebase/RaspberryPi/firebase_config.json
```

Use the same database URL and Web API key, but the **Pi account's** email and password:

```json
{
  "database_url": "https://<YOUR_DATABASE_URL>",
  "api_key": "<YOUR_FIREBASE_WEB_API_KEY>",
  "email": "<PI_AUTH_EMAIL>",
  "password": "<PI_AUTH_PASSWORD>",
  "result_interval_seconds": 1,
  "snapshot_interval_seconds": 30
}
```

Keep both configuration files private. Do not upload them to GitHub or share them in screenshots.

### Step 5 — Start the PC server

From `PC/`, activate the PC virtual environment and run:

```powershell
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```

V2 validates `firebase_config.json` in the `V2-Firebase/PC` directory during application startup and starts a Firebase background worker. If the required fields are missing or invalid, startup will fail.

### Step 6 — Start the Raspberry Pi client

On the Pi, from `V2-Firebase/RaspberryPi/`, activate the virtual environment and run:

```bash
python camera_client.py
```

The Pi starts its camera loop and a background Firebase worker. By default:

- The Pi checks for updated profiles every 15 seconds.
- The PC republishes profiles when their revision changes, checking about every 5 seconds.
- Recognition results are synchronized about once per second.
- JPEG snapshots are sent about every 30 seconds.

These intervals are configurable in the two Firebase configuration files.

**V2 data flow**

- PC → Firebase: registered profile bundle and revision.
- Firebase → Pi: updated profile bundle.
- Pi → Firebase: latest recognition result and periodic JPEG snapshot.
- Firebase → PC: recognition results and new snapshots.
- PC → browser: dashboard over the local FastAPI server.

The Pi does not need the PC's LAN IP in V2. Both devices need outbound internet access to Firebase.

## 9. Verify the deployment

Use this checklist after starting both processes:

- [ ] The PC Uvicorn terminal shows that the server has started.
- [ ] `http://127.0.0.1:8000/health` returns `status: online`.
- [ ] The dashboard opens in a browser.
- [ ] The Pi can access its camera through Picamera2.
- [ ] Both ONNX files are present beside `camera_client.py`.
- [ ] The Pi reports that it has synchronized or loaded profiles.
- [ ] The dashboard changes from camera offline to connected after recent Pi data arrives.
- [ ] The dashboard shows the latest image and recognition results.

For V2, also check the PC and Pi terminals for Firebase sign-in, profile synchronization, and permission errors.

The dashboard considers the camera connected only when it has received recent recognition data. A dashboard that opens successfully does not, by itself, mean the Pi or Firebase connection is working.

## 10. Important limitations found in these source files

These are code-level findings from the supplied ZIP files and should be understood before deployment.

### Face enrollment is not implemented in these builds

The dashboard displays an enrollment form, but in both PC `server.py` files these endpoints return HTTP `501`:

- `POST /enroll/start`
- `POST /enroll/capture`
- `POST /enroll/finish`

Therefore, **the dashboard cannot currently enroll a new face**. Recognition depends on profiles already present in `familyguard_faces.sqlite3` and, for V2, synchronized through Firebase. The enrollment UI should not be treated as a working feature until Pi-side enrollment is implemented.

### The V1 API is not protected by enforced authentication

The V1 server accepts optional `x_api_key` header parameters on some routes, but the supplied code does not validate them. Keep V1 on a trusted private LAN and do not expose port `8000` to the public internet.

### Firebase does not add dashboard login

V2 authenticates the Pi and PC when they access Realtime Database. The FastAPI dashboard itself does not provide a user login. Keep the dashboard on a trusted LAN or behind a properly configured VPN/authenticated reverse proxy.

### Face data is sensitive

The SQLite database contains face-profile data. V2 also synchronizes profile data through Firebase. Restrict access to the database and Firebase project, collect consent from people whose faces are enrolled, and use secure backups and retention policies.

### Schedule alerts are not proof of location

A weekly rule detects a recognized face at the home camera during a configured time window. It does not track a person's location or prove attendance at the expected place. Recognition can be wrong, so alerts must be independently verified.

## 11. Protect local files and credentials

The V2 archive includes a PC Firebase configuration containing a non-placeholder password value. If that value is real or has ever been used, **change that Firebase Authentication password before deployment** and review the account's access.

Do not commit local credentials, face templates, or generated caches. A suitable `.gitignore` starting point is:

```gitignore
.venv/
__pycache__/
*.py[cod]

**/firebase_config.json
**/profiles_cache.json
**/familyguard_faces.sqlite3
```

Keep a separate, encrypted backup of the database if you need to preserve registered profiles.

## 12. Optional: start the Pi client automatically with systemd

After confirming that the client works when started manually, you can create a systemd service on the Raspberry Pi.

Create:

```bash
sudo nano /etc/systemd/system/familyguard-pi.service
```

Use this template and replace the username and directory paths with the actual values on your Pi:

```ini
[Unit]
Description=FamilyGuard AI Raspberry Pi Client
Wants=network-online.target
After=network-online.target

[Service]
Type=simple
User=<YOUR_PI_USERNAME>
WorkingDirectory=/home/<YOUR_PI_USERNAME>/FamilyGuard/V2-Firebase/RaspberryPi
ExecStart=/home/<YOUR_PI_USERNAME>/FamilyGuard/V2-Firebase/RaspberryPi/.venv/bin/python /home/<YOUR_PI_USERNAME>/FamilyGuard/V2-Firebase/RaspberryPi/camera_client.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

For V1, use `/home/<YOUR_PI_USERNAME>/FamilyGuard/V1-LAN/PI` for both `WorkingDirectory` and the `ExecStart` path.

Enable and start the service:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now familyguard-pi
```

View live logs:

```bash
sudo journalctl -u familyguard-pi -f
```

Stop it with:

```bash
sudo systemctl stop familyguard-pi
```

The PC FastAPI server must also be started whenever the dashboard is needed. On Windows, Task Scheduler can be used to launch the Uvicorn command at login or startup.

## 13. Troubleshooting

| Symptom | What to check |
|---|---|
| `Missing model` | Download both ONNX files and place them beside `camera_client.py`. Check spelling and capitalization. |
| `FaceDetectorYN` or `FaceRecognizerSF` missing | Check the OpenCV version and install a compatible OpenCV build in the Pi virtual environment. |
| `Cannot reach PC` in V1 | Confirm the `SERVER` IP, port `8000`, Windows firewall rule, and that both devices are on the same LAN. |
| Dashboard says camera offline | Confirm the Pi client is running and that recent recognition data is reaching the PC or Firebase. |
| Firebase login error | Check that Email/Password sign-in is enabled and that the configured account credentials are correct. |
| Firebase `Permission denied` | Confirm the database URL and replace the PC/Pi UID placeholders in the published rules with the correct Authentication UIDs. |
| Pi camera initialization fails | Check the camera connection, Raspberry Pi OS version, Picamera2 installation, and camera compatibility. |
| Enrollment button returns `501` | This is a known limitation of the supplied source; enrollment has not been implemented in these builds. |
| Dashboard works locally but not from another device | Check the PC's private IP, firewall, and whether the server was started with `--host 0.0.0.0`. |

## 14. Useful official references

- [Raspberry Pi camera software and Picamera2 installation](https://www.raspberrypi.com/documentation/accessories/camera-software.html)
- [Picamera2 project and installation notes](https://github.com/raspberrypi/picamera2)
- [Firebase Realtime Database REST setup](https://firebase.google.com/docs/database/rest/start)
- [Firebase Realtime Database security rules](https://firebase.google.com/docs/database/security/)
- [Firebase REST authentication](https://firebase.google.com/docs/database/rest/auth)
- [OpenCV Zoo — YuNet face detector](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- [OpenCV Zoo — SFace face recognizer](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)

---

**Deployment summary:** start the PC FastAPI server, configure the selected communication method, install the Pi camera dependencies and ONNX models, then run `camera_client.py` on the Raspberry Pi. Use V1 for a direct same-LAN installation or V2 for Firebase-mediated synchronization.

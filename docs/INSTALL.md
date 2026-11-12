# Install on Ubuntu 24.04 / Debian 12+

Versions below were checked on 2026-11-11 and are the combination coral-hub is developed on:

| part | version | where it comes from |
|---|---|---|
| Edge TPU runtime | `libedgetpu1-max` **16.0tf2.19.1-1** (built against TensorFlow 2.19.1, released 2025-09-17) | [feranick/libedgetpu releases](https://github.com/feranick/libedgetpu/releases) (tag `16.0TF2.19.1-1`) |
| TFLite runtime | `ai-edge-litert` **2.3.0** (PyPI, 2026-10-06; wheels for CPython 3.10 to 3.14, manylinux x86-64 and aarch64) | [pypi.org/project/ai-edge-litert](https://pypi.org/project/ai-edge-litert/) |
| Python | 3.12 (Ubuntu 24.04). Debian 12 ships 3.11, which also works: `requires-python >= 3.10` | distro |

Why feranick's build: to my knowledge Google no longer updates its own `libedgetpu` packages, which were built against old
TensorFlow releases. The feranick fork rebuilds the library against current TensorFlow and publishes `.deb` packages for
Debian 11/12/13 and Ubuntu 22.04/24.04 on amd64, arm64 and armhf. Its release page lists the `std` and `max` variants of
`libedgetpu1` plus `libedgetpu-dev`; its notes say to use `ai-edge-litert` (the page named v2.0.2 when checked; 2.3.0 is
the version coral-hub currently runs on, with this exact runtime build) or the older `tflite_runtime`,
and that models should be trained with TensorFlow 2.11.1 to 2.19.1.

**`max` vs `std`**: both are the same library; `max` runs the Edge TPU at its maximum clock, `std` at the reduced default.
`max` is faster and hotter. The numbers in the README were measured with `max`. Install one of them, not both.

## 1. Get the Coral on the bus

Plug the USB Accelerator into a **USB 3** port (a blue port / `5000M` in `lsusb -t`) with a data-capable cable; a USB 2
port works but is much slower at moving weights and images. Before any program opens it, it shows up as `1a6e:089a
Global Unichip Corp.`; once the runtime loads the firmware it re-appears as `18d1:9302 Google Inc.` (this is normal and
is why the udev rule below lists both).

```bash
lsusb | grep -Ei '1a6e:089a|18d1:9302'
```

## 2. Runtime library

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip curl ca-certificates
# amd64 on Ubuntu 24.04; for others pick the matching asset name (see the table below)
curl -fLO "https://github.com/feranick/libedgetpu/releases/download/16.0TF2.19.1-1/libedgetpu1-max_16.0tf2.19.1-1.ubuntu24.04_amd64.deb"
sudo apt install -y ./libedgetpu1-max_16.0tf2.19.1-1.ubuntu24.04_amd64.deb
```

Asset naming (from the release page): `libedgetpu1-{max|std}_16.0tf2.19.1-1.<distro>_<arch>.deb` with `<distro>` one of
`bullseye`, `bookworm`, `trixie`, `ubuntu22.04`, `ubuntu24.04` and `<arch>` one of `amd64`, `arm64`, `armhf`. So Debian 12
on a Raspberry Pi 5 is `libedgetpu1-max_16.0tf2.19.1-1.bookworm_arm64.deb`. Check the release page for a newer tag first.
`libedgetpu-dev` (headers) is not needed to run coral-hub.

The package installs `libedgetpu.so.1`; coral-hub loads it by that name. Verify: `ldconfig -p | grep edgetpu`.

## 3. USB permissions

The library must be able to open the USB device. Either run the hub as root, or install the udev rule and a service user:

```bash
sudo install -m 644 deploy/71-coral-usb.rules /etc/udev/rules.d/
sudo udevadm control --reload && sudo udevadm trigger
```

The rule gives the device `MODE="0666"` before and after the firmware load (both IDs). Replug the Coral after installing it.

## 4. coral-hub

```bash
sudo python3 -m venv /opt/coral/venv
sudo /opt/coral/venv/bin/pip install ai-edge-litert==2.3.0     # or without the pin for the newest
git clone https://github.com/gradyhnichols/coral-hub && cd coral-hub
sudo /opt/coral/venv/bin/pip install .
sudo mkdir -p /opt/coral/models && sudo env CORAL_MODELS=/opt/coral/models PATH="/opt/coral/venv/bin:$PATH" bash scripts/get-models.sh --all
/opt/coral/venv/bin/python -c "from ai_edge_litert import interpreter as i; i.load_delegate('libedgetpu.so.1'); print('delegate ok')"
```

The last line proves the runtime, the library and the USB permission fit together; with no Coral plugged in it fails with
a "Failed to load delegate" style error, which is the thing to fix first.

`get-models.sh` with no option fetches the Google models, the two YOLOv9 builds and ReLU-CLIP; every file is checked
against a pinned sha256 and the script stops on a mismatch. Read the license notes at the top of that script (the YOLOv9
weights are GPL-3.0). `--all` (used above) adds the test images that the watchdog and `tests/smoke.py` need. Use
`--google`, `--yolo`, `--reluclip`, `--testimg` to pick, and `--dir` to put models elsewhere. The venv on `PATH` supplies
the `python3` with numpy that `--reluclip` uses to convert the text sets.

## 5. Service

The unit runs the hub as an unprivileged `coral` user, not root: the udev rule already makes the USB node world
read/write, and a service that parses untrusted images and archives should not hold root. Create the user once:

```bash
sudo useradd --system --uid 990 --home-dir /var/lib/coral --shell /usr/sbin/nologin coral
sudo chown -R coral:coral /opt/coral/testimg 2>/dev/null || true   # only if you want the hub to own its test images
```

Why `--uid 990`: any fixed system uid works; a fixed one makes the uid mapping in an unprivileged container (see
PROXMOX-LXC.md) predictable. `UMask=0007` means results, job state and stats are readable by the `coral` group and nobody
else. The hub reads images through `CORAL_PATH_ROOTS` (default `/opt/coral/testimg`); the unit makes the whole file system
read-only except `/run/coral` and `/var/lib/coral`, so list any other output directory in `ReadWritePaths=` and add the
directories your photos live in to `CORAL_PATH_ROOTS` (they must be readable by `coral`).

```bash
sudo install -m 644 deploy/coral-hub.service /etc/systemd/system/coral-hub.service
echo 'CORAL_PATH_ROOTS=/opt/coral/testimg:/srv/photos' | sudo tee /etc/default/coral-hub   # optional settings, see README
sudo systemctl daemon-reload && sudo systemctl enable --now coral-hub
journalctl -u coral-hub -n 20 --no-pager
sudo /opt/coral/venv/bin/coral health
sudo /opt/coral/venv/bin/python tests/smoke.py          # on-hardware check; set CORAL_TESTIMG if you used another dir
```

To let another local user talk to the hub, add them to the `coral` group (the socket is mode 660, owned `coral:coral`). The socket is
`/run/coral/hub.sock` (`RuntimeDirectory=coral`). The service warms the default detector at start, which is what boots
the Coral's firmware; expect 2 to 3 seconds before the first answer.

**What has been tested, and the fallback.** As of 2026-11-11 the unit passes `systemd-analyze verify`, and the hub starts
and answers under exactly its sandbox settings (`UMask=0007`, `NoNewPrivileges`, `ProtectSystem=strict`,
`ProtectHome=read-only`, `PrivateTmp`, an unprivileged user) in an unprivileged Proxmox LXC container with `nesting=1`, but
**without a Coral**. It has not yet been run with the USB Accelerator attached, on a plain host or in a container with the
USB bus passed through. If the hub does not start or cannot open the device, read `journalctl -u coral-hub -n 50` and relax
the sandbox one step at a time with a drop-in (do not edit the shipped file):

```bash
sudo systemctl edit coral-hub        # add the three lines below, save, then: sudo systemctl restart coral-hub
#   [Service]
#   PrivateTmp=no
#   ProtectSystem=full
#   ProtectHome=no
sudo systemctl revert coral-hub      # removes the drop-in again
```

- `status=226/NAMESPACE`: systemd could not build the sandbox. In a Proxmox container, turn on the container's `nesting`
  feature (Options, Features; `features: nesting=1` in `/etc/pve/lxc/<CTID>.conf`) and restart it, or use the drop-in.
- `Permission denied` on the socket directory, the state directory or a job output directory: add that directory to
  `ReadWritePaths=` in the drop-in.
- The device cannot be opened: check the udev rule (section 3) and `ls -l /dev/bus/usb/*/*` (the Coral's node must be
  `crw-rw-rw-`). Running the hub as root (`User=root` and `Group=root` in the drop-in) is the last resort: it gives up the
  protection this unit adds.

## 6. Watchdog (optional, recommended)

```bash
sudo install -m 755 watchdog/coral-watchdog.sh /usr/local/sbin/
sudo install -m 644 watchdog/coral-watchdog.service watchdog/coral-watchdog.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now coral-watchdog.timer
cat /run/coral-watchdog/status; tail /var/log/coral-watchdog.log
```

It needs `curl`, and the test image `CORAL_CHECK_IMAGE` (default `/opt/coral/testimg/cat.bmp`, installed by
`get-models.sh --testimg`) plus the classifier `mobilenet_v2_1.0_224` (installed by `--google`). Settings are read from
`/etc/default/coral-watchdog` (`watchdog/coral-watchdog.env.example`).

## Troubleshooting

- `Failed to load delegate`: library not installed, wrong architecture package, or no permission on the USB device (udev rule, replug).
- `lsusb` shows `1a6e:089a` forever: the firmware never loaded. Nothing has opened the device yet, or the runtime cannot
  open it. Start the hub and watch `coral health`.
- Works at first, then every request times out: the USB pipe wedged. The watchdog fixes that; by hand: `systemctl restart
  coral-hub`, then re-authorise the port (`echo 0 > /sys/bus/usb/devices/<port>/authorized; sleep 3; echo 1 > ...`).
- Slow: check `usb_speed_mbps` in `coral health` (5000 = USB 3, 480 = USB 2) and the model size against the 8 MB cache (README).

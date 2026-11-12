# Running coral-hub in an unprivileged Proxmox LXC container

This is the layout coral-hub was built for: the Coral sits on the Proxmox host's USB bus, an **unprivileged** container
runs the hub, and the socket is shared back out to the host (for the watchdog) and to other containers. Nothing here needs
a privileged container or USB passthrough to a VM. In the examples the container id is `<CTID>`.

Install the hub inside the container as in [INSTALL.md](INSTALL.md) (the Debian/Ubuntu template, venv, models, service).
The host needs no Python packages and no `libedgetpu`: only the container opens the device.

## 1. Host: find the bus and let the container open the device

```bash
lsusb -t                    # find the Coral's bus; it is 18d1:9302 once loaded, 1a6e:089a before
lsusb | grep -Ei '1a6e:089a|18d1:9302'      # "Bus 002 Device 005: ..." -> bus 002
```

Use a USB 3 bus. Note the bus number; it stays the same as long as the Coral stays in the same physical port.

### udev rule (world read/write, before and after the firmware load)

```bash
install -m 644 deploy/71-coral-usb.rules /etc/udev/rules.d/ && udevadm control --reload && udevadm trigger
```

An unprivileged container's root is an ordinary unprivileged uid on the host, so the device node must be readable and
writable by "other". The rule matches both IDs because the device is re-created under the second one (next section).

### The 1a6e:089a to 18d1:9302 change

A fresh Coral enumerates as `1a6e:089a` ("Global Unichip Corp.") with no firmware. The first time the runtime opens it,
it uploads the firmware and the device **disconnects and re-appears as `18d1:9302` ("Google Inc.")**, with a new device
number (`/dev/bus/usb/002/005` may become `/dev/bus/usb/002/006`). Two consequences:

- the udev rule must cover both IDs, or the second incarnation comes up `0664 root:root` and the container cannot open it;
- you cannot bind-mount one device node into the container: it would point at the node that no longer exists. Bind the
  **whole bus directory**, so new nodes appear inside the container as the host creates them.

The same re-enumeration happens when the watchdog re-authorises the port, or after a replug.

### Shared socket directory (and why it is not under /run)

```bash
install -m 644 deploy/proxmox-coral-host.tmpfiles.conf /etc/tmpfiles.d/coral-host.conf
groupadd --gid 100990 coral-clients                              # host group for programs that may use the hub
systemd-tmpfiles --create /etc/tmpfiles.d/coral-host.conf       # creates /run/coral-host (0750 100990:100990) and /run/coral-watchdog
```

The hub runs as the container's `coral` user (uid 990, see INSTALL.md section 5, created inside the container), not as
container root. `100990` is the host uid and gid it maps to (default mapping: container uid N is host uid 100000 + N). The
directory must be owned by it, or the hub cannot create its socket and stats file there; mode 0750 means only that group can
reach the socket. Add each host program that calls the hub to the `coral-clients` group (`usermod -aG coral-clients <user>`). `/run` is a
tmpfs, so tmpfiles recreates the directory at every boot, before containers start.

## 2. Host: container config

Add these lines to `/etc/pve/lxc/<CTID>.conf` (only the Coral-related lines; keep the rest of your config):

```
lxc.cgroup2.devices.allow: c 189:* rwm
lxc.mount.entry: /dev/bus/usb/002 dev/bus/usb/002 none bind,optional,create=dir
lxc.mount.entry: /run/coral-host mnt/coral-host none bind,optional,create=dir
```

- `c 189:* rwm`: 189 is the USB device major number; this lets the container's devices cgroup open any USB character
  device node (the nodes you bound).
- First mount: the whole USB bus (`002`, use yours) at the same path inside the container. `optional` lets the container
  start with the Coral unplugged; `create=dir` makes the target.
- Second mount: the shared directory at **`/mnt/coral-host`, not under `/run`**. Inside the container, systemd mounts a
  fresh tmpfs on `/run` early at boot, after LXC has set up its mount entries, so a bind made at `/run/...` is hidden by
  that tmpfs and the container sees an empty directory. A path outside `/run` is not touched. Host processes keep using
  `/run/coral-host`; it is the same directory.

Restart the container (`pct stop <CTID> && pct start <CTID>`), then inside it: `lsusb` should list the Coral and
`ls /dev/bus/usb/002/` should show its node (`0666`).

## 3. Container: point the hub at the shared directory

```bash
# inside the container
cat >/etc/default/coral-hub <<'EOF'
CORAL_RUN_DIR=/mnt/coral-host
CORAL_SOCK_MODE=660
EOF
systemctl restart coral-hub
```

`CORAL_RUN_DIR` moves the socket and the stats file to `/mnt/coral-host/hub.sock` and `stats.json`. The unit's
`RuntimeDirectory=coral` still creates an unused `/run/coral`; harmless. Mode 660, not 666: from the host the
socket is a file owned by `100990:100990`, so host callers need the `coral-clients` group. The directory mode (0750) is what
keeps everyone else out. Do not use 666: any process that can enter the directory could then use the chip and make the hub
read files.

From the host, the API is then `curl --unix-socket /run/coral-host/hub.sock http://coral/v1/health`. To give another
container access, add the same `lxc.mount.entry: /run/coral-host mnt/coral-host ...` line to its config and have its
programs use `/mnt/coral-host/hub.sock`. Anyone who can reach the socket can use the Coral and can make the hub read any
file the hub can read, so only share it with containers you trust (see `CORAL_DENY_PATTERNS`).

## 4. Watchdog on the host

The watchdog must run on the **host**: re-authorising the USB port writes `/sys/bus/usb/devices/<port>/authorized`, which
is read-only inside an unprivileged container. It restarts the hub inside the container with `lxc-attach`:

```bash
install -m 755 watchdog/coral-watchdog.sh /usr/local/sbin/
install -m 644 watchdog/coral-watchdog.service watchdog/coral-watchdog.timer /etc/systemd/system/
cat >/etc/default/coral-watchdog <<'EOF'
CORAL_SOCK=/run/coral-host/hub.sock
CORAL_STATUS_FILE=/run/coral-watchdog/status
CORAL_RESTART_CMD="lxc-attach -n <CTID> --clear-env -- /usr/bin/systemctl restart coral-hub"
# the probe image is read by the hub, so this path is inside the container:
CORAL_CHECK_IMAGE=/opt/coral/testimg/cat.bmp
EOF
systemctl daemon-reload && systemctl enable --now coral-watchdog.timer
```

The status file lives in `/run/coral-watchdog`, a directory **owned by host root**, not in `/run/coral-host`. Rule: a
host process must never write into a directory that the container owns. The container can replace anything in such a
directory with a symlink, and a host process running as root then follows it and overwrites an arbitrary host file. For host
to container state, use a host-owned directory mounted read-only into the container:

```
lxc.mount.entry: /run/coral-watchdog mnt/coral-watchdog none bind,ro,optional,create=dir
```

The watchdog also writes with `mktemp` and `mv -fT`, never uses a predictable temp name, and skips the status line when
the status directory is not owned by the user running it or is writable by its group or others.

## Checks and pitfalls

- The service unit's sandbox (`ProtectSystem=strict`, `PrivateTmp`, ...) was checked in an unprivileged container with
  `features: nesting=1`, without a Coral; it has not yet been run with the USB bus passed through. Without `nesting` systemd
  may be unable to build the sandbox (`status=226/NAMESPACE`). If the hub fails to start or cannot open the device, use the
  fallback drop-in in [INSTALL.md](INSTALL.md) section 5.
- Hub log says it cannot find the device, but `lsusb` in the container shows it: the node is not `0666` (udev rule not
  matched for `18d1:9302`) or the bus bind points at the wrong bus after you moved the Coral to another port.
- `/mnt/coral-host` is empty inside the container: the mount entry was not applied (restart the container, not just the
  service) or points at `/run/...` inside the container.
- Hub cannot create `hub.sock`: `/run/coral-host` on the host is not owned by 100990 (check the tmpfiles file, or your
  container uses a non-default id map; use the uid that the container's `coral` user maps to).
- Backups: `/etc/pve/lxc/<CTID>.conf` and the three host files above are the whole host-side state.

#!/bin/bash
# coral-watchdog: runs from a systemd timer (every 2 min) on the machine that has the USB bus.
# Deep check = one real inference through coral-hub's socket (a wedged USB pipe still answers /v1/health).
# Two failures in a row: restart coral-hub. Still failing: de-authorise and re-authorise the Coral's own USB port (the
# device re-boots its firmware; nothing else on the bus is touched), then restart coral-hub again. If the Coral is gone
# from the bus, only log: that needs a replug.
# Settings come from the environment (see watchdog/coral-watchdog.env.example):
#   CORAL_SOCK          hub socket                                 (default /run/coral/hub.sock)
#   CORAL_CHECK_MODEL   a small classifier to probe with           (default mobilenet_v2_1.0_224)
#   CORAL_CHECK_IMAGE   an image readable by the hub               (default /opt/coral/testimg/cat.bmp)
#   CORAL_RESTART_CMD   how to restart the hub                     (default "systemctl restart coral-hub")
#                       in a Proxmox container: "lxc-attach -n <CTID> --clear-env -- /usr/bin/systemctl restart coral-hub"
#   CORAL_STATUS_FILE   one status line for people and tools       (default /run/coral-watchdog/status)
#   CORAL_LOG           log file                                   (default /var/log/coral-watchdog.log)
SOCK=${CORAL_SOCK:-/run/coral/hub.sock}
MODEL=${CORAL_CHECK_MODEL:-mobilenet_v2_1.0_224}
IMG=${CORAL_CHECK_IMAGE:-/opt/coral/testimg/cat.bmp}
RESTART=${CORAL_RESTART_CMD:-systemctl restart coral-hub}
ST=${CORAL_STATUS_FILE:-/run/coral-watchdog/status}
LOG=${CORAL_LOG:-/var/log/coral-watchdog.log}
F=/run/coral-watchdog-fails
mkdir -p "$(dirname "$ST")" 2>/dev/null
say(){ echo "$(date '+%F %T') $*" >> "$LOG"; }
# Atomic and symlink-safe: write a fresh private temp file (mktemp never follows a pre-planted link), then rename it
# over the target without following a link at the destination (mv -T). Never write a predictable name like "$ST.tmp".
# The status directory must be a real directory owned by us and not group/other-writable (so never a container-owned
# bind mount, where files could be swapped under us): otherwise the status line is skipped.
status(){ local d t; d=$(dirname "$ST")
  [ -d "$d" ] && [ ! -L "$d" ] && [ "$(stat -c %u "$d")" = "$(id -u)" ] && [ -z "$(find "$d" -maxdepth 0 -perm /022)" ] || return 0
  t=$(mktemp "$d/.watchdog.XXXXXX" 2>/dev/null) || return 0
  echo "$(date '+%F %T') $*" > "$t" && chmod 644 "$t" && mv -fT "$t" "$ST" 2>/dev/null || rm -f "$t"; }
check(){ curl -s -m 15 --unix-socket "$SOCK" -X POST -H 'Content-Type: application/json' \
         -d "{\"models\":[\"$MODEL\"],\"path\":\"$IMG\",\"priority\":\"interactive\"}" \
         http://coral/v1/infer 2>/dev/null | grep -q '"label"'; }
coral_dev(){ for d in /sys/bus/usb/devices/*; do
  [ -f "$d/idVendor" ] || continue
  v=$(cat "$d/idVendor"); p=$(cat "$d/idProduct")
  { [ "$v:$p" = 18d1:9302 ] || [ "$v:$p" = 1a6e:089a ]; } && { basename "$d"; return; }
done; }
hub_restart(){ $RESTART; sleep 20; }
if check; then
  [ -s $F ] && say "recovered (after $(cat $F) failed checks)"
  : > $F; status "ok"; exit 0
fi
n=$(( $(cat $F 2>/dev/null || echo 0) + 1 )); echo $n > $F
say "deep check failed ($n in a row)"; status "failing ($n)"
[ $n -lt 2 ] && exit 0
dev=$(coral_dev)
if [ -z "$dev" ]; then say "Coral not on the USB bus: needs a replug (no reset attempted)"; status "Coral missing from USB: replug needed"; exit 1; fi
hub_restart
if check; then say "fixed by restarting coral-hub"; : > $F; status "ok (hub restarted)"; exit 0; fi
say "re-authorising USB port $dev"
echo 0 > /sys/bus/usb/devices/$dev/authorized; sleep 3; echo 1 > /sys/bus/usb/devices/$dev/authorized; sleep 5
hub_restart
if check; then say "fixed by USB re-authorise + hub restart"; : > $F; status "ok (USB reset)"; exit 0; fi
say "still failing after USB reset; callers should use their fallback"; status "failing after reset ($n)"; exit 1

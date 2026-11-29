#!/bin/bash
set -euo pipefail
root=/minimal-root
mkdir -p "$root"/{usr,root,dev,proc,sys,tmp}
chmod 1777 "$root/tmp"
cp -P /bin /lib /lib64 /sbin "$root/"
# Include the measured Ubuntu packages needed by Python, CUDA wheels, and Triton JIT.
apt-cache depends --installed --recurse --important \
  bash coreutils grep findutils sed tar python3.12 ca-certificates gcc libc6-dev libc-bin \
  libgomp1 libstdc++6 libatomic1 libnuma1 zlib1g libzstd1 liblzma5 \
  libglib2.0-0t64 libgl1 libnuma-dev g++ \
  | awk '/^[[:alnum:]][^ ]*$/' | sort -u >/tmp/minimal-packages
while read -r package; do
  if dpkg-query -s "$package" 2>/dev/null | grep -q '^Status: install ok installed$'; then
    dpkg-query -L "$package"
  fi
done </tmp/minimal-packages | sort -u | while IFS= read -r path; do
  case "$path" in
    /usr/share/doc/*/copyright) ;;
    /usr/share/doc/*|/usr/share/man/*|/usr/share/info/*|/usr/share/locale/*) continue ;;
  esac
  if [[ -L "$path" || -f "$path" ]]; then printf '%s\0' "${path#/}"; fi
done >/tmp/minimal-paths
tar -C / --null -T /tmp/minimal-paths -cf - | tar -C "$root" -xf -
for path in /etc/passwd /etc/group /etc/nsswitch.conf /etc/hosts /etc/ssl/certs/ca-certificates.crt; do
  cp -L --parents "$path" "$root"
done

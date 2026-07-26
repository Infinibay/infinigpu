#!/usr/bin/env python3
# Copyright 2026 Infinibay
# SPDX-License-Identifier: MIT
"""Enumerate the guest ICD's REACHABLE NULL dispatch slots — i.e. its crash surface.

A Vulkan driver built on the Mesa runtime declares the entire entrypoint table with weak
symbols. Anything it does not define resolves to NULL, and dispatching to a NULL slot is a
jump to address 0 with no diagnostic. This driver has now been bitten by that three times
(query pools, buffer views, indirect draws), always the same way: zink calls an entrypoint
we never thought GL could reach. This script is the detector, so the fourth one is found by
running it rather than by a SIGSEGV.

A NULL slot only matters if something can dispatch to it, and four rules decide that:

  1. REACHABILITY. The entrypoint must belong to core Vulkan at or below the apiVersion we
     report, or to an extension we advertise. The rest of the table is dead weight.
  2. ALIASES SHARE A SLOT. vk_dispatch_table.c compacts an entrypoint and its promoted alias
     onto one dispatch index (BindBufferMemory2 and BindBufferMemory2KHR both land on 191),
     so defining either fills both.
  3. THE RUNTIME BACKFILLS. vk_device_init merges vk_common_device_entrypoints into every
     slot the driver left NULL ("Add common entrypoints without overwriting driver-provided
     ones", vk_device.c:108-111); the common WSI merges its wsi_* table the same way.
  4. THE BACKFILL CAN BE A TRAP. Some vk_common_* bodies are nothing but a delegation to
     another driver slot — vk_common_CmdDispatch is literally
     `disp->CmdDispatchBase(cmdbuf, 0,0,0, x,y,z)` (vk_command_buffer.c:188). Such a slot
     looks covered and is a null jump one hop later. Rule 3 without rule 4 hides these.

Miss any rule and the count is inflated enough to be ignored, which is worse than not
running it. Usage: build the ICD first (guest/icd/build.sh), then run this.
"""
import argparse
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

MESA = os.environ.get("MESA_SRC", os.path.expanduser("~/.cache/infinigpu/mesa"))
BUILD = f"{MESA}/build-infinigpu/src/infinigpu/vulkan"
RUNTIME = f"{MESA}/src/vulkan/runtime"
ICD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "guest", "icd")
MAX_CORE = (1, 3)   # the apiVersion the ICD reports


def nm(path, kinds, prefix):
    out = subprocess.run(["nm", path], capture_output=True, text=True).stdout
    return {f[-1][len(prefix):].removesuffix(".cold")
            for f in (line.split() for line in out.splitlines())
            if len(f) >= 2 and f[-2] in kinds and f[-1].startswith(prefix)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vk-xml", default=f"{MESA}/src/vulkan/registry/vk.xml")
    ap.add_argument("--so", default=f"{BUILD}/libvulkan_infinigpu.so")
    args = ap.parse_args()

    ent_o = f"{BUILD}/libvulkan_infinigpu.so.p/meson-generated_.._infinigpu_entrypoints.c.o"
    for p in (args.so, ent_o, args.vk_xml):
        if not os.path.exists(p):
            sys.exit(f"missing {p} — build the ICD first (guest/icd/build.sh)")

    referenced = nm(ent_o, "w", "infinigpu_")     # every slot the driver table names
    defined = nm(args.so, "tTwW", "infinigpu_")   # what this driver implements
    common = nm(args.so, "tTwW", "vk_common_") | nm(args.so, "tTwW", "wsi_")

    advertised = set()
    for src in ("infinigpu_physical_device.c", "infinigpu_instance.c"):
        with open(os.path.join(ICD, src)) as fh:
            for m in re.finditer(
                    r"^\s*\.((?:KHR|EXT|ANDROID|GOOGLE|NV|AMD|INTEL|MESA)_\w+)\s*=\s*true",
                    fh.read(), re.M):
                advertised.add("VK_" + m.group(1))

    root = ET.parse(args.vk_xml).getroot()
    alias = {c.get("name"): c.get("alias") for c in root.iter("command") if c.get("alias")}
    same_slot = {}
    for a, base in alias.items():
        same_slot.setdefault(base, set()).update({a, base})
        same_slot[a] = same_slot[base]

    owners = {}
    for feat in root.iter("feature"):
        if "vulkan" not in (feat.get("api") or "vulkan").split(","):
            continue
        m = re.match(r"VK_VERSION_(\d+)_(\d+)$", feat.get("name", ""))
        if not m or (int(m.group(1)), int(m.group(2))) > MAX_CORE:
            continue
        for c in feat.iter("command"):
            owners.setdefault(c.get("name"), set()).add(f"core {m.group(1)}.{m.group(2)}")
    for ext in root.iter("extension"):
        if "vulkan" not in (ext.get("supported") or "").split(","):
            continue
        for c in ext.iter("command"):
            owners.setdefault(c.get("name"), set()).add(ext.get("name"))

    def filled(slot):
        return any(n[2:] in defined or n[2:] in common
                   for n in same_slot.get("vk" + slot, {"vk" + slot}))

    reachable = {}
    for slot in sorted(referenced - defined):
        if filled(slot):
            continue
        why = sorted(l for l in owners.get("vk" + slot, ())
                     if l.startswith("core ") or l in advertised)
        if why:
            reachable[slot] = why

    # Rule 4: a runtime backfill whose body just forwards to another driver slot.
    deleg = subprocess.run(["grep", "-rho", "disp->[A-Za-z0-9]*(", RUNTIME],
                           capture_output=True, text=True).stdout
    targets = {t[6:-1] for t in deleg.split()}
    second = sorted(t for t in targets
                    if t not in defined and t not in common
                    and any(l.startswith("core ") or l in advertised
                            for l in owners.get("vk" + t, ())))

    print(f"slots named by the driver table : {len(referenced)}")
    print(f"implemented by this driver      : {len(defined)}")
    print(f"backfilled by runtime + WSI     : {len(common)}")
    print(f"extensions advertised           : {len(advertised)}")

    print(f"\nREACHABLE NULL SLOTS: {len(reachable)}")
    for slot, why in sorted(reachable.items(), key=lambda kv: (kv[1][0], kv[0])):
        print(f"  {slot:<48} {', '.join(why)}")

    print(f"\nSECOND-ORDER (a runtime backfill delegates here): {len(second)}")
    for slot in second:
        print(f"  {slot}")

    # Advisory, not a gate: reachability here means "the loader could dispatch it", which is a
    # superset of "our only consumer, zink, actually calls it". Triage the list against zink
    # before treating an entry as a live crash.
    return 0


if __name__ == "__main__":
    sys.exit(main())

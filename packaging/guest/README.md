# InfiniGPU Guest Drivers (Vulkan ICD & CUDA Proxy)

This directory contains manifests and installer scripts for running GPU-accelerated Vulkan (and optional CUDA) workloads inside Linux and Windows guest VMs backed by `infinigpu-host`.

## Files

- `infinigpu_icd.json` — Khronos Vulkan ICD manifest for Linux (`/usr/lib/libinfinigpu_vk_icd.so`).
- `infinigpu_icd_windows.json` — Khronos Vulkan ICD manifest for Windows (`C:\Program Files\Infinibay\InfiniGPU\infinigpu_vk_icd.dll`).
- `install-vk-icd.sh` — Linux installer for `libinfinigpu_vk_icd.so` and `infinigpu_icd.json`.
- `install-vk-icd.ps1` — Windows installer for `infinigpu_vk_icd.dll`, `infinigpu_icd_windows.json`, and registry registration.

---

## 1. Installing `libinfinigpu_vk_icd.so` (Vulkan ICD)

### Linux

Build `infinigpu-vk-icd` in release mode on the host (`infinigpu/target/release/libinfinigpu_vk_icd.so`), copy it alongside `infinigpu_icd.json` and `install-vk-icd.sh` into the guest, and run:

```bash
sudo ./install-vk-icd.sh ./libinfinigpu_vk_icd.so
```

This installs:
- `/usr/lib/libinfinigpu_vk_icd.so`
- `/usr/share/vulkan/icd.d/infinigpu_icd.json`

To uninstall:

```bash
sudo ./install-vk-icd.sh --uninstall
```

### Windows

Copy `infinigpu_vk_icd.dll`, `infinigpu_icd_windows.json`, and `install-vk-icd.ps1` into the guest and run in an elevated PowerShell:

```powershell
.\install-vk-icd.ps1 -DllPath .\infinigpu_vk_icd.dll
```

This copies the files into `C:\Program Files\Infinibay\InfiniGPU\` and registers the manifest under `HKLM:\SOFTWARE\Khronos\Vulkan\Drivers`. Use `-Uninstall` to remove.

---

## 2. Installing `libinfinigpu_cuda.so` (CUDA Proxy)

If your workload uses CUDA (`libcuda.so.1`), build `infinigpu-cuda-proxy` (`infinigpu/target/release/libinfinigpu_cuda.so`) and install it into the guest:

```bash
sudo install -m 0755 ./libinfinigpu_cuda.so /usr/lib/libinfinigpu_cuda.so
sudo ln -sf /usr/lib/libinfinigpu_cuda.so /usr/lib/libcuda.so.1
sudo ln -sf /usr/lib/libcuda.so.1 /usr/lib/libcuda.so
sudo ldconfig
```

*(Note: on systems with an existing `libcuda.so.1`, prefer setting `LD_PRELOAD=/usr/lib/libinfinigpu_cuda.so` or placing the symlink in a dedicated directory added to `LD_LIBRARY_PATH`.)*

---

## 3. Guest Environment Variables

| Variable | Example | Description |
| --- | --- | --- |
| `INFINIGPU_HOST` | `10.0.2.2:9444` or `infinibay://connect?...` | Host address or connection URI (default: `127.0.0.1:9443`). |
| `INFINIGPU_TICKET` | `<session-ticket>` | Guest authentication ticket (optional if embedded in URI or host uses `--dev-no-auth`). |
| `INFINIGPU_VM_ID` | `vm-ubuntu-01` | Guest VM identifier (default: `infinigpu-guest`). |
| `INFINIGPU_ICD_TLS` | `0` or `1` | Override TLS (defaults to `1` only for non-loopback `infinibay://` URIs, `0` otherwise). |
| `INFINIGPU_ICD_VSOCK` | `2:9447` | Connect over Linux `AF_VSOCK` (`cid:port`; `2` is `VMADDR_CID_HOST`). Falls back to TCP when unset. |
| `INFINIGPU_ICD_IVSHMEM` | `/dev/uio0` | Optional `ivshmem-plain` backing device/file on Linux for `HOST_VISIBLE` mapped memory (`mmap` `MAP_SHARED`). Falls back automatically to heap shadow buffers when unset or full. |
| `INFINIGPU_ICD_DIRECT_STREAM` | `1` | Forward WSI `vkQueuePresentKHR` directly to the host NVENC stream instead of linear readback. |
| `INFINIGPU_VRAM_MIN_MB` / `MAX_MB` | `2048` / `8192` | Optional elastic VRAM balloon bounds requested at connect time. |

---

## 4. Enabling `vhost-vsock-pci` in QEMU (Low-Latency Transport)

1. **Host kernel module:**
   ```bash
   sudo modprobe vhost_vsock
   ```
2. **Start `infinigpu-host` with the guest-only vsock listener** (strictly rejects `Viewer` connections):
   ```bash
   INFINIGPU_VSOCK_PORT=9447 infinigpu-host ...
   ```
3. **QEMU CLI argument** (assign a unique `guest-cid >= 3` per VM):
   ```bash
   -device vhost-vsock-pci,id=vhost-vsock-pci0,guest-cid=10
   ```
   Or in **libvirt** domain XML (`<devices>`):
   ```xml
   <vsock model='virtio'>
     <cid auto='no' address='10'/>
   </vsock>
   ```
4. **Inside the Linux guest:**
   ```bash
   export INFINIGPU_ICD_VSOCK=2:9447
   ```
   (`CID 2` is always the host.)

---

## 5. Enabling `ivshmem-plain` in QEMU (Optional Shared Memory)

1. **Create a shared backing file on the host** (e.g. 256 MiB):
   ```bash
   truncate -s 256M /dev/shm/infinigpu-vm1.ivshmem
   chmod 660 /dev/shm/infinigpu-vm1.ivshmem
   ```
2. **Pass the path to `infinigpu-host`:**
   ```bash
   INFINIGPU_IVSHMEM_PATH=/dev/shm/infinigpu-vm1.ivshmem infinigpu-host ...
   ```
3. **QEMU CLI arguments:**
   ```bash
   -object memory-backend-file,id=ivshmem0,share=on,mem-path=/dev/shm/infinigpu-vm1.ivshmem,size=256M \
   -device ivshmem-plain,memdev=ivshmem0
   ```
   Or in **libvirt** domain XML (`<devices>`):
   ```xml
   <shmem name='infinigpu-vm1'>
     <model type='ivshmem-plain'/>
     <size unit='M'>256</size>
   </shmem>
   ```
4. **Expose in the Linux guest** (either bind `uio_pci_generic` to get `/dev/uio0` or point directly to the PCI BAR2 `resource2` file):
   ```bash
   # Example using UIO
   sudo modprobe uio_pci_generic
   export INFINIGPU_ICD_IVSHMEM=/dev/uio0

   # Or using PCI resource2 directly
   # export INFINIGPU_ICD_IVSHMEM=/sys/bus/pci/devices/0000:00:05.0/resource2
   ```
   The ICD maps the region with `MAP_SHARED` and allocates page-aligned slabs from a coalescing free-list. If the region is unavailable or full, mappings transparently fall back to guest heap shadow buffers.

---

## 6. Verifying

```bash
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/infinigpu_icd.json vulkaninfo --summary
```

You should see the host GPU (e.g. `NVIDIA RTX A5000`) reported with `apiVersion = 1.3.x`.

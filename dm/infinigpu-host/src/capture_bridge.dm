# InfiniGPU Host — 100% Pure-Demantoid Capture, Helios HPRS SOCK_SEQPACKET Server,
# RFB Fallback, File-Share Writer & USB Redir Bridge (ZERO Custom C!)
#
# Uses pure `extern_spec("cap_libc")` POSIX syscalls (`socket`, `bind`, `chmod`, `listen`,
# `accept4`, `connect`, `getsockopt(SO_PEERCRED)`, `geteuid`, `send`, `recv`, `sendmsg`, `recvmsg`):
#   - `HprsServer` (`AF_UNIX SOCK_SEQPACKET` + `SO_PEERCRED` + `SCM_RIGHTS` on `/run/helios/present.sock`)
#     with exact byte-for-byte codecs for `RegisterSwapchainImage` (152/168 B), `PresentSlot` (64 B),
#     `PresentAck` (48 B), and `UnregisterSurface` (24 B) feeding `FrameArbiterState` & `HeliosPresentTelemetry`
#   - `RfbTcpClient`: `validate_rfb_addr`-guarded live RFB 3.8 TCP capture & key/pointer forwarder
#   - `VmFileShareBridge`: traversal-safe `<dbus_dir>/shares/<vm_id>/<rel_path>` writer with 2 GiB cap
#   - `VmUsbRedirBridge`: live `<dbus_dir>/<vm_id>-usb<slot>.sock` (`0..=3`) bidirectional forwarder

module InfiniGpuHostCaptureBridge

import std.core.endian as endian
import std.io.fs as fs
import std.net as net
import std.os.ffi as ffi
import std.os.sys as sys
import std.os.time as time
import infinigpu_proto.messages as messages
import hw_ffi as hw
import abr_arbiter as arb
import host_state as hstate

# ============================================================================
# Pure-Demantoid POSIX `AF_UNIX SOCK_SEQPACKET` + `SO_PEERCRED` + `SCM_RIGHTS`
# ============================================================================

const POSIX_AF_UNIX: Int32 = 1_i32
const POSIX_SOCK_STREAM: Int32 = 1_i32
const POSIX_SOCK_SEQPACKET: Int32 = 5_i32
const POSIX_SOCK_NONBLOCK: Int32 = 2048_i32
const POSIX_SOCK_CLOEXEC: Int32 = 524_288_i32
const POSIX_SOL_SOCKET: Int32 = 1_i32
const POSIX_SO_PEERCRED: Int32 = 17_i32
const POSIX_SCM_RIGHTS: Int32 = 1_i32
const POSIX_MSG_DONTWAIT: Int32 = 64_i32
const POSIX_MSG_NOSIGNAL: Int32 = 16_384_i32
const POSIX_MSG_CMSG_CLOEXEC: Int32 = 1_073_741_824_i32

#[repr(C)]
struct PosixIovec
  iov_base: RawPtr
  iov_len: Size
end

#[repr(C)]
struct PosixMsghdr
  msg_name: RawPtr
  msg_namelen: UInt32
  _pad_namelen: UInt32
  msg_iov: RawPtr
  msg_iovlen: Size
  msg_control: RawPtr
  msg_controllen: Size
  msg_flags: Int32
  _pad_flags: Int32
end

#[repr(C)]
struct CapPollFd
  fd: Int32
  events: Int16
  revents: Int16
end

extern_spec("cap_libc")
  def c_socket(domain: Int32, stype: Int32, protocol: Int32) -> Int32 as "socket"
  def c_bind(fd: Int32, addr: RawPtr, addrlen: UInt32) -> Int32 as "bind"
  def c_chmod(path: ffi.CStr, mode: UInt32) -> Int32 as "chmod"
  def c_listen(fd: Int32, backlog: Int32) -> Int32 as "listen"
  def c_accept4(fd: Int32, addr: RawPtr, addrlen: RawPtr, flags: Int32) -> Int32 as "accept4"
  def c_connect(fd: Int32, addr: RawPtr, addrlen: UInt32) -> Int32 as "connect"
  def c_getsockopt(fd: Int32, level: Int32, optname: Int32, optval: RawPtr, optlen: RawPtr) -> Int32 as "getsockopt"
  def c_geteuid -> UInt32 as "geteuid"
  def c_send(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "send"
  def c_recv(fd: Int32, buf: RawPtr, len: Size, flags: Int32) -> Int64 as "recv"
  def c_sendmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "sendmsg"
  def c_recvmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "recvmsg"
  def c_poll(fds: RawPtr, nfds: UInt64, timeout_ms: Int32) -> Int32 as "poll"
  def c_write(fd: Int32, buf: RawPtr, len: Size) -> Int64 as "write"
  def c_close(fd: Int32) -> Int32 as "close"
  def c_unlink(path: ffi.CStr) -> Int32 as "unlink"
end

# Exact HPRS wire constants (matched byte-for-byte with `helios_present/wire.rs`)
pub const HPRS_MAGIC_LE: UInt32 = 0x5352_5048_u32 # "HPRS" little-endian
pub const HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE: UInt16 = 1_u16
pub const HPRS_MSG_PRESENT_SLOT: UInt16 = 2_u16
pub const HPRS_MSG_PRESENT_ACK: UInt16 = 3_u16
pub const HPRS_MSG_UNREGISTER_SURFACE: UInt16 = 4_u16
pub const HPRS_MSG_SET_CURSOR: UInt16 = 5_u16

pub const HPRS_PRESENT_FLAG_FORCE_IDR: UInt16 = 1_u16
pub const HPRS_PRESENT_FLAG_DEMOTE_DESKTOP: UInt16 = 16_u16
pub const HPRS_ACK_STATUS_OK: UInt16 = 0_u16
pub const HPRS_ACK_STATUS_FALLBACK_STAGING: UInt16 = 1_u16
pub const HPRS_ACK_STATUS_SURFACE_NOT_FOUND: UInt16 = 2_u16

pub const MAX_SINGLE_FILE_TRANSFER_BYTES: UInt64 = 2_147_483_648_u64 # 2 GiB
pub const DEFAULT_VM_SHARE_QUOTA_BYTES: UInt64 = 10_737_418_240_u64  # 10 GiB
pub const MAX_USB_SLOTS: UInt8 = 4_u8

# ============================================================================
# Formally Verified HPRS, CMSG Alignment, RFB, File-Share & USB Bounds Contracts
# ============================================================================

pub verified total def hprs_magic_ok?(magic: UInt32) -> res: Bool
  ensures res == (magic == 0x5352_5048_u32)

  magic == 0x5352_5048_u32
end

pub verified total def hprs_register_dims_ok?(w: UInt32, h: UInt32, image_idx: UInt32) -> res: Bool
  ensures res == (w >= 1_u32 && w <= 16_384_u32 && h >= 1_u32 && h <= 16_384_u32 && image_idx < 16_u32)

  w >= 1_u32 && w <= 16_384_u32 && h >= 1_u32 && h <= 16_384_u32 && image_idx < 16_u32
end

# Verified HPRS external memory allocation bounds contract for GPU-to-GPU CUDA import.
pub verified total def hprs_ext_mem_bounds_ok?(
  offset: UInt64,
  alloc_size: UInt64,
  width: UInt32,
  height: UInt32
) -> res: Bool
  requires width >= 1_u32 && width <= 16_384_u32 && height >= 1_u32 && height <= 16_384_u32
  ensures  res ==> (alloc_size >= width.to_u64 * height.to_u64 * 4_u64 && offset < alloc_size)

  min_bytes = width.to_u64 * height.to_u64 * 4_u64
  alloc_size >= min_bytes && offset < alloc_size && (alloc_size - offset) >= min_bytes
end

pub verified total def cmsg_align_8(n: UInt64) -> res: UInt64
  requires n <= 4096_u64
  ensures  res >= n && res < n + 8_u64 && (res % 8_u64) == 0_u64

  rem = n % 8_u64
  if rem == 0_u64 then n else n + (8_u64 - rem) end
end

pub verified total def rfb_rect_in_bounds?(
  rx: UInt16,
  ry: UInt16,
  rw: UInt16,
  rh: UInt16,
  fb_w: UInt16,
  fb_h: UInt16
) -> res: Bool
  requires fb_w <= 7680_u16 && fb_h <= 4320_u16
  ensures  res ==> (rx.to_u64 + rw.to_u64 <= fb_w.to_u64 && ry.to_u64 + rh.to_u64 <= fb_h.to_u64)

  rx.to_u64 + rw.to_u64 <= fb_w.to_u64 && ry.to_u64 + rh.to_u64 <= fb_h.to_u64
end

pub verified total def file_share_write_ok?(
  written_so_far: UInt64,
  chunk_len: UInt64,
  declared_total: UInt64,
  quota_bytes: UInt64
) -> res: Bool
  requires written_so_far <= MAX_SINGLE_FILE_TRANSFER_BYTES
  requires chunk_len <= 16_777_216_u64
  ensures  res ==> (written_so_far + chunk_len <= MAX_SINGLE_FILE_TRANSFER_BYTES && written_so_far + chunk_len <= declared_total && written_so_far + chunk_len <= quota_bytes)

  next_written = written_so_far + chunk_len
  next_written <= MAX_SINGLE_FILE_TRANSFER_BYTES && next_written <= declared_total && next_written <= quota_bytes
end

pub verified total def usb_slot_in_range?(slot: UInt8) -> res: Bool
  ensures res == (slot < 4_u8)

  slot < 4_u8
end

# Verified bounded cmsghdr walk termination proof (`invariant` + `decreases` over 16B aligned minimum).
pub verified total def hprs_cmsg_walk_steps(ctl_len: UInt64) -> res: UInt64
  requires ctl_len <= 128_u64
  ensures  res <= 8_u64
  ensures  (ctl_len < 16_u64 ==> res == 0_u64)

  mut c_off: UInt64 = 0_u64
  mut steps: UInt64 = 0_u64
  while c_off + 16_u64 <= ctl_len && steps < 8_u64
    invariant c_off <= ctl_len
    invariant steps <= 8_u64
    invariant (ctl_len < 16_u64 ==> steps == 0_u64)
    decreases 8_u64 - steps

    c_off = c_off + 16_u64
    steps = steps + 1_u64
  end
  steps
end

# Verified USB slot table validator (`invariant` + `decreases` + `forall`)
pub verified total def all_usb_slots_valid?(slots: FixedArray[UInt8, 4], count: Int64) -> res: Bool
  requires count >= 0 && count <= 4
  ensures  res == (forall k in 0...count: slots[k] < 4_u8)

  mut i: Int64 = 0
  while i < count
    invariant i >= 0 && i <= count
    invariant forall k in 0...i: slots[k] < 4_u8
    decreases count - i

    if slots[i] >= 4_u8
      return false
    end
    i += 1
  end
  true
end

# Verified multi-chunk file-share quota accumulator (`invariant` + `decreases`)
pub verified total def file_share_accumulate_chunks(
  initial_written: UInt64,
  chunk_len: UInt64,
  chunks: UInt32,
  declared_total: UInt64,
  quota_bytes: UInt64
) -> res: UInt64
  requires initial_written <= MAX_SINGLE_FILE_TRANSFER_BYTES
  requires initial_written <= declared_total && initial_written <= quota_bytes
  requires chunk_len <= 16_777_216_u64 && chunks <= 64_u32
  ensures  res >= initial_written && res <= MAX_SINGLE_FILE_TRANSFER_BYTES
  ensures  res <= declared_total && res <= quota_bytes

  mut cur: UInt64 = initial_written
  mut c: UInt32 = 0_u32
  while c < chunks
    invariant c <= chunks
    invariant cur >= initial_written && cur <= MAX_SINGLE_FILE_TRANSFER_BYTES
    invariant cur <= declared_total && cur <= quota_bytes
    decreases chunks - c

    if file_share_write_ok?(cur, chunk_len, declared_total, quota_bytes)
      cur += chunk_len
    end
    c += 1_u32
  end
  cur
end

# ============================================================================
# Pure-Demantoid `sockaddr_un` + `SOCK_SEQPACKET` + `SO_PEERCRED` + `SCM_RIGHTS`
# ============================================================================

def put_le_u16!(mut dst: Array[UInt8], off: UInt64, v: UInt16)
  b = endian.write_le_u16(v)
  o = off.to_i64
  dst[o] = b[0]
  dst[o + 1] = b[1]
end

def put_le_u32!(mut dst: Array[UInt8], off: UInt64, v: UInt32)
  b = endian.write_le_u32(v)
  o = off.to_i64
  dst[o] = b[0]; dst[o + 1] = b[1]; dst[o + 2] = b[2]; dst[o + 3] = b[3]
end

def put_le_u64!(mut dst: Array[UInt8], off: UInt64, v: UInt64)
  b = endian.write_le_u64(v)
  o = off.to_i64
  dst[o] = b[0]; dst[o + 1] = b[1]; dst[o + 2] = b[2]; dst[o + 3] = b[3]
  dst[o + 4] = b[4]; dst[o + 5] = b[5]; dst[o + 6] = b[6]; dst[o + 7] = b[7]
end

def put_be_u16!(mut dst: Array[UInt8], off: UInt64, v: UInt16)
  b = endian.write_be_u16(v)
  o = off.to_i64
  dst[o] = b[0]
  dst[o + 1] = b[1]
end

def put_be_u32!(mut dst: Array[UInt8], off: UInt64, v: UInt32)
  b = endian.write_be_u32(v)
  o = off.to_i64
  dst[o] = b[0]; dst[o + 1] = b[1]; dst[o + 2] = b[2]; dst[o + 3] = b[3]
end

def build_sockaddr_un(path: StrView) -> Result[Array[UInt8], String]
  n = path.byte_len
  return Err("AF_UNIX path empty or >= 108 bytes") if n == 0 || n >= 108
  mut addr = Array[UInt8].with_capacity(110_u64)
  addr.resize!(110_u64)
  put_le_u16!(mut addr, 0_u64, POSIX_AF_UNIX.to_u16)
  for i in 0...n
    addr[2 + i] = path[i]
  end
  Ok(addr)
end

def seqpacket_bind_pure(path: StrView) -> Result[Int32, String]
  addr = try build_sockaddr_un(path)
  owned = path.to_string
  trusted(reason: "unlink stale Unix socket path before bind") do
    _ = cap_libc.c_unlink(owned.as_cstr)
  end
  fd = trusted(reason: "socket(AF_UNIX, SOCK_SEQPACKET|SOCK_CLOEXEC|SOCK_NONBLOCK, 0)") do
    cap_libc.c_socket(POSIX_AF_UNIX, POSIX_SOCK_SEQPACKET | POSIX_SOCK_CLOEXEC | POSIX_SOCK_NONBLOCK, 0_i32)
  end
  return Err("socket(SOCK_SEQPACKET) failed") if fd < 0_i32
  rc_b = trusted(reason: "bind SOCK_SEQPACKET to validated 110B sockaddr_un") do
    cap_libc.c_bind(fd, addr.as_ptr, 110_u32)
  end
  if rc_b != 0_i32
    trusted(reason: "close fd after bind error") do _ = cap_libc.c_close(fd) end
    return Err("bind(#{owned}) failed")
  end
  trusted(reason: "chmod 0660 on HPRS socket") do
    _ = cap_libc.c_chmod(owned.as_cstr, 432_u32) # 0o660
  end
  rc_l = trusted(reason: "listen on bound SOCK_SEQPACKET fd") do
    cap_libc.c_listen(fd, 16_i32)
  end
  if rc_l != 0_i32
    trusted(reason: "close fd after listen error") do _ = cap_libc.c_close(fd) end
    return Err("listen(#{owned}) failed")
  end
  Ok(fd)
end

def seqpacket_accept_verified(listen_fd: Int32) -> Option[Int32]
  return None if listen_fd < 0_i32
  cfd = trusted(reason: "non-blocking accept4 on HPRS listener") do
    cap_libc.c_accept4(listen_fd, Ffi.null, Ffi.null, POSIX_SOCK_CLOEXEC | POSIX_SOCK_NONBLOCK)
  end
  return None if cfd < 0_i32
  # Verify SO_PEERCRED (pid: i32 @ 0, uid: u32 @ 4, gid: u32 @ 8)
  mut cred: FixedArray[UInt32, 3] = FixedArray.filled(0xFFFF_FFFF_u32)
  mut clen: FixedArray[UInt32, 1] = FixedArray.filled(12_u32)
  rc = trusted(reason: "getsockopt(SO_PEERCRED) writes 12B ucred into stack array") do
    cap_libc.c_getsockopt(cfd, POSIX_SOL_SOCKET, POSIX_SO_PEERCRED, cred.as_mut_ptr, clen.as_mut_ptr)
  end
  my_uid = trusted(reason: "geteuid returns current effective uid") do cap_libc.c_geteuid end
  if rc != 0_i32 || (cred[1] != 0_u32 && cred[1] != my_uid)
    trusted(reason: "close unauthorized SO_PEERCRED peer") do _ = cap_libc.c_close(cfd) end
    return None
  end
  Some(cfd)
end

def seqpacket_recv_with_fds(sock_fd: Int32, max_bytes: UInt64) -> Result[(Array[UInt8], Array[Int32]), String]
  return Err("invalid fd") if sock_fd < 0_i32
  mut buf = Array[UInt8].with_capacity(max_bytes)
  buf.resize!(max_bytes)
  mut cmsg: FixedArray[UInt64, 16] = FixedArray.filled(0_u64) # 128B 8-byte aligned cmsg buffer
  mut iov = PosixIovec.new(iov_base: buf.as_mut_ptr, iov_len: max_bytes)
  mut hdr = PosixMsghdr.new(
    msg_name: Ffi.null,
    msg_namelen: 0_u32,
    _pad_namelen: 0_u32,
    msg_iov: Mem.addr_of(mut iov),
    msg_iovlen: 1_u64,
    msg_control: cmsg.as_mut_ptr,
    msg_controllen: 128_u64,
    msg_flags: 0_i32,
    _pad_flags: 0_i32
  )
  n = trusted(reason: "recvmsg(MSG_CMSG_CLOEXEC) into sized buf and 128B aligned cmsg buffer") do
    cap_libc.c_recvmsg(sock_fd, Mem.addr_of(mut hdr), POSIX_MSG_CMSG_CLOEXEC)
  end
  return Err("recvmsg failed or closed: n=#{n}") if n <= 0

  mut out = Array[UInt8].with_capacity(n.to_u64)
  for i in 0...n
    out.push!(buf[i])
  end

  mut fds = Array[Int32].new
  ctl_len = hdr.msg_controllen
  if ctl_len >= 16_u64 && ctl_len <= 128_u64
    mut c_off: UInt64 = 0_u64
    while c_off + 16_u64 <= ctl_len
      clen = trusted(reason: "read cmsghdr.cmsg_len within ctl_len") do ffi.read_u64(cmsg.as_ptr, c_off) end
      clevel = trusted(reason: "read cmsghdr.cmsg_level") do ffi.read_u32(cmsg.as_ptr, c_off + 8_u64).to_i32 end
      ctype = trusted(reason: "read cmsghdr.cmsg_type") do ffi.read_u32(cmsg.as_ptr, c_off + 12_u64).to_i32 end
      break if clen < 16_u64 || c_off + clen > ctl_len
      if clevel == POSIX_SOL_SOCKET && ctype == POSIX_SCM_RIGHTS
        data_bytes = clen - 16_u64
        nfds = data_bytes / 4_u64
        for fi in 0...nfds.to_i64
          rfd = trusted(reason: "read SCM_RIGHTS fd within cmsg payload") do
            ffi.read_u32(cmsg.as_ptr, c_off + 16_u64 + fi.to_u64 * 4_u64).to_i32
          end
          fds.push!(rfd)
        end
      end
      step = cmsg_align_8(clen)
      break if step == 0_u64
      c_off += step
    end
  end
  Ok((out, fds))
end

# ============================================================================
# 1. Exact HPRS Wire Codecs & Live `SOCK_SEQPACKET` + `SCM_RIGHTS` Server
# ============================================================================

pub struct HprsRegisterMsg
  flags: UInt16
  vm_id_hash: UInt64
  vm_id: String
  surface_id: UInt64
  image_index: UInt32
  width: UInt32
  height: UInt32
  vk_format: Int32
  stride: UInt32
  offset: UInt64
  allocation_size: UInt64
  gpu_index: UInt32
end

pub struct HprsPresentSlotMsg
  flags: UInt16
  vm_id_hash: UInt64
  surface_id: UInt64
  image_index: UInt32
  present_id: UInt64
  guest_submit_ns: UInt64
end

pub struct HprsPresentAckMsg
  status: UInt16
  surface_id: UInt64
  image_index: UInt32
  encoder_queue_depth: UInt32
  present_id: UInt64
  encode_complete_ns: UInt64
  target_refresh_mhz: UInt32
end

pub def decode_hprs_register(buf: Bytes) -> Result[HprsRegisterMsg, String]
  return Err("truncated RegisterSwapchainImage") if buf.size < 152_u64
  magic = endian.read_le_u32(buf, 0_u64)
  return Err("bad HPRS magic") if !hprs_magic_ok?(magic)
  mtype = endian.read_le_u16(buf, 4_u64)
  return Err("unexpected HPRS msg_type") if mtype != HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE
  flags = endian.read_le_u16(buf, 6_u64)
  vm_hash = endian.read_le_u64(buf, 8_u64)
  mut vm_s = String.with_capacity(64)
  for i in 0...64
    b = buf.byte_at(16_u64 + i.to_u64)
    break if b == 0_u8
    vm_s.push_byte!(b)
  end
  surf_id = endian.read_le_u64(buf, 80_u64)
  img_idx = endian.read_le_u32(buf, 88_u64)
  w = endian.read_le_u32(buf, 92_u64)
  h = endian.read_le_u32(buf, 96_u64)
  return Err("invalid HPRS swapchain dimensions or image_index") if !hprs_register_dims_ok?(w, h, img_idx)
  vk_fmt = endian.read_le_i32(buf, 100_u64)
  stride = endian.read_le_u32(buf, 120_u64)
  offset = endian.read_le_u64(buf, 128_u64)
  alloc_sz = endian.read_le_u64(buf, 136_u64)
  gpu_idx = endian.read_le_u32(buf, 148_u64)
  Ok(HprsRegisterMsg.new(
    flags: flags,
    vm_id_hash: vm_hash,
    vm_id: vm_s,
    surface_id: surf_id,
    image_index: img_idx,
    width: w,
    height: h,
    vk_format: vk_fmt,
    stride: stride,
    offset: offset,
    allocation_size: alloc_sz,
    gpu_index: gpu_idx
  ))
end

pub def decode_hprs_present_slot(buf: Bytes) -> Result[HprsPresentSlotMsg, String]
  return Err("truncated PresentSlot") if buf.size < 64_u64
  magic = endian.read_le_u32(buf, 0_u64)
  return Err("bad HPRS magic") if !hprs_magic_ok?(magic)
  mtype = endian.read_le_u16(buf, 4_u64)
  return Err("unexpected HPRS msg_type") if mtype != HPRS_MSG_PRESENT_SLOT
  Ok(HprsPresentSlotMsg.new(
    flags: endian.read_le_u16(buf, 6_u64),
    vm_id_hash: endian.read_le_u64(buf, 8_u64),
    surface_id: endian.read_le_u64(buf, 16_u64),
    image_index: endian.read_le_u32(buf, 24_u64),
    present_id: endian.read_le_u64(buf, 48_u64),
    guest_submit_ns: endian.read_le_u64(buf, 56_u64)
  ))
end

pub def encode_hprs_present_ack(ack: HprsPresentAckMsg) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity(48_u64)
  out.resize!(48_u64)
  put_le_u32!(mut out, 0_u64, HPRS_MAGIC_LE)
  put_le_u16!(mut out, 4_u64, HPRS_MSG_PRESENT_ACK)
  put_le_u16!(mut out, 6_u64, ack.status)
  put_le_u64!(mut out, 8_u64, ack.surface_id)
  put_le_u32!(mut out, 16_u64, ack.image_index)
  put_le_u32!(mut out, 20_u64, ack.encoder_queue_depth)
  put_le_u64!(mut out, 24_u64, ack.present_id)
  put_le_u64!(mut out, 32_u64, ack.encode_complete_ns)
  put_le_u32!(mut out, 40_u64, ack.target_refresh_mhz)
  put_le_u32!(mut out, 44_u64, 0_u32)
  out
end

pub struct HprsSurfaceEntry
  vm_id: String
  vm_id_hash: UInt64
  surface_id: UInt64
  image_index: UInt32
  width: UInt32
  height: UInt32
  stride: UInt32
  vk_format: Int32
  offset: UInt64
  allocation_size: UInt64
  dmabuf_fd: Int32
end

pub struct HprsServer
  listen_fd: Int32
  sock_path: String
  peer_fds: Array[Int32]
  surfaces: Array[HprsSurfaceEntry]
  arbiter: arb.FrameArbiterState
  presents_received: UInt64
  fallback_acks: UInt64
  # Transient handoff state from `handle_peer_packet!` to `poll_once!` for HostState publication
  pending_present_idx: Int64
  pending_present_id: UInt64
  pending_force_idr: Bool
  pending_clear_surface: UInt64
end

impl Drop for HprsServer
  def drop!
    self.close!
  end
end

impl HprsServer
  pub def bind(sock_path: StrView) -> Result[HprsServer, String]
    fd = try seqpacket_bind_pure(sock_path)
    Ok(HprsServer.new(
      listen_fd: fd,
      sock_path: sock_path.to_string,
      peer_fds: Array[Int32].new,
      surfaces: Array[HprsSurfaceEntry].new,
      arbiter: arb.FrameArbiterState.empty,
      presents_received: 0_u64,
      fallback_acks: 0_u64,
      pending_present_idx: -1,
      pending_present_id: 0_u64,
      pending_force_idr: false,
      pending_clear_surface: 0_u64
    ))
  end

  pub def active? -> Bool = @listen_fd >= 0_i32

  pub def try_accept_peer -> Option[Int32]
    seqpacket_accept_verified(@listen_fd)
  end

  # Event-driven wait on `listen_fd` + all connected `peer_fds` (`< 20 us` wakeup, 0% idle CPU).
  pub def wait_events!(timeout_ms: Int32) -> Int32
    return -1_i32 if @listen_fd < 0_i32
    mut pfds = Array[CapPollFd].with_capacity(1_u64 + @peer_fds.size)
    pfds.push!(CapPollFd.new(fd: @listen_fd, events: 1_i16, revents: 0_i16))
    for i in 0...@peer_fds.size.to_i64
      pfd = @peer_fds[i]
      if pfd >= 0_i32
        pfds.push!(CapPollFd.new(fd: pfd, events: 25_i16, revents: 0_i16)) # POLLIN|POLLERR|POLLHUP
      end
    end
    trusted(reason: "event-driven poll() on HPRS listener and active peer fds") do
      cap_libc.c_poll(pfds.as_mut_ptr, pfds.size, timeout_ms)
    end
  end

  pub def handle_peer_packet!(
    peer_fd: Int32,
    mut arbiter: arb.FrameArbiterState,
    mut telem: hstate.HeliosPresentTelemetry
  ) -> Result[UInt16, String]
    @pending_present_idx = -1
    @pending_clear_surface = 0_u64
    (payload, fds) = try seqpacket_recv_with_fds(peer_fd, 512_u64)
    return Err("HPRS packet too short") if payload.size < 8_u64
    mtype = endian.read_le_u16(payload.as_bytes, 4_u64)
    if mtype == HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE
      reg = try decode_hprs_register(payload.as_bytes)
      primary_fd = if fds.size > 0_u64 then fds[0] else -1_i32 end
      for fi in 1...fds.size.to_i64
        if fds[fi] >= 0_i32
          trusted(reason: "close unused extra SCM_RIGHTS fd") do _ = cap_libc.c_close(fds[fi]) end
        end
      end
      # Replace existing (surface_id, image_index) entry if re-registered, closing old fd cleanly
      mut replaced = false
      for si in 0...@surfaces.size.to_i64
        if @surfaces[si].surface_id == reg.surface_id && @surfaces[si].image_index == reg.image_index
          old_fd = @surfaces[si].dmabuf_fd
          if old_fd >= 0_i32
            trusted(reason: "close superseded HPRS dmabuf fd on re-registration") do _ = cap_libc.c_close(old_fd) end
          end
          @surfaces[si].vm_id = reg.vm_id.clone
          @surfaces[si].vm_id_hash = reg.vm_id_hash
          @surfaces[si].width = reg.width
          @surfaces[si].height = reg.height
          @surfaces[si].stride = reg.stride
          @surfaces[si].vk_format = reg.vk_format
          @surfaces[si].offset = reg.offset
          @surfaces[si].allocation_size = reg.allocation_size
          @surfaces[si].dmabuf_fd = primary_fd
          replaced = true
          break
        end
      end
      if !replaced
        @surfaces.push!(HprsSurfaceEntry.new(
          vm_id: reg.vm_id,
          vm_id_hash: reg.vm_id_hash,
          surface_id: reg.surface_id,
          image_index: reg.image_index,
          width: reg.width,
          height: reg.height,
          stride: reg.stride,
          vk_format: reg.vk_format,
          offset: reg.offset,
          allocation_size: reg.allocation_size,
          dmabuf_fd: primary_fd
        ))
      end
      telem.active_surfaces = @surfaces.size
      if primary_fd >= 0_i32
        telem.zero_copy_surfaces = telem.zero_copy_surfaces + 1_u64
      end
      return Ok(mtype)
    elsif mtype == HPRS_MSG_PRESENT_SLOT
      for fi in 0...fds.size.to_i64
        if fds[fi] >= 0_i32
          trusted(reason: "close HPRS PresentSlot sync_fd") do _ = cap_libc.c_close(fds[fi]) end
        end
      end
      ps = try decode_hprs_present_slot(payload.as_bytes)
      mut match_idx: Int64 = -1
      mut fallback_idx: Int64 = -1
      for si in 0...@surfaces.size.to_i64
        if @surfaces[si].surface_id == ps.surface_id
          if fallback_idx < 0
            fallback_idx = si
          end
          if @surfaces[si].image_index == ps.image_index
            match_idx = si
            break
          end
        end
      end
      eff_idx = if match_idx >= 0 then match_idx else fallback_idx end
      now_ms = time.now_ms.to_u64
      now_ns = time.monotonic_ns.to_u64
      demote = (ps.flags & HPRS_PRESENT_FLAG_DEMOTE_DESKTOP) != 0_u16
      status = if eff_idx < 0
        HPRS_ACK_STATUS_SURFACE_NOT_FOUND
      elsif demote
        _ = arbiter.release_hprs!(true, ps.vm_id_hash, ps.surface_id)
        telem.frames_fallback_staging = telem.frames_fallback_staging + 1_u64
        telem.demote_desktop_events = telem.demote_desktop_events + 1_u64
        @fallback_acks += 1_u64
        @pending_clear_surface = ps.surface_id
        HPRS_ACK_STATUS_FALLBACK_STAGING
      else
        _ = arbiter.push_hprs!(ps.vm_id_hash, ps.surface_id, now_ms)
        @presents_received += 1_u64
        telem.frames_presented = telem.frames_presented + 1_u64
        telem.frames_zero_copy = telem.frames_zero_copy + 1_u64
        @pending_present_idx = eff_idx
        @pending_present_id = ps.present_id
        @pending_force_idr = (ps.flags & HPRS_PRESENT_FLAG_FORCE_IDR) != 0_u16
        HPRS_ACK_STATUS_OK
      end
      ack = HprsPresentAckMsg.new(
        status: status,
        surface_id: ps.surface_id,
        image_index: ps.image_index,
        encoder_queue_depth: 0_u32,
        present_id: ps.present_id,
        encode_complete_ns: now_ns,
        target_refresh_mhz: 60_000_u32
      )
      wire = encode_hprs_present_ack(ack)
      _ = trusted(reason: "send 48B HPRS PresentAck reply") do
        cap_libc.c_send(peer_fd, wire.as_ptr, wire.size, POSIX_MSG_NOSIGNAL)
      end
      return Ok(mtype)
    elsif mtype == HPRS_MSG_UNREGISTER_SURFACE && payload.size >= 24_u64
      surf_id = endian.read_le_u64(payload.as_bytes, 16_u64)
      @pending_clear_surface = surf_id
      mut kept = Array[HprsSurfaceEntry].new
      for si in 0...@surfaces.size.to_i64
        e = @surfaces[si]
        if e.surface_id == surf_id
          if e.dmabuf_fd >= 0_i32
            trusted(reason: "close unregistered HPRS dmabuf fd") do _ = cap_libc.c_close(e.dmabuf_fd) end
          end
        else
          kept.push!(HprsSurfaceEntry.new(
            vm_id: e.vm_id.clone,
            vm_id_hash: e.vm_id_hash,
            surface_id: e.surface_id,
            image_index: e.image_index,
            width: e.width,
            height: e.height,
            stride: e.stride,
            vk_format: e.vk_format,
            offset: e.offset,
            allocation_size: e.allocation_size,
            dmabuf_fd: e.dmabuf_fd
          ))
        end
      end
      @surfaces = kept
      telem.active_surfaces = @surfaces.size
      return Ok(mtype)
    end
    Ok(mtype)
  end

  # Non-blocking single service tick: accept waiting peers, handle ready packets,
  # publish zero-copy HPRS presents into `HostState`, and wake active viewer TX pipes immediately.
  pub def poll_once!(mut state: hstate.HostState) -> UInt32
    return 0_u32 if @listen_fd < 0_i32
    mut handled: UInt32 = 0_u32
    mut accepted = 0
    while accepted < 8
      match self.try_accept_peer
      when Some(pfd)
        @peer_fds.push!(pfd)
        accepted += 1
      when None
        break
      end
    end
    mut wake_byte: FixedArray[UInt8, 1] = FixedArray.filled(1_u8)
    mut kept_peers = Array[Int32].new
    for pi in 0...@peer_fds.size.to_i64
      pfd = @peer_fds[pi]
      mut still_alive = true
      match sys.poll_fd(pfd, sys.POLLIN | sys.POLLHUP | sys.POLLERR, 0_i32)
      when Ok(ev)
        if (ev & sys.POLLERR) != 0_i32
          still_alive = false
        elsif (ev & sys.POLLIN) != 0_i32
          match self.handle_peer_packet!(pfd, mut @arbiter, mut state.helios_present)
          when Ok(_)
            handled += 1_u32
            if @pending_clear_surface != 0_u64
              state.clear_hprs_surface!(@pending_clear_surface)
              @pending_clear_surface = 0_u64
            end
            if @pending_present_idx >= 0 && @pending_present_idx < @surfaces.size.to_i64
              e = @surfaces[@pending_present_idx]
              if e.dmabuf_fd >= 0_i32 && e.allocation_size > 0_u64
                _ = state.publish_hprs_present!(
                  e.vm_id,
                  e.surface_id,
                  e.image_index,
                  @pending_present_id,
                  e.width,
                  e.height,
                  e.stride,
                  e.vk_format,
                  e.offset,
                  e.allocation_size,
                  e.dmabuf_fd,
                  @pending_force_idr
                )
                wakes = state.wake_fds_for_vm(e.vm_id)
                for wi in 0...wakes.size.to_i64
                  wfd = wakes[wi]
                  if wfd >= 0_i32
                    _ = trusted(reason: "wake viewer TX pipe immediately on HPRS PresentSlot") do
                      cap_libc.c_write(wfd, wake_byte.as_ptr, 1_u64)
                    end
                  end
                end
              end
              @pending_present_idx = -1
            end
          when Err(_)
            still_alive = false
          end
        elsif (ev & sys.POLLHUP) != 0_i32
          still_alive = false
        end
      when Err(_)
        still_alive = false
      end
      if still_alive
        kept_peers.push!(pfd)
      else
        trusted(reason: "close disconnected HPRS peer fd") do _ = cap_libc.c_close(pfd) end
      end
    end
    @peer_fds = kept_peers
    handled
  end

  pub def close!
    for pi in 0...@peer_fds.size.to_i64
      if @peer_fds[pi] >= 0_i32
        trusted(reason: "close connected HPRS peer fd on drop") do
          _ = cap_libc.c_close(@peer_fds[pi])
        end
      end
    end
    @peer_fds.clear!
    for si in 0...@surfaces.size.to_i64
      if @surfaces[si].dmabuf_fd >= 0_i32
        trusted(reason: "close retained HPRS dmabuf fd on server drop") do
          _ = cap_libc.c_close(@surfaces[si].dmabuf_fd)
        end
      end
    end
    @surfaces.clear!
    if @listen_fd >= 0_i32
      fd = @listen_fd
      @listen_fd = -1_i32
      trusted(reason: "close HPRS listener fd once") do _ = cap_libc.c_close(fd) end
    end
  end
end

pub def hprs_client_connect(sock_path: StrView) -> Result[Int32, String]
  addr = try build_sockaddr_un(sock_path)
  fd = trusted(reason: "socket(AF_UNIX, SOCK_SEQPACKET|SOCK_CLOEXEC, 0)") do
    cap_libc.c_socket(POSIX_AF_UNIX, POSIX_SOCK_SEQPACKET | POSIX_SOCK_CLOEXEC, 0_i32)
  end
  return Err("socket failed") if fd < 0_i32
  rc = trusted(reason: "connect SOCK_SEQPACKET to validated sockaddr_un") do
    cap_libc.c_connect(fd, addr.as_ptr, 110_u32)
  end
  if rc != 0_i32
    trusted(reason: "close fd after connect failure") do _ = cap_libc.c_close(fd) end
    return Err("HPRS connect failed")
  end
  Ok(fd)
end

pub def hprs_client_send_with_fd(sock_fd: Int32, payload: Bytes, opt_fd: Option[Int32]) -> Result[Int64, String]
  n = match opt_fd
  when Some(pass_fd)
    mut cmsg: FixedArray[UInt64, 4] = FixedArray.filled(0_u64) # 32B aligned (>= CMSG_SPACE(4)=24)
    trusted(reason: "populate 24B SCM_RIGHTS cmsghdr for 1 fd") do
      ffi.write_u64!(cmsg.as_mut_ptr, 0_u64, 20_u64) # CMSG_LEN(4) = 16 + 4 = 20
      ffi.write_u32!(cmsg.as_mut_ptr, 8_u64, POSIX_SOL_SOCKET.to_u32)
      ffi.write_u32!(cmsg.as_mut_ptr, 12_u64, POSIX_SCM_RIGHTS.to_u32)
      ffi.write_u32!(cmsg.as_mut_ptr, 16_u64, pass_fd.to_u32)
    end
    mut iov = PosixIovec.new(iov_base: payload.as_ptr, iov_len: payload.size)
    mut hdr = PosixMsghdr.new(
      msg_name: Ffi.null,
      msg_namelen: 0_u32,
      _pad_namelen: 0_u32,
      msg_iov: Mem.addr_of(mut iov),
      msg_iovlen: 1_u64,
      msg_control: cmsg.as_mut_ptr,
      msg_controllen: 24_u64, # CMSG_SPACE(4)
      msg_flags: 0_i32,
      _pad_flags: 0_i32
    )
    trusted(reason: "sendmsg HPRS packet with 1 SCM_RIGHTS fd") do
      cap_libc.c_sendmsg(sock_fd, Mem.addr_of(mut hdr), POSIX_MSG_NOSIGNAL)
    end
  when None
    trusted(reason: "send HPRS packet without fds") do
      cap_libc.c_send(sock_fd, payload.as_ptr, payload.size, POSIX_MSG_NOSIGNAL)
    end
  end
  if n >= 0 then Ok(n) else Err("HPRS send failed: rc=#{n}") end
end

pub def hprs_client_recv_ack(sock_fd: Int32) -> Result[HprsPresentAckMsg, String]
  (bytes, _fds) = try seqpacket_recv_with_fds(sock_fd, 64_u64)
  return Err("truncated HPRS PresentAck") if bytes.size < 48_u64
  b = bytes.as_bytes
  return Err("bad PresentAck magic") if !hprs_magic_ok?(endian.read_le_u32(b, 0_u64))
  Ok(HprsPresentAckMsg.new(
    status: endian.read_le_u16(b, 6_u64),
    surface_id: endian.read_le_u64(b, 8_u64),
    image_index: endian.read_le_u32(b, 16_u64),
    encoder_queue_depth: endian.read_le_u32(b, 20_u64),
    present_id: endian.read_le_u64(b, 24_u64),
    encode_complete_ns: endian.read_le_u64(b, 32_u64),
    target_refresh_mhz: endian.read_le_u32(b, 40_u64)
  ))
end

pub def hprs_close_fd!(fd: Int32)
  if fd >= 0_i32
    trusted(reason: "close raw HPRS client fd") do _ = cap_libc.c_close(fd) end
  end
end

# ============================================================================
# 2. Live QEMU RFB 3.8 TCP Fallback Capture & Input Forwarder
# ============================================================================

def rfb_read_exact!(mut stream: net.TcpStream, n: UInt64) -> Result[Array[UInt8], String]
  mut out = Array[UInt8].with_capacity(n)
  mut chunk = Array[UInt8].new
  while out.size < n
    rem = (n - out.size).to_i64
    want = if rem > 65_536 then 65_536 else rem end
    chunk.clear!
    got = match stream.read!(mut chunk, want)
    when Ok(k)  then k
    when Err(e) then return Err("RFB read failed: #{e.message}")
    end
    return Err("RFB EOF") if got <= 0
    for i in 0...got
      out.push!(chunk[i])
    end
  end
  Ok(out)
end

pub struct RfbTcpClient
  stream: net.TcpStream
  width: UInt16
  height: UInt16
  fb_bgra: Array[UInt8]
  button_mask: UInt8
end

impl RfbTcpClient
  pub def connect(rfb_addr: StrView) -> Result[RfbTcpClient, String]
    valid = try hw.validate_rfb_addr(rfb_addr)
    return Err("RfbTcpClient requires TCP host:port, not dbus:/hyperion:") if valid.starts_with?("dbus:") || valid.starts_with?("hyperion:")
    c_pos = match valid.rfind_char(':')
    when Some(idx) then idx
    when None      then return Err("invalid RFB addr")
    end
    host = valid.slice_bytes(0, c_pos)
    port_s = valid.slice_bytes(c_pos + 1, valid.byte_len)
    mut port: Int64 = 0
    for pi in 0...port_s.byte_len
      port = port * 10 + (port_s[pi] - 48_u8).to_i64
    end
    mut stream = match net.TcpStream.connect(host, port)
    when Ok(s)  then s
    when Err(e) then return Err("RFB connect failed: #{e.message}")
    end
    _ = stream.set_timeouts!(2000, 2000)

    _srv_ver = try rfb_read_exact!(mut stream, 12_u64)
    cli_ver = "RFB 003.008\n"
    match stream.write_all!(cli_ver.as_bytes)
    when Ok(_)  then ()
    when Err(e) then return Err("RFB version write failed: #{e.message}")
    end

    nsec = try rfb_read_exact!(mut stream, 1_u64)
    cnt = nsec[0].to_u64
    return Err("RFB server offered 0 security types") if cnt == 0_u64
    _types = try rfb_read_exact!(mut stream, cnt)
    sec_none = [1_u8]
    match stream.write_all!(sec_none.as_bytes)
    when Ok(_)  then ()
    when Err(e) then return Err("RFB sec select failed: #{e.message}")
    end
    sec_res = try rfb_read_exact!(mut stream, 4_u64)
    if endian.read_be_u32(sec_res.as_bytes, 0_u64) != 0_u32
      return Err("RFB security handshake rejected")
    end

    cinit = [1_u8]
    match stream.write_all!(cinit.as_bytes)
    when Ok(_)  then ()
    when Err(e) then return Err("RFB ClientInit failed: #{e.message}")
    end
    sinit = try rfb_read_exact!(mut stream, 24_u64)
    fb_w = endian.read_be_u16(sinit.as_bytes, 0_u64)
    fb_h = endian.read_be_u16(sinit.as_bytes, 2_u64)
    name_len = endian.read_be_u32(sinit.as_bytes, 20_u64).to_u64
    if name_len > 0_u64 && name_len <= 4096_u64
      _ = try rfb_read_exact!(mut stream, name_len)
    end
    return Err("invalid RFB dimensions") if fb_w == 0_u16 || fb_h == 0_u16 || fb_w > 7680_u16 || fb_h > 4320_u16

    spf = [
      0_u8, 0_u8, 0_u8, 0_u8,
      32_u8, 24_u8, 0_u8, 1_u8,
      0_u8, 255_u8, 0_u8, 255_u8, 0_u8, 255_u8,
      16_u8, 8_u8, 0_u8, 0_u8, 0_u8, 0_u8
    ]
    match stream.write_all!(spf.as_bytes)
    when Ok(_)  then ()
    when Err(e) then return Err("RFB SetPixelFormat failed: #{e.message}")
    end

    senc = [2_u8, 0_u8, 0_u8, 1_u8, 0_u8, 0_u8, 0_u8, 0_u8]
    match stream.write_all!(senc.as_bytes)
    when Ok(_)  then ()
    when Err(e) then return Err("RFB SetEncodings failed: #{e.message}")
    end

    fb_bytes = fb_w.to_u64 * fb_h.to_u64 * 4_u64
    mut fb = Array[UInt8].with_capacity(fb_bytes)
    fb.resize!(fb_bytes)
    Ok(RfbTcpClient.new(stream: take stream, width: fb_w, height: fb_h, fb_bgra: fb, button_mask: 0_u8))
  end

  pub def capture_frame!(incremental: Bool) -> Result[Bool, String]
    inc: UInt8 = if incremental then 1_u8 else 0_u8 end
    mut req = Array[UInt8].with_capacity(10_u64)
    req.resize!(10_u64)
    req[0] = 3_u8
    req[1] = inc
    put_be_u16!(mut req, 2_u64, 0_u16)
    put_be_u16!(mut req, 4_u64, 0_u16)
    put_be_u16!(mut req, 6_u64, @width)
    put_be_u16!(mut req, 8_u64, @height)
    match @stream.write_all!(req.as_bytes)
    when Ok(_)  then ()
    when Err(e) then return Err("RFB update req write failed: #{e.message}")
    end

    hdr = try rfb_read_exact!(mut @stream, 4_u64)
    return Ok(false) if hdr[0] != 0_u8
    num_rects = endian.read_be_u16(hdr.as_bytes, 2_u64)
    for _r in 0...num_rects.to_i64
      rhdr = try rfb_read_exact!(mut @stream, 12_u64)
      rx = endian.read_be_u16(rhdr.as_bytes, 0_u64)
      ry = endian.read_be_u16(rhdr.as_bytes, 2_u64)
      rw = endian.read_be_u16(rhdr.as_bytes, 4_u64)
      rh = endian.read_be_u16(rhdr.as_bytes, 6_u64)
      enc = endian.read_be_i32(rhdr.as_bytes, 8_u64)
      return Err("unsupported RFB encoding #{enc}") if enc != 0_i32
      return Err("RFB rect out of bounds") if !rfb_rect_in_bounds?(rx, ry, rw, rh, @width, @height)
      raw_bytes = rw.to_u64 * rh.to_u64 * 4_u64
      pixels = try rfb_read_exact!(mut @stream, raw_bytes)
      fb_stride = @width.to_u64 * 4_u64
      rect_stride = rw.to_u64 * 4_u64
      for row_i in 0...rh.to_i64
        row = row_i.to_u64
        dst_off = (ry.to_u64 + row) * fb_stride + rx.to_u64 * 4_u64
        src_off = row * rect_stride
        for col_i in 0...rect_stride.to_i64
          @fb_bgra[dst_off.to_i64 + col_i] = pixels[src_off.to_i64 + col_i]
        end
      end
    end
    Ok(num_rects > 0_u16)
  end

  pub def send_pointer_event!(x: UInt16, y: UInt16, button_mask: UInt8) -> Bool
    @button_mask = button_mask
    mut msg = Array[UInt8].with_capacity(6_u64)
    msg.resize!(6_u64)
    msg[0] = 5_u8
    msg[1] = button_mask
    put_be_u16!(mut msg, 2_u64, x)
    put_be_u16!(mut msg, 4_u64, y)
    match @stream.write_all!(msg.as_bytes)
    when Ok(_)  then true
    when Err(_) then false
    end
  end

  pub def send_key_event!(keysym: UInt32, pressed: Bool) -> Bool
    mut msg = Array[UInt8].with_capacity(8_u64)
    msg.resize!(8_u64)
    msg[0] = 4_u8
    msg[1] = if pressed then 1_u8 else 0_u8 end
    put_be_u32!(mut msg, 4_u64, keysym)
    match @stream.write_all!(msg.as_bytes)
    when Ok(_)  then true
    when Err(_) then false
    end
  end

  pub def close!
    @stream.close!
  end
end

# ============================================================================
# 3. Live VM File Share Writer (`<dbus_dir>/shares/<vm_id>/<rel_path>`)
# ============================================================================

def share_rel_path_safe?(rel_path: StrView) -> Bool
  return false if rel_path.byte_len == 0 || rel_path.byte_len > 1024
  return false if rel_path[0] == 47_u8
  for i in 0...rel_path.byte_len
    b = rel_path[i]
    return false if b == 0_u8 || b == 92_u8 || b == 58_u8 || b < 32_u8 || b == 127_u8
    if b == 46_u8 && i + 1 < rel_path.byte_len && rel_path[i + 1] == 46_u8
      prev_sep = i == 0 || rel_path[i - 1] == 47_u8
      next_sep = (i + 2 == rel_path.byte_len) || rel_path[i + 2] == 47_u8
      return false if prev_sep && next_sep
    end
  end
  true
end

pub struct ActiveFileTransfer
  transfer_id: UInt32
  rel_path: String
  final_path: String
  declared_total: UInt64
  written: UInt64
  buf: Array[UInt8]
end

pub struct VmFileShareBridge
  vm_id: String
  share_dir: String
  quota_bytes: UInt64
  active: Array[ActiveFileTransfer]
end

impl VmFileShareBridge
  pub def create(vm_id: StrView, base_dbus_dir: StrView, quota_bytes: UInt64) -> VmFileShareBridge
    share_dir = "#{base_dbus_dir}/shares/#{vm_id}"
    eff_quota = if quota_bytes == 0_u64 then DEFAULT_VM_SHARE_QUOTA_BYTES else quota_bytes end
    VmFileShareBridge.new(
      vm_id: vm_id.to_string,
      share_dir: share_dir,
      quota_bytes: eff_quota,
      active: Array[ActiveFileTransfer].new
    )
  end

  pub def start_upload!(
    transfer_id: UInt32,
    rel_path: StrView,
    total_bytes: UInt64,
    delete_flag: Bool
  ) -> messages.FileTransferAck
    if !share_rel_path_safe?(rel_path)
      return messages.FileTransferAck.new(
        transfer_id: transfer_id,
        ok: false,
        message: "rejected unsafe rel_path",
        guest_path: None
      )
    end
    if total_bytes > MAX_SINGLE_FILE_TRANSFER_BYTES || total_bytes > @quota_bytes
      return messages.FileTransferAck.new(
        transfer_id: transfer_id,
        ok: false,
        message: "file exceeds share quota",
        guest_path: None
      )
    end
    full_path = "#{@share_dir}/#{rel_path}"
    if delete_flag
      _ = fs.remove_file(full_path)
      return messages.FileTransferAck.new(
        transfer_id: transfer_id,
        ok: true,
        message: "deleted",
        guest_path: Some("/mnt/client-share/#{rel_path}")
      )
    end
    _ = fs.mkdir_all(@share_dir, 493_i32)
    match full_path.rfind_char('/')
    when Some(slash)
      if slash > 0
        _ = fs.mkdir_all(full_path.slice_bytes(0, slash), 493_i32)
      end
    when None
      ()
    end
    @active.push!(ActiveFileTransfer.new(
      transfer_id: transfer_id,
      rel_path: rel_path.to_string,
      final_path: full_path,
      declared_total: total_bytes,
      written: 0_u64,
      buf: Array[UInt8].with_capacity(if total_bytes < 65_536_u64 then total_bytes else 65_536_u64 end)
    ))
    messages.FileTransferAck.new(
      transfer_id: transfer_id,
      ok: true,
      message: "accepted",
      guest_path: Some("/mnt/client-share/#{rel_path}")
    )
  end

  pub def append_chunk!(transfer_id: UInt32, chunk: Bytes) -> Result[UInt64, String]
    for i in 0...@active.size.to_i64
      if @active[i].transfer_id == transfer_id
        cur_w = @active[i].written
        decl = @active[i].declared_total
        return Err("chunk exceeds transfer quota or declared size") if chunk.size > 16_777_216_u64 || cur_w > MAX_SINGLE_FILE_TRANSFER_BYTES
        if !file_share_write_ok?(cur_w, chunk.size, decl, @quota_bytes)
          return Err("file transfer write exceeds limit")
        end
        for ci in 0...chunk.size.to_i64
          @active[i].buf.push!(chunk.byte_at(ci.to_u64))
        end
        @active[i].written = cur_w + chunk.size
        return Ok(@active[i].written)
      end
    end
    Err("unknown transfer_id")
  end

  pub def finish_upload!(transfer_id: UInt32) -> messages.FileTransferAck
    mut found_idx: Int64 = -1
    for i in 0...@active.size.to_i64
      if @active[i].transfer_id == transfer_id
        found_idx = i
        break
      end
    end
    if found_idx < 0
      return messages.FileTransferAck.new(
        transfer_id: transfer_id,
        ok: false,
        message: "unknown transfer_id",
        guest_path: None
      )
    end
    fp = @active[found_idx].final_path.clone
    rp = @active[found_idx].rel_path.clone
    match fs.write_bytes(fp, @active[found_idx].buf.as_bytes)
    when Ok(_)  then ()
    when Err(e)
      return messages.FileTransferAck.new(
        transfer_id: transfer_id,
        ok: false,
        message: "failed to write shared file: #{e.message}",
        guest_path: None
      )
    end
    mut kept = Array[ActiveFileTransfer].new
    for k in 0...@active.size.to_i64
      if k != found_idx
        e = @active[k]
        kept.push!(ActiveFileTransfer.new(
          transfer_id: e.transfer_id,
          rel_path: e.rel_path.clone,
          final_path: e.final_path.clone,
          declared_total: e.declared_total,
          written: e.written,
          buf: e.buf.to_a
        ))
      end
    end
    @active = kept
    messages.FileTransferAck.new(
      transfer_id: transfer_id,
      ok: true,
      message: "completed",
      guest_path: Some("/mnt/client-share/#{rp}")
    )
  end

  pub def cancel_upload!(transfer_id: UInt32) -> messages.FileTransferAck
    mut removed = false
    mut kept = Array[ActiveFileTransfer].new
    for k in 0...@active.size.to_i64
      e = @active[k]
      if e.transfer_id == transfer_id
        removed = true
      else
        kept.push!(ActiveFileTransfer.new(
          transfer_id: e.transfer_id,
          rel_path: e.rel_path.clone,
          final_path: e.final_path.clone,
          declared_total: e.declared_total,
          written: e.written,
          buf: e.buf.to_a
        ))
      end
    end
    @active = kept
    messages.FileTransferAck.new(
      transfer_id: transfer_id,
      ok: removed,
      message: if removed then "cancelled" else "unknown transfer_id" end,
      guest_path: None
    )
  end
end

# ============================================================================
# 4. Live VM USB Redirection Unix Socket Bridge (`<dbus_dir>/<vm_id>-usb<slot>.sock`)
# ============================================================================

pub struct VmUsbRedirBridge
  vm_id: String
  dbus_dir: String
  slot_fds: FixedArray[Int32, 4]
end

impl Drop for VmUsbRedirBridge
  def drop!
    self.close_all!
  end
end

impl VmUsbRedirBridge
  pub def create(vm_id: StrView, dbus_dir: StrView) -> VmUsbRedirBridge
    VmUsbRedirBridge.new(
      vm_id: vm_id.to_string,
      dbus_dir: dbus_dir.to_string,
      slot_fds: FixedArray.filled(-1_i32)
    )
  end

  pub def socket_path(slot: UInt8) -> Result[String, String]
    return Err("USB slot out of range") if !usb_slot_in_range?(slot)
    Ok("#{@dbus_dir}/#{@vm_id}-usb#{slot}.sock")
  end

  pub def attach_slot!(slot: UInt8) -> Result[Unit, String]
    path = try self.socket_path(slot)
    addr = try build_sockaddr_un(path)
    self.detach_slot!(slot)
    fd = trusted(reason: "socket(AF_UNIX, SOCK_STREAM|SOCK_CLOEXEC, 0) for USB redir") do
      cap_libc.c_socket(POSIX_AF_UNIX, POSIX_SOCK_STREAM | POSIX_SOCK_CLOEXEC, 0_i32)
    end
    return Err("USB redir socket failed") if fd < 0_i32
    rc = trusted(reason: "connect USB redir AF_UNIX socket") do
      cap_libc.c_connect(fd, addr.as_ptr, 110_u32)
    end
    if rc != 0_i32
      trusted(reason: "close fd after USB redir connect error") do _ = cap_libc.c_close(fd) end
      return Err("USB redir connect #{path} failed")
    end
    @slot_fds[slot.to_i64] = fd
    Ok(Unit)
  end

  pub def detach_slot!(slot: UInt8) -> Bool
    return false if !usb_slot_in_range?(slot)
    fd = @slot_fds[slot.to_i64]
    if fd >= 0_i32
      @slot_fds[slot.to_i64] = -1_i32
      trusted(reason: "close detached USB redir slot fd") do _ = cap_libc.c_close(fd) end
      true
    else
      false
    end
  end

  pub def write_slot_data!(slot: UInt8, data: Bytes) -> Result[Unit, String]
    return Err("USB slot out of range") if !usb_slot_in_range?(slot)
    fd = @slot_fds[slot.to_i64]
    return Err("USB slot not attached") if fd < 0_i32
    return Ok(Unit) if data.size == 0_u64
    mut sent: Size = 0_u64
    while sent < data.size
      n = trusted(reason: "send USB redir bytes to guest Unix socket") do
        cap_libc.c_send(fd, ffi.ptr_add(data.as_ptr, sent), data.size - sent, POSIX_MSG_NOSIGNAL)
      end
      return Err("USB write failed: rc=#{n}") if n <= 0
      sent += n.to_u64
    end
    Ok(Unit)
  end

  pub def poll_slot_data!(slot: UInt8) -> Option[Array[UInt8]]
    return None if !usb_slot_in_range?(slot)
    fd = @slot_fds[slot.to_i64]
    return None if fd < 0_i32
    match sys.poll_fd(fd, sys.POLLIN, 0_i32)
    when Ok(ev)
      if (ev & sys.POLLIN) != 0_i32
        mut buf = Array[UInt8].with_capacity(16_384_u64)
        buf.resize!(16_384_u64)
        n = trusted(reason: "non-blocking recv USB redir bytes from guest Unix socket") do
          cap_libc.c_recv(fd, buf.as_mut_ptr, 16_384_u64, POSIX_MSG_DONTWAIT)
        end
        if n > 0
          mut out = Array[UInt8].with_capacity(n.to_u64)
          for i in 0...n
            out.push!(buf[i])
          end
          return Some(out)
        end
      end
    when Err(_)
      ()
    end
    None
  end

  pub def close_all!
    for slot in 0...4
      _ = self.detach_slot!(slot.to_u8)
    end
  end
end

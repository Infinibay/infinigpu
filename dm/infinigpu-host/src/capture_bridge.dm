# InfiniGPU Host — Helios Present (`HPRS`) `SOCK_SEQPACKET` + `SCM_RIGHTS` Server
# Owns:    `HprsServer` (`/run/helios/present.sock`), `SO_PEERCRED` auth, 168B HPRS codecs, viewer wake signaling.
# Flow:    helios-host -> HprsServer.{wait_events!, poll_once!} -> HostState.publish_hprs_present! -> viewer TX wake
# Failure: Rejects unauthorized UID peers & malformed packets; closes all peer/dmabuf FDs via RAII `Drop`.
# Debug:   INFINIGPU_DEBUG=hprs; inspect live surface/present counters via `GET /telemetry` (`helios_present`).

module InfiniGpuHostCaptureBridge

import std.core.endian as endian
import std.os.ffi as ffi
import std.os.sys as sys
import std.os.time as time
import infinigpu_proto.debug_trace as dtrace
import abr_arbiter as arb
import telemetry_json as telem
import host_state as hstate

const POSIX_AF_UNIX: Int32 = 1_i32
const POSIX_SOCK_SEQPACKET: Int32 = 5_i32
const POSIX_SOCK_NONBLOCK: Int32 = 2048_i32
const POSIX_SOCK_CLOEXEC: Int32 = 524_288_i32
const POSIX_SOL_SOCKET: Int32 = 1_i32
const POSIX_SO_PEERCRED: Int32 = 17_i32
const POSIX_SCM_RIGHTS: Int32 = 1_i32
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
  def c_sendmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "sendmsg"
  def c_recvmsg(fd: Int32, msg: RawPtr, flags: Int32) -> Int64 as "recvmsg"
  def c_poll(fds: RawPtr, nfds: UInt64, timeout_ms: Int32) -> Int32 as "poll"
  def c_write(fd: Int32, buf: RawPtr, len: Size) -> Int64 as "write"
  def c_close(fd: Int32) -> Int32 as "close"
  def c_unlink(path: ffi.CStr) -> Int32 as "unlink"
end

# Exact HPRS wire constants & named field offsets (matched byte-for-byte with `helios-host/present_ipc.dm`)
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

const HPRS_OFF_MAGIC: UInt64 = 0_u64
const HPRS_OFF_MSG_TYPE: UInt64 = 4_u64
const HPRS_OFF_FLAGS: UInt64 = 6_u64
const HPRS_OFF_VM_HASH: UInt64 = 8_u64
const HPRS_REG_OFF_VM_ID: UInt64 = 16_u64
const HPRS_REG_OFF_SURFACE_ID: UInt64 = 80_u64
const HPRS_REG_OFF_IMAGE_IDX: UInt64 = 88_u64
const HPRS_REG_OFF_WIDTH: UInt64 = 92_u64
const HPRS_REG_OFF_HEIGHT: UInt64 = 96_u64
const HPRS_REG_OFF_VK_FORMAT: UInt64 = 100_u64
const HPRS_REG_OFF_STRIDE: UInt64 = 120_u64
const HPRS_REG_OFF_OFFSET: UInt64 = 128_u64
const HPRS_REG_OFF_ALLOC_SIZE: UInt64 = 136_u64
const HPRS_REG_OFF_GPU_INDEX: UInt64 = 148_u64

const HPRS_PS_OFF_SURFACE_ID: UInt64 = 16_u64
const HPRS_PS_OFF_IMAGE_IDX: UInt64 = 24_u64
const HPRS_PS_OFF_PRESENT_ID: UInt64 = 48_u64
const HPRS_PS_OFF_SUBMIT_NS: UInt64 = 56_u64

# ============================================================================
# Formally Verified HPRS & CMSG Bounds Contracts
# ============================================================================

pub verified total def hprs_magic_ok?(magic: UInt32) -> res: Bool
  ensures res == (magic == 0x5352_5048_u32)

  magic == 0x5352_5048_u32
end

pub verified total def hprs_register_dims_ok?(w: UInt32, h: UInt32, image_idx: UInt32) -> res: Bool
  ensures res == (w >= 1_u32 && w <= 16_384_u32 && h >= 1_u32 && h <= 16_384_u32 && image_idx < 16_u32)

  w >= 1_u32 && w <= 16_384_u32 && h >= 1_u32 && h <= 16_384_u32 && image_idx < 16_u32
end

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

# ============================================================================
# Low-Level `SOCK_SEQPACKET` + `SO_PEERCRED` + `SCM_RIGHTS` Transport
# ============================================================================

def put_le_u16!(mut dst: Array[UInt8], off: UInt64, v: UInt16)
  b = endian.write_le_u16(v)
  o = off.to_i64
  dst[o] = b[0]; dst[o + 1] = b[1]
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
  trusted(reason: "unlink stale Unix socket path before bind") do _ = cap_libc.c_unlink(owned.as_cstr) end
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
  trusted(reason: "chmod 0660 on HPRS socket") do _ = cap_libc.c_chmod(owned.as_cstr, 432_u32) end
  rc_l = trusted(reason: "listen on bound SOCK_SEQPACKET fd") do cap_libc.c_listen(fd, 16_i32) end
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
  mut cmsg: FixedArray[UInt64, 16] = FixedArray.filled(0_u64)
  mut iov = PosixIovec.new(iov_base: buf.as_mut_ptr, iov_len: max_bytes)
  mut hdr = PosixMsghdr.new(
    msg_name: Ffi.null, msg_namelen: 0_u32, _pad_namelen: 0_u32,
    msg_iov: Mem.addr_of(mut iov), msg_iovlen: 1_u64,
    msg_control: cmsg.as_mut_ptr, msg_controllen: 128_u64,
    msg_flags: 0_i32, _pad_flags: 0_i32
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
        nfds = (clen - 16_u64) / 4_u64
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
# HPRS Wire Messages & Codecs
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
  magic = endian.read_le_u32(buf, HPRS_OFF_MAGIC)
  return Err("bad HPRS magic") if !hprs_magic_ok?(magic)
  mtype = endian.read_le_u16(buf, HPRS_OFF_MSG_TYPE)
  return Err("unexpected HPRS msg_type") if mtype != HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE
  mut vm_s = String.with_capacity(64)
  for i in 0...64
    b = buf.byte_at(HPRS_REG_OFF_VM_ID + i.to_u64)
    break if b == 0_u8
    vm_s.push_byte!(b)
  end
  w = endian.read_le_u32(buf, HPRS_REG_OFF_WIDTH)
  h = endian.read_le_u32(buf, HPRS_REG_OFF_HEIGHT)
  img_idx = endian.read_le_u32(buf, HPRS_REG_OFF_IMAGE_IDX)
  return Err("invalid HPRS swapchain dimensions or image_index") if !hprs_register_dims_ok?(w, h, img_idx)
  Ok(HprsRegisterMsg.new(
    flags: endian.read_le_u16(buf, HPRS_OFF_FLAGS),
    vm_id_hash: endian.read_le_u64(buf, HPRS_OFF_VM_HASH),
    vm_id: vm_s,
    surface_id: endian.read_le_u64(buf, HPRS_REG_OFF_SURFACE_ID),
    image_index: img_idx,
    width: w, height: h,
    vk_format: endian.read_le_i32(buf, HPRS_REG_OFF_VK_FORMAT),
    stride: endian.read_le_u32(buf, HPRS_REG_OFF_STRIDE),
    offset: endian.read_le_u64(buf, HPRS_REG_OFF_OFFSET),
    allocation_size: endian.read_le_u64(buf, HPRS_REG_OFF_ALLOC_SIZE),
    gpu_index: endian.read_le_u32(buf, HPRS_REG_OFF_GPU_INDEX)
  ))
end

pub def decode_hprs_present_slot(buf: Bytes) -> Result[HprsPresentSlotMsg, String]
  return Err("truncated PresentSlot") if buf.size < 64_u64
  return Err("bad HPRS magic") if !hprs_magic_ok?(endian.read_le_u32(buf, HPRS_OFF_MAGIC))
  return Err("unexpected HPRS msg_type") if endian.read_le_u16(buf, HPRS_OFF_MSG_TYPE) != HPRS_MSG_PRESENT_SLOT
  Ok(HprsPresentSlotMsg.new(
    flags: endian.read_le_u16(buf, HPRS_OFF_FLAGS),
    vm_id_hash: endian.read_le_u64(buf, HPRS_OFF_VM_HASH),
    surface_id: endian.read_le_u64(buf, HPRS_PS_OFF_SURFACE_ID),
    image_index: endian.read_le_u32(buf, HPRS_PS_OFF_IMAGE_IDX),
    present_id: endian.read_le_u64(buf, HPRS_PS_OFF_PRESENT_ID),
    guest_submit_ns: endian.read_le_u64(buf, HPRS_PS_OFF_SUBMIT_NS)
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

# ============================================================================
# Live `HprsServer` (Event-Driven `poll` + Modular Per-Opcode Handlers)
# ============================================================================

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
  debug_flags: UInt32
  peer_fds: Array[Int32]
  surfaces: Array[HprsSurfaceEntry]
  arbiter: arb.FrameArbiterState
  presents_received: UInt64
  fallback_acks: UInt64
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
      listen_fd: fd, sock_path: sock_path.to_string,
      debug_flags: dtrace.load_debug_flags_from_env,
      peer_fds: Array[Int32].new, surfaces: Array[HprsSurfaceEntry].new,
      arbiter: arb.FrameArbiterState.empty, presents_received: 0_u64, fallback_acks: 0_u64,
      pending_present_idx: -1, pending_present_id: 0_u64,
      pending_force_idr: false, pending_clear_surface: 0_u64
    ))
  end

  pub def active? -> Bool = @listen_fd >= 0_i32
  pub def try_accept_peer -> Option[Int32] = seqpacket_accept_verified(@listen_fd)

  pub def wait_events!(timeout_ms: Int32) -> Int32
    return -1_i32 if @listen_fd < 0_i32
    mut pfds = Array[CapPollFd].with_capacity(1_u64 + @peer_fds.size)
    pfds.push!(CapPollFd.new(fd: @listen_fd, events: 1_i16, revents: 0_i16))
    for i in 0...@peer_fds.size.to_i64
      pfd = @peer_fds[i]
      if pfd >= 0_i32
        pfds.push!(CapPollFd.new(fd: pfd, events: 25_i16, revents: 0_i16))
      end
    end
    trusted(reason: "event-driven poll() on HPRS listener and active peer fds") do
      cap_libc.c_poll(pfds.as_mut_ptr, pfds.size, timeout_ms)
    end
  end

  def handle_register_msg!(payload: Bytes, fds: Array[Int32], mut tl: telem.HeliosPresentTelemetry) -> Result[UInt16, String]
    reg = try decode_hprs_register(payload)
    primary_fd = if fds.size > 0_u64 then fds[0] else -1_i32 end
    for fi in 1...fds.size.to_i64
      if fds[fi] >= 0_i32
        trusted(reason: "close unused extra SCM_RIGHTS fd") do _ = cap_libc.c_close(fds[fi]) end
      end
    end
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
        vm_id: reg.vm_id, vm_id_hash: reg.vm_id_hash, surface_id: reg.surface_id,
        image_index: reg.image_index, width: reg.width, height: reg.height,
        stride: reg.stride, vk_format: reg.vk_format, offset: reg.offset,
        allocation_size: reg.allocation_size, dmabuf_fd: primary_fd
      ))
    end
    tl.active_surfaces = @surfaces.size
    if primary_fd >= 0_i32 then tl.zero_copy_surfaces = tl.zero_copy_surfaces + 1_u64 end
    if dtrace.trace_enabled?(@debug_flags, dtrace.TRACE_HPRS)
      dtrace.trace_log(@debug_flags, dtrace.TRACE_HPRS, "hprs_register", "surf=#{reg.surface_id} img=#{reg.image_index} #{reg.width}x#{reg.height} fd=#{primary_fd}")
    end
    Ok(HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE)
  end

  def handle_present_msg!(
    peer_fd: Int32,
    payload: Bytes,
    fds: Array[Int32],
    mut arbiter: arb.FrameArbiterState,
    mut tl: telem.HeliosPresentTelemetry
  ) -> Result[UInt16, String]
    for fi in 0...fds.size.to_i64
      if fds[fi] >= 0_i32
        trusted(reason: "close HPRS PresentSlot sync_fd") do _ = cap_libc.c_close(fds[fi]) end
      end
    end
    ps = try decode_hprs_present_slot(payload)
    mut match_idx: Int64 = -1
    mut fallback_idx: Int64 = -1
    for si in 0...@surfaces.size.to_i64
      if @surfaces[si].surface_id == ps.surface_id
        if fallback_idx < 0 then fallback_idx = si end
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
      tl.frames_fallback_staging = tl.frames_fallback_staging + 1_u64
      tl.demote_desktop_events = tl.demote_desktop_events + 1_u64
      @fallback_acks += 1_u64
      @pending_clear_surface = ps.surface_id
      HPRS_ACK_STATUS_FALLBACK_STAGING
    else
      _ = arbiter.push_hprs!(ps.vm_id_hash, ps.surface_id, now_ms)
      @presents_received += 1_u64
      tl.frames_presented = tl.frames_presented + 1_u64
      tl.frames_zero_copy = tl.frames_zero_copy + 1_u64
      @pending_present_idx = eff_idx
      @pending_present_id = ps.present_id
      @pending_force_idr = (ps.flags & HPRS_PRESENT_FLAG_FORCE_IDR) != 0_u16
      HPRS_ACK_STATUS_OK
    end
    wire = encode_hprs_present_ack(HprsPresentAckMsg.new(
      status: status, surface_id: ps.surface_id, image_index: ps.image_index,
      encoder_queue_depth: 0_u32, present_id: ps.present_id,
      encode_complete_ns: now_ns, target_refresh_mhz: 60_000_u32
    ))
    _ = trusted(reason: "send 48B HPRS PresentAck reply") do
      cap_libc.c_send(peer_fd, wire.as_ptr, wire.size, POSIX_MSG_NOSIGNAL)
    end
    Ok(HPRS_MSG_PRESENT_SLOT)
  end

  def handle_unregister_msg!(payload: Bytes, mut tl: telem.HeliosPresentTelemetry) -> Result[UInt16, String]
    surf_id = endian.read_le_u64(payload, 16_u64)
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
          vm_id: e.vm_id.clone, vm_id_hash: e.vm_id_hash, surface_id: e.surface_id,
          image_index: e.image_index, width: e.width, height: e.height,
          stride: e.stride, vk_format: e.vk_format, offset: e.offset,
          allocation_size: e.allocation_size, dmabuf_fd: e.dmabuf_fd
        ))
      end
    end
    @surfaces = kept
    tl.active_surfaces = @surfaces.size
    Ok(HPRS_MSG_UNREGISTER_SURFACE)
  end

  pub def handle_peer_packet!(
    peer_fd: Int32,
    mut arbiter: arb.FrameArbiterState,
    mut tl: telem.HeliosPresentTelemetry
  ) -> Result[UInt16, String]
    @pending_present_idx = -1
    @pending_clear_surface = 0_u64
    (payload, fds) = try seqpacket_recv_with_fds(peer_fd, 512_u64)
    return Err("HPRS packet too short") if payload.size < 8_u64
    mtype = endian.read_le_u16(payload.as_bytes, HPRS_OFF_MSG_TYPE)
    if mtype == HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE
      self.handle_register_msg!(payload.as_bytes, fds, mut tl)
    elsif mtype == HPRS_MSG_PRESENT_SLOT
      self.handle_present_msg!(peer_fd, payload.as_bytes, fds, mut arbiter, mut tl)
    elsif mtype == HPRS_MSG_UNREGISTER_SURFACE && payload.size >= 24_u64
      self.handle_unregister_msg!(payload.as_bytes, mut tl)
    else
      Ok(mtype)
    end
  end

  def publish_pending_to_state!(mut state: hstate.HostState)
    if @pending_clear_surface != 0_u64
      state.clear_hprs_surface!(@pending_clear_surface)
      @pending_clear_surface = 0_u64
    end
    if @pending_present_idx >= 0 && @pending_present_idx < @surfaces.size.to_i64
      e = @surfaces[@pending_present_idx]
      if e.dmabuf_fd >= 0_i32 && e.allocation_size > 0_u64
        _ = state.publish_hprs_present!(
          e.vm_id, e.surface_id, e.image_index, @pending_present_id,
          e.width, e.height, e.stride, e.vk_format, e.offset, e.allocation_size,
          e.dmabuf_fd, @pending_force_idr
        )
        mut wake_byte: FixedArray[UInt8, 1] = FixedArray.filled(1_u8)
        wakes = state.wake_fds_for_vm(e.vm_id)
        for wi in 0...wakes.size.to_i64
          if wakes[wi] >= 0_i32
            _ = trusted(reason: "wake viewer TX pipe immediately on HPRS PresentSlot") do
              cap_libc.c_write(wakes[wi], wake_byte.as_ptr, 1_u64)
            end
          end
        end
      end
      @pending_present_idx = -1
    end
  end

  pub def poll_once!(mut state: hstate.HostState) -> UInt32
    return 0_u32 if @listen_fd < 0_i32
    mut handled: UInt32 = 0_u32
    mut accepted = 0
    while accepted < 8
      match self.try_accept_peer
      when Some(pfd) then @peer_fds.push!(pfd); accepted += 1
      when None      then break
      end
    end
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
          when Ok(_)  then handled += 1_u32; self.publish_pending_to_state!(mut state)
          when Err(_) then still_alive = false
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
        trusted(reason: "close connected HPRS peer fd on drop") do _ = cap_libc.c_close(@peer_fds[pi]) end
      end
    end
    @peer_fds.clear!
    for si in 0...@surfaces.size.to_i64
      if @surfaces[si].dmabuf_fd >= 0_i32
        trusted(reason: "close retained HPRS dmabuf fd on server drop") do _ = cap_libc.c_close(@surfaces[si].dmabuf_fd) end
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
    mut cmsg: FixedArray[UInt64, 4] = FixedArray.filled(0_u64)
    trusted(reason: "populate 24B SCM_RIGHTS cmsghdr for 1 fd") do
      ffi.write_u64!(cmsg.as_mut_ptr, 0_u64, 20_u64)
      ffi.write_u32!(cmsg.as_mut_ptr, 8_u64, POSIX_SOL_SOCKET.to_u32)
      ffi.write_u32!(cmsg.as_mut_ptr, 12_u64, POSIX_SCM_RIGHTS.to_u32)
      ffi.write_u32!(cmsg.as_mut_ptr, 16_u64, pass_fd.to_u32)
    end
    mut iov = PosixIovec.new(iov_base: payload.as_ptr, iov_len: payload.size)
    mut hdr = PosixMsghdr.new(
      msg_name: Ffi.null, msg_namelen: 0_u32, _pad_namelen: 0_u32,
      msg_iov: Mem.addr_of(mut iov), msg_iovlen: 1_u64,
      msg_control: cmsg.as_mut_ptr, msg_controllen: 24_u64,
      msg_flags: 0_i32, _pad_flags: 0_i32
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
